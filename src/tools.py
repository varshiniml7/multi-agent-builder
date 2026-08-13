"""
Real tools that give agents actual capability instead of just producing text.

Each entry in TOOL_REGISTRY has:
  - "schema": the JSON-schema tool definition sent to Groq (OpenAI-style function calling)
  - "func": the Python callable that actually executes it

Add a new tool by writing a function + schema and registering it below --
nothing else needs to change, agents pick it up automatically via their
`tools` list in AgentSpec.
"""
import ast
import io
import json
import math
import os
import sqlite3
import statistics
import contextlib
from pathlib import Path

from ddgs import DDGS

OUTPUT_DIR = Path(os.getenv("AGENT_OUTPUT_DIR", "./agent_outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Web search — real results, no API key required
# ---------------------------------------------------------------------------
def web_search(query: str, max_results: int = 5) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Search failed: {e}"

    if not results:
        return "No results found."

    lines = []
    for r in results:
        lines.append(f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})")
    return "\n".join(lines)


WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the live web and return titles, snippets, and URLs for the top results.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"},
                "max_results": {"type": "integer", "description": "How many results to return (default 5)"},
            },
            "required": ["query"],
        },
    },
}


# ---------------------------------------------------------------------------
# 2. Calculator / data analysis — sandboxed Python execution
# ---------------------------------------------------------------------------
_SAFE_GLOBALS = {
    "__builtins__": {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "len": len, "sorted": sorted, "range": range, "enumerate": enumerate,
        "zip": zip, "print": print, "float": float, "int": int, "str": str,
        "list": list, "dict": dict, "set": set, "tuple": tuple,
    },
    "math": math,
    "statistics": statistics,
}

_FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)


def _is_code_safe(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            return False, "imports and global/nonlocal statements are not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute access is not allowed"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, "dunder names are not allowed"
    return True, ""


def run_python(code: str) -> str:
    """Execute a short, sandboxed snippet of Python for math/data work.
    Only math + statistics are available; no imports, no file/network/OS access.
    Put your final answer in a variable called `result`."""
    ok, reason = _is_code_safe(code)
    if not ok:
        return f"Rejected: {reason}"

    local_vars: dict = {}
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code, dict(_SAFE_GLOBALS), local_vars)
    except Exception as e:
        return f"Execution error: {e}"

    printed = stdout.getvalue().strip()
    result = local_vars.get("result", None)
    parts = []
    if printed:
        parts.append(f"stdout:\n{printed}")
    if result is not None:
        parts.append(f"result = {result!r}")
    return "\n".join(parts) if parts else "(code ran with no output and no `result` variable set)"


RUN_PYTHON_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute a short sandboxed Python snippet for calculations, data analysis, "
            "or transformations. Only `math` and `statistics` are available -- no imports, "
            "no file or network access. Assign your final answer to a variable named `result`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The Python code to run"},
            },
            "required": ["code"],
        },
    },
}


# ---------------------------------------------------------------------------
# 3. File writer — persist a deliverable to disk
# ---------------------------------------------------------------------------
def write_file(filename: str, content: str) -> str:
    safe_name = os.path.basename(filename)  # no path traversal
    if not safe_name:
        return "Rejected: invalid filename"
    path = OUTPUT_DIR / safe_name
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {path}"


WRITE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": f"Save text content to a file inside {OUTPUT_DIR}. Use this to persist a final deliverable.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "File name, e.g. 'report.md'"},
                "content": {"type": "string", "description": "The full text content to write"},
            },
            "required": ["filename", "content"],
        },
    },
}


# ---------------------------------------------------------------------------
# 4. Database access -- GENERIC, not tied to one schema or one question.
#
#    This is the difference between "a tool for one fixed query" and "a tool
#    that generalizes": instead of writing a new Python function every time
#    you want to ask something new about your data, agents get two things:
#      (a) describe_database -- read the schema, so the agent knows what
#          tables/columns actually exist
#      (b) query_database -- run a SELECT query the agent writes itself
#          based on that schema and the user's prompt
#
#    Point DATABASE_PATH at any SQLite file (or swap sqlite3.connect for
#    psycopg2/mysql-connector to hit a real company Postgres/MySQL DB --
#    describe_database and query_database keep the same shape either way).
#    query_database is read-only by construction: only SELECT is allowed,
#    and results are capped so one query can't dump an entire huge table.
# ---------------------------------------------------------------------------
DATABASE_PATH = os.getenv("DATABASE_PATH", "./inventory.db")
_MAX_ROWS_RETURNED = 50


def describe_database() -> str:
    if not os.path.exists(DATABASE_PATH):
        return f"No database found at {DATABASE_PATH}. Run setup_inventory_db.py (or point DATABASE_PATH at your own file)."
    conn = sqlite3.connect(DATABASE_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = [r[0] for r in cur.fetchall()]
    if not tables:
        conn.close()
        return "Database has no tables."

    lines = []
    for table in tables:
        cur.execute(f"PRAGMA table_info({table})")
        cols = cur.fetchall()  # (cid, name, type, notnull, dflt_value, pk)
        col_desc = ", ".join(f"{c[1]} {c[2]}" for c in cols)
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        lines.append(f"TABLE {table} ({count} rows): {col_desc}")
    conn.close()
    return "\n".join(lines)


DESCRIBE_DATABASE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "describe_database",
        "description": "List every table in the database along with its columns and row count. Always call this before query_database if you don't already know the schema.",
        "parameters": {"type": "object", "properties": {}},
    },
}


_FORBIDDEN_SQL_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create", "attach",
    "pragma", "replace", "truncate", "grant", "vacuum",
)


def query_database(sql: str) -> str:
    """Run a read-only SELECT query the agent constructs itself."""
    if not os.path.exists(DATABASE_PATH):
        return f"No database found at {DATABASE_PATH}."

    stripped = sql.strip().rstrip(";")
    lowered = stripped.lower()
    if not lowered.startswith("select"):
        return "Rejected: only SELECT queries are allowed."
    if any(kw in lowered for kw in _FORBIDDEN_SQL_KEYWORDS):
        return "Rejected: query contains a disallowed keyword."
    if "limit" not in lowered:
        stripped += f" LIMIT {_MAX_ROWS_RETURNED}"

    conn = sqlite3.connect(DATABASE_PATH)
    cur = conn.cursor()
    try:
        cur.execute(stripped)
        rows = cur.fetchall()
        col_names = [d[0] for d in cur.description] if cur.description else []
    except sqlite3.Error as e:
        conn.close()
        return f"SQL error: {e}"
    conn.close()

    if not rows:
        return "Query returned no rows."
    header = " | ".join(col_names)
    body = "\n".join(" | ".join(str(v) for v in row) for row in rows)
    truncated_note = f"\n(showing up to {_MAX_ROWS_RETURNED} rows)" if len(rows) == _MAX_ROWS_RETURNED else ""
    return f"{header}\n{body}{truncated_note}"


QUERY_DATABASE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "query_database",
        "description": (
            "Run a read-only SQL SELECT query against the internal database and get real results back. "
            "Write standard SQLite SQL. Call describe_database first if you're unsure of table/column names. "
            "Only SELECT is permitted -- no writes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A SELECT statement, e.g. 'SELECT * FROM products WHERE quantity < 20'"},
            },
            "required": ["sql"],
        },
    },
}


CHECK_INVENTORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_inventory",
        "description": "Look up current stock quantity, warehouse location, and unit price for a product SKU in the internal inventory database.",
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "The product SKU to look up, e.g. 'SKU-1001'"},
            },
            "required": ["sku"],
        },
    },
}


# ---------------------------------------------------------------------------
TOOL_REGISTRY = {
    "web_search": {"schema": WEB_SEARCH_SCHEMA, "func": web_search},
    "run_python": {"schema": RUN_PYTHON_SCHEMA, "func": run_python},
    "write_file": {"schema": WRITE_FILE_SCHEMA, "func": write_file},
    "describe_database": {"schema": DESCRIBE_DATABASE_SCHEMA, "func": describe_database},
    "query_database": {"schema": QUERY_DATABASE_SCHEMA, "func": query_database},
}


def get_schemas(tool_names: list[str]) -> list[dict]:
    return [TOOL_REGISTRY[name]["schema"] for name in tool_names if name in TOOL_REGISTRY]


def call_tool(name: str, arguments: dict) -> str:
    if name not in TOOL_REGISTRY:
        return f"Unknown tool: {name}"
    try:
        return TOOL_REGISTRY[name]["func"](**arguments)
    except Exception as e:
        return f"Tool error: {e}"
