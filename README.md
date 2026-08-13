# Automatic Multi-Agent Builder

An agentic AI platform that takes a **plain-English requirement** and
automatically:

1. **Designs a team of specialized agents** for the task (role, goal, system
   prompt) — no manual agent configuration.
2. **Orchestrates them with LangGraph** using a supervisor pattern so agents
   collaborate and hand work off to each other across a multi-step workflow.
3. **Shares context through a ChromaDB vector memory**, so every agent can
   retrieve the most relevant prior work instead of a bloated raw transcript.
4. **Runs on Groq** for fast, low-latency inference.

## How it works

```
                 ┌──────────────────────┐
 requirement --> │     Agent Factory     │  --> team of AgentSpecs
   (English)     │ (Groq, structured JSON)│      (role/goal/system_prompt)
                 └──────────────────────┘
                            │
                            v
                 ┌──────────────────────┐
                 │      Supervisor        │◄─────────────┐
                 │ decides who acts next  │               │
                 │ or "FINISH"            │               │
                 └──────────────────────┘               │
                     │        │        │                 │
                     v        v        v                 │
                ┌────────┐┌────────┐┌────────┐            │
                │ Agent A ││ Agent B ││ Agent C │──────────┘
                └────────┘└────────┘└────────┘
                     │        │        │
                     v        v        v
              ┌────────────────────────────┐
              │   Shared ChromaDB Memory     │
              │ (each agent reads relevant   │
              │  context, writes its output) │
              └────────────────────────────┘
                            │
                            v
                     final deliverable
```

- **`src/agent_factory.py`** — prompts Groq to design a JSON team of agents
  for the given requirement (fewest agents that give real division of labor).
- **`src/orchestrator.py`** — builds a LangGraph `StateGraph` with one node
  per generated agent plus a supervisor node. The supervisor reads the
  requirement + work-so-far and routes to the next best agent (or `FINISH`),
  giving true multi-agent collaboration rather than a fixed pipeline.
- **`src/memory.py`** — a `SharedMemory` class wrapping a per-session
  ChromaDB collection. Agents write their output here and query it (via
  semantic similarity) before acting, keeping context relevant and prompts
  small as workflows grow.
- **`src/llm.py`** — thin Groq chat-completion wrapper.
- **`src/builder.py`** — the public one-call API (`MultiAgentBuilder`) tying
  generation + orchestration together.
- **`src/cli.py`** — command-line entrypoint.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and add your GROQ_API_KEY (free at https://console.groq.com/keys)
```

## Tool-using agents (the good example)

Plain text-in-text-out agents are easy to build but boring to demo. This
project gives agents **real tools**, via Groq's function-calling API:

| Tool | What it actually does |
|---|---|
| `web_search` | Live web search (no API key needed, via DuckDuckGo) |
| `run_python` | Sandboxed Python execution for real calculations/data work (no imports, no file/OS access) |
| `write_file` | Persists a deliverable to `./agent_outputs/<file>` |

The **Agent Factory decides which tools each agent gets** based on the
requirement -- a "market researcher" agent gets `web_search`, a "data
analyst" gets `run_python`, a "report writer" gets `write_file`, while a
pure text agent like an editor gets none. This happens automatically; you
never wire tools by hand.

Try it:

```bash
python -m examples.tool_using_agents_example
```

This spins up a team that: searches the live web for current GPU pricing,
runs a real tax calculation in a sandboxed Python tool, and writes an actual
`gpu_procurement.md` file to disk with the numbers -- a genuinely useful
output, not a paraphrase of a search result.

Under the hood: `src/tools.py` defines the tool registry (schema + Python
function), and `GroqLLM.chat_with_tools()` in `src/llm.py` runs the standard
tool-call loop -- model requests a tool, we execute it locally, feed the
result back, repeat until the model returns a final answer.

## Using this in VS Code

The project ships with `.vscode/settings.json` and `.vscode/launch.json`, so
you get one-click run/debug instead of retyping terminal commands.

**One-time setup:**
1. Open the `multi_agent_builder` folder in VS Code (`File → Open Folder`) --
   make sure it's the inner folder that directly contains `src/`,
   `requirements.txt`, `app.py`, not a parent folder wrapping it.
2. Install the **Python** extension (Microsoft) if you don't have it.
3. Open the integrated terminal (`` Ctrl+` ``) and create/activate the venv
   as before:
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. Bottom-right of the VS Code window, click the Python interpreter
   selector and choose `.\venv\Scripts\python.exe` (VS Code usually
   detects it automatically once the venv exists -- `settings.json`
   already points at it).
5. Create `.env` (`Copy-Item .env.example .env`) and paste your
   `GROQ_API_KEY` in -- code editing it directly in VS Code is fine, no
   need for Notepad.

**Running it:**
- Open the **Run and Debug** panel (`Ctrl+Shift+D`), pick a configuration
  from the dropdown at the top, and press the green ▶️ button (or `F5`):
  - **Run: CLI (custom prompt)** -- pops a text box for your requirement,
    then runs `src.cli` with it, output in the integrated terminal
  - **Run: Tool-using agents example** -- runs the GPU procurement example
  - **Run: Streamlit web UI** -- launches `app.py` and opens the browser
- Breakpoints work normally -- click the left margin of any line in
  `src/orchestrator.py` or `src/tools.py` to pause execution there and
  inspect `state`, `spec`, tool arguments, etc. as agents actually run.

## Web frontend (Streamlit)

A Streamlit UI is included so you don't have to use the terminal:

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens a browser tab where you type a requirement, click run, and watch
the same live trace you'd see in the CLI (agent team design, supervisor
routing, tool calls and results, final output) render in real time. It's a
thin wrapper -- `app.py` subscribes to the exact same `on_event` callbacks
the orchestrator fires for the CLI's `--verbose` output, so the UI and CLI
are never out of sync with what the backend actually does. Any files agents
write via `write_file` show up as download buttons at the bottom.

## Basic usage (text-only agents)

### CLI

```bash
python -m src.cli "Research the latest trends in solid-state batteries, \
write a 400-word summary, and fact-check it before finalizing." --save run.json
```

This will:
- Print the auto-generated agent team
- Stream each agent's turn as the supervisor routes work
- Print the final deliverable
- Optionally save the full transcript (agent specs + step-by-step history) as JSON

### Programmatic

```python
from src.builder import MultiAgentBuilder

builder = MultiAgentBuilder(max_agents=4, max_steps=8)
result = builder.build_and_run(
    "Design a marketing plan for a new plant-based protein bar, "
    "including target audience, channels, and a launch tagline."
)

print(result["final_output"])          # the deliverable
print(result["agent_specs"])           # the team the factory designed
print(result["history"])               # full step-by-step transcript
```

See `examples/example_run.py` for a runnable version of this.

## Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Your Groq API key | required |
| `GROQ_MODEL` | Groq model to use for all agents | `llama-3.3-70b-versatile` |
| `CHROMA_PERSIST_DIR` | Where the vector store persists on disk | `./chroma_store` |
| `MAX_AGENTS` | Cap on how many agents the factory can design | `6` |
| `MAX_STEPS` | Cap on supervisor routing steps (prevents infinite loops) | `12` |

## Design notes

- **Why a supervisor pattern, not a fixed pipeline?** A static
  researcher→writer→editor chain can't adapt when, say, the writer needs the
  researcher again, or the editor sends a revision request back. The
  supervisor re-evaluates after every step, so the graph can loop, skip
  agents, or re-invoke one — real collaboration instead of a straight line.
- **Why ChromaDB instead of just concatenating the transcript?** As the
  number of agents/steps grows, dumping the entire transcript into every
  prompt gets expensive and dilutes attention. Semantic retrieval keeps only
  the top-k relevant memories in context per agent call.
- **Safety limits.** `MAX_STEPS` bounds the supervisor loop and
  `recursion_limit` is set generously above it, so a model that keeps
  routing indecisively can't run away.
- **Extending it.** To give an agent real tools (web search, code exec, an
  API), add them to that agent's node in `orchestrator.py` using LangGraph's
  standard tool-calling patterns — the factory's `system_prompt` field is
  already a natural place to describe what tools an agent has access to.
