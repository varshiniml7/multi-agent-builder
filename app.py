"""
Streamlit frontend for the Automatic Multi-Agent Builder.

Run:
    streamlit run app.py

This is a thin UI over the exact same MultiAgentBuilder used by the CLI --
it subscribes to the same on_event callbacks the orchestrator already fires,
so the live agent trace you saw in the terminal now renders in the browser.
"""
import os
from pathlib import Path

import streamlit as st

from src.builder import MultiAgentBuilder
from src.tools import OUTPUT_DIR

st.set_page_config(page_title="Automatic Multi-Agent Builder", page_icon="🤖", layout="wide")

st.title("🤖 Automatic Multi-Agent Builder")
st.caption("Type a requirement. Watch a team of agents design itself, use real tools, and deliver a result.")

# ---------------------------------------------------------------------------
# Sidebar: run settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    max_agents = st.slider("Max agents", min_value=2, max_value=8, value=4)
    max_steps = st.slider("Max supervisor steps", min_value=4, max_value=20, value=10)
    st.markdown("---")
    st.markdown("**Available tools**")
    st.markdown("- 🔎 `web_search` — live web search\n"
                "- 🧮 `run_python` — sandboxed calculator\n"
                "- 💾 `write_file` — saves to `agent_outputs/`\n"
                "- 🗄️ `describe_database` / `query_database` — reads `inventory.db` (or your own DB)")
    st.markdown("---")
    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY not set. Add it to your .env file.")

# ---------------------------------------------------------------------------
# Main input
# ---------------------------------------------------------------------------
requirement = st.text_area(
    "What do you need done?",
    placeholder=("e.g. Research the current price of Bitcoin, calculate the cost of buying 0.5 BTC "
                 "plus a 1.5% exchange fee, and write an investment summary to btc_investment.md"),
    height=100,
)
run_clicked = st.button("🚀 Build agent team & run", type="primary", disabled=not requirement.strip())

# ---------------------------------------------------------------------------
# Live trace rendering
# ---------------------------------------------------------------------------
ICONS = {
    "team_designed": "🧩",
    "route": "🧭",
    "agent_start": "▶️",
    "tool_call": "🔧",
    "tool_result": "📄",
    "agent_done": "✅",
    "finished": "🏁",
}


def render_event(kind: str, payload: dict) -> str:
    if kind == "team_designed":
        lines = [f"**🧩 Agent team designed ({len(payload['specs'])} agents):**"]
        for s in payload["specs"]:
            tools = ", ".join(s["tools"]) or "no tools"
            lines.append(f"- `{s['name']}` — {s['role']} _(tools: {tools})_")
        return "\n".join(lines)
    if kind == "route":
        task_note = f" — _{payload['task']}_" if payload["task"] else ""
        return f"**🧭 Supervisor routes to `{payload['next_agent']}`**{task_note}"
    if kind == "agent_start":
        tools = ", ".join(payload["tools"]) or "no tools"
        return f"**▶️ `{payload['name']}`** ({payload['role']}) starting — tools: {tools}"
    if kind == "tool_call":
        return f"&nbsp;&nbsp;&nbsp;&nbsp;🔧 calling `{payload['name']}({payload['args']})`"
    if kind == "tool_result":
        preview = payload["result"][:300]
        return f"&nbsp;&nbsp;&nbsp;&nbsp;📄 result: `{preview}`"
    if kind == "agent_done":
        preview = payload["output"][:250]
        return f"&nbsp;&nbsp;&nbsp;&nbsp;✅ done: {preview}{'...' if len(payload['output']) > 250 else ''}"
    if kind == "finished":
        return f"**🏁 Finished in {payload['step_count']} supervisor steps**"
    return f"{kind}: {payload}"


if run_clicked:
    log_placeholder = st.empty()
    log_lines: list[str] = []

    def on_event(kind: str, payload: dict):
        log_lines.append(render_event(kind, payload))
        log_placeholder.markdown("\n\n".join(log_lines))

    builder = MultiAgentBuilder(max_agents=max_agents, max_steps=max_steps)
    with st.spinner("Running agent team..."):
        result = builder.build_and_run(requirement, verbose=False, on_event=on_event)

    st.markdown("---")
    st.subheader("📋 Final deliverable")
    st.markdown(result["final_output"])

    # Surface any files agents wrote during this run
    out_dir = Path(OUTPUT_DIR)
    if out_dir.exists():
        files = sorted(out_dir.glob("*"), key=os.path.getmtime, reverse=True)
        if files:
            st.markdown("---")
            st.subheader("📁 Files written by agents")
            for f in files[:10]:
                with open(f, "rb") as fh:
                    st.download_button(f"⬇️ {f.name}", fh.read(), file_name=f.name)
