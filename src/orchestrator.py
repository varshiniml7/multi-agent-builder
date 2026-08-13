"""
Multi-agent orchestration built on LangGraph.

Pattern: a Supervisor node looks at the requirement + everything produced so
far and decides which specialized agent should act next (or that the run is
FINISHED). Each worker node retrieves relevant context from the shared
ChromaDB memory, does its job with Groq, writes its result back to memory,
and hands control back to the supervisor. This gives real agent-to-agent
collaboration (not just a fixed pipeline) while staying bounded by max_steps.
"""
import json
from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END

from .agent_factory import AgentSpec
from .llm import GroqLLM
from .memory import SharedMemory
from .config import config


class GraphState(TypedDict):
    requirement: str
    agent_specs: dict  # name -> AgentSpec.as_dict()
    history: Annotated[list[dict], operator.add]  # [{agent, step, content}]
    next_agent: str
    pending_task: str
    step_count: int
    final_output: str


SUPERVISOR_PROMPT = """You are the supervisor of a team of specialized AI agents
working together on this requirement:

REQUIREMENT: {requirement}

TEAM:
{team_desc}

WORK SO FAR (most recent last):
{history}

Decide which single agent should act next to make the most progress, or
respond exactly with "FINISH" if the requirement has been fully satisfied by
the work so far.

Respond with ONLY a JSON object: {{"next": "<agent_name or FINISH>", "task": "<the specific task/instructions for that agent, or empty string if FINISH>"}}
No prose, no markdown fences.
"""

WORKER_PROMPT = """{system_prompt}

You are collaborating with other specialized agents on this overall requirement:
REQUIREMENT: {requirement}

Relevant context retrieved from the team's shared memory:
{context}

YOUR CURRENT TASK: {task}

Produce your best possible output for this task. Be concrete and complete --
other agents (or the end user) will build directly on what you write.
"""


class Orchestrator:
    def __init__(self, agent_specs: list[AgentSpec], session_id: str,
                 llm: GroqLLM | None = None, max_steps: int | None = None,
                 embedding_function=None, verbose: bool = False, on_event=None):
        self.agent_specs = {s.name: s for s in agent_specs}
        self.memory = SharedMemory(session_id=session_id, embedding_function=embedding_function)
        self.llm = llm or GroqLLM(temperature=0.4)
        self.supervisor_llm = GroqLLM(temperature=0.0)
        self.max_steps = max_steps or config.max_steps
        self.verbose = verbose
        self.on_event = on_event  # optional callback(kind, payload) for UIs
        self.graph = self._build_graph()

    # ---------- graph construction ----------

    def _build_graph(self):
        graph = StateGraph(GraphState)
        graph.add_node("supervisor", self._supervisor_node)
        for name in self.agent_specs:
            graph.add_node(name, self._make_worker_node(name))
            graph.add_edge(name, "supervisor")

        graph.set_entry_point("supervisor")
        graph.add_conditional_edges(
            "supervisor",
            self._route,
            {**{name: name for name in self.agent_specs}, "FINISH": END},
        )
        return graph.compile()

    # ---------- nodes ----------

    def _supervisor_node(self, state: GraphState) -> dict:
        if state["step_count"] >= self.max_steps:
            return {"next_agent": "FINISH"}

        team_desc = "\n".join(
            f"- {s.name}: {s.role} — {s.goal}" for s in self.agent_specs.values()
        )
        history_lines = "\n".join(
            f"[step {h['step']}] {h['agent']}: {h['content'][:400]}" for h in state["history"]
        ) or "(nothing yet)"

        prompt = SUPERVISOR_PROMPT.format(
            requirement=state["requirement"], team_desc=team_desc, history=history_lines
        )
        raw = self.supervisor_llm.chat(
            [{"role": "system", "content": "You are a precise workflow router. Output only JSON."},
             {"role": "user", "content": prompt}],
            max_tokens=500,
        )
        decision = self._safe_json(raw)
        next_agent = decision.get("next", "FINISH")
        task = decision.get("task", "")

        if next_agent not in self.agent_specs:
            next_agent = "FINISH"

        if self.verbose:
            print(f"\n🧭 supervisor -> {next_agent}" + (f"  (task: {task})" if task else ""))
        if self.on_event:
            self.on_event("route", {"next_agent": next_agent, "task": task})

        return {
            "next_agent": next_agent,
            "history": [{"agent": "supervisor", "step": state["step_count"],
                         "content": f"routed -> {next_agent}: {task}"}],
            "step_count": state["step_count"] + 1,
            "pending_task": task,
        }

    def _make_worker_node(self, name: str):
        spec = self.agent_specs[name]

        def node(state: GraphState) -> dict:
            task = state.get("pending_task") or spec.goal
            if self.verbose:
                tool_note = f" [tools: {', '.join(spec.tools)}]" if spec.tools else ""
                print(f"\n▶ {name} ({spec.role}){tool_note}\n   task: {task}")
            if self.on_event:
                self.on_event("agent_start", {"name": name, "role": spec.role, "tools": spec.tools, "task": task})

            retrieved = self.memory.query(task, k=4, exclude_agent=name)
            context = "\n---\n".join(r["text"] for r in retrieved) or "(no prior context yet)"

            prompt = WORKER_PROMPT.format(
                system_prompt=spec.system_prompt,
                requirement=state["requirement"],
                context=context,
                task=task,
            )
            worker_messages = [
                {"role": "system", "content": spec.system_prompt},
                {"role": "user", "content": prompt},
            ]
            if spec.tools:
                output = self.llm.chat_with_tools(worker_messages, tool_names=spec.tools,
                                                   max_tokens=1800, verbose=self.verbose,
                                                   on_event=self.on_event)
            else:
                output = self.llm.chat(worker_messages, max_tokens=1800)

            if self.verbose:
                print(f"   ✅ {name} done: {output[:150]}{'...' if len(output) > 150 else ''}")
            if self.on_event:
                self.on_event("agent_done", {"name": name, "output": output})

            self.memory.write(output, agent_name=name, step=state["step_count"], tag=spec.output_key)

            is_last_agent = name == list(self.agent_specs.keys())[-1]
            update = {
                "history": [{"agent": name, "step": state["step_count"], "content": output}],
            }
            if is_last_agent:
                update["final_output"] = output
            return update

        return node

    def _route(self, state: GraphState) -> str:
        return state["next_agent"]

    @staticmethod
    def _safe_json(raw: str) -> dict:
        import re
        cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            return json.loads(match.group(0)) if match else {"next": "FINISH", "task": ""}

    # ---------- public API ----------

    def run(self, requirement: str) -> dict:
        initial_state: GraphState = {
            "requirement": requirement,
            "agent_specs": {n: s.as_dict() for n, s in self.agent_specs.items()},
            "history": [],
            "next_agent": "",
            "pending_task": "",
            "step_count": 0,
            "final_output": "",
        }
        final_state = self.graph.invoke(initial_state, config={"recursion_limit": self.max_steps * 3 + 10})
        if not final_state.get("final_output"):
            # Safety net: if the graph ended without the last agent ever running,
            # fall back to the most recent worker output.
            worker_turns = [h for h in final_state["history"] if h["agent"] != "supervisor"]
            final_state["final_output"] = worker_turns[-1]["content"] if worker_turns else ""
        return final_state
