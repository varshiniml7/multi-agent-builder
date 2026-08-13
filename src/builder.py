"""
Public entry point: turn a plain-English requirement into a running,
collaborating team of agents and return the final result.
"""
import uuid

from .agent_factory import AgentFactory
from .orchestrator import Orchestrator


class MultiAgentBuilder:
    def __init__(self, max_agents: int | None = None, max_steps: int | None = None):
        self.factory = AgentFactory(max_agents=max_agents)
        self.max_steps = max_steps

    def build_and_run(self, requirement: str, session_id: str | None = None,
                       verbose: bool = True, on_event=None) -> dict:
        session_id = session_id or uuid.uuid4().hex[:8]

        if verbose:
            print(f"\n[1/3] Designing agent team for: {requirement!r}")
        specs = self.factory.generate(requirement)
        if verbose:
            for s in specs:
                print(f"   -> {s.name}: {s.role}")
        if on_event:
            on_event("team_designed", {"specs": [s.as_dict() for s in specs]})

        if verbose:
            print(f"\n[2/3] Orchestrating {len(specs)} agents (session={session_id})...")
        orchestrator = Orchestrator(specs, session_id=session_id, max_steps=self.max_steps,
                                     verbose=verbose, on_event=on_event)
        final_state = orchestrator.run(requirement)

        if verbose:
            print(f"\n[3/3] Done in {final_state['step_count']} supervisor steps.\n")
        if on_event:
            on_event("finished", {"final_output": final_state["final_output"],
                                   "step_count": final_state["step_count"]})

        return {
            "session_id": session_id,
            "agent_specs": [s.as_dict() for s in specs],
            "history": final_state["history"],
            "final_output": final_state["final_output"],
        }
