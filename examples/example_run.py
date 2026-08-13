"""
Example: run the builder programmatically instead of via the CLI.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.builder import MultiAgentBuilder

if __name__ == "__main__":
    requirement = (
        "Research the pros and cons of remote work for software teams, "
        "write a balanced 500-word article about it, then have an editor "
        "review and tighten the article before finalizing."
    )

    builder = MultiAgentBuilder(max_agents=4, max_steps=8)
    result = builder.build_and_run(requirement)

    print("\nAgents auto-generated for this task:")
    for spec in result["agent_specs"]:
        print(f" - {spec['name']} ({spec['role']})")

    print("\nFinal deliverable:\n")
    print(result["final_output"])
