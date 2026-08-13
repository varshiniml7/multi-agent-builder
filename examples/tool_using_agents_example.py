"""
A concrete example that actually DOES something end-to-end, not just
summarizes text: a market-research agent searches the live web, a data
analyst agent runs real calculations, and a report agent writes a file to
disk -- all auto-generated and orchestrated from one plain-English ask.

Run:
    python -m examples.tool_using_agents_example
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.builder import MultiAgentBuilder

REQUIREMENT = (
    "Research the current average price of a mid-range NVIDIA GPU for AI workloads. "
    "Then calculate the total cost for buying 8 of them plus 18% import tax. "
    "Finally, write a short procurement summary to a file called 'gpu_procurement.md' "
    "including the unit price, total cost, and a one-line recommendation."
)

if __name__ == "__main__":
    # max_agents/max_steps kept small: this task naturally needs ~3 agents
    # (researcher -> analyst -> report writer) and shouldn't need more than
    # a handful of supervisor routing steps.
    builder = MultiAgentBuilder(max_agents=4, max_steps=8)
    result = builder.build_and_run(REQUIREMENT)

    print("\nAuto-generated agent team (with tools assigned by the factory):")
    for spec in result["agent_specs"]:
        tools = ", ".join(spec["tools"]) or "none"
        print(f" - {spec['name']} ({spec['role']}) | tools: {tools}")

    print("\nFinal deliverable:\n")
    print(result["final_output"])
    print("\nCheck ./agent_outputs/gpu_procurement.md for the file the report agent wrote.")
