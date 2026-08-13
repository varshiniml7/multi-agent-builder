"""
CLI entrypoint.

Usage:
    python -m src.cli "Research the latest trends in solid-state batteries,
    write a 400-word summary, and fact-check it before finalizing."
"""
import argparse
import json
import sys

from .builder import MultiAgentBuilder


def main():
    parser = argparse.ArgumentParser(description="Automatic Multi-Agent Builder")
    parser.add_argument("requirement", type=str, help="Plain-English description of what you need done")
    parser.add_argument("--max-agents", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save", type=str, default=None, help="Path to save the full run transcript as JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress the live step-by-step trace")
    args = parser.parse_args()

    builder = MultiAgentBuilder(max_agents=args.max_agents, max_steps=args.max_steps)
    result = builder.build_and_run(args.requirement, verbose=not args.quiet)

    print("=" * 70)
    print("FINAL OUTPUT")
    print("=" * 70)
    print(result["final_output"])

    if args.save:
        with open(args.save, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nFull transcript saved to {args.save}")


if __name__ == "__main__":
    sys.exit(main())
