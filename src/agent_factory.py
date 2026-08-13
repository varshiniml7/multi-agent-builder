"""
The core "automatic" part of the builder: given a plain-English requirement,
ask an LLM to design a team of specialized agents (role, goal, backstory,
system prompt) capable of fulfilling it -- no manual agent configuration or
workflow wiring required from the user.
"""
import json
import re
from dataclasses import dataclass, field

from .llm import GroqLLM
from .config import config

FACTORY_SYSTEM_PROMPT = """You are an expert multi-agent systems architect.

Given a user's requirement, design a small team of specialized AI agents that
together can fulfill it. Favor the fewest agents that give real division of
labor (e.g. a researcher, a writer, a critic) over padding the team.

Each agent may optionally be given tools from this registry:
- "web_search": search the live web for current information
- "run_python": execute sandboxed Python for calculations/data analysis (no imports, no files)
- "write_file": save final text deliverables to disk
- "describe_database": list tables/columns/row-counts in the internal database (give this alongside query_database)
- "query_database": run a read-only SQL SELECT query against the internal database and get real rows back

Only give an agent tools it actually needs for its job. Agents that just
reason over text they're handed (e.g. an editor) usually need none.

Respond with ONLY a JSON array (no prose, no markdown fences). Each element:
{
  "name": "short_snake_case_id",
  "role": "one-line role title",
  "goal": "what this agent is trying to accomplish",
  "backstory": "1-2 sentences giving the agent relevant expertise/persona",
  "system_prompt": "the full system prompt this agent should be run with",
  "output_key": "short_snake_case_name for what this agent produces",
  "tools": ["list", "of", "tool", "names", "or", "empty", "array"]
}

The LAST agent in the array should always be responsible for producing the
final, user-facing deliverable (e.g. a "final_editor" or "synthesizer").
"""


@dataclass
class AgentSpec:
    name: str
    role: str
    goal: str
    backstory: str
    system_prompt: str
    output_key: str = "output"
    tools: list = field(default_factory=list)

    def as_dict(self):
        return {
            "name": self.name, "role": self.role, "goal": self.goal,
            "backstory": self.backstory, "system_prompt": self.system_prompt,
            "output_key": self.output_key, "tools": self.tools,
        }


class AgentFactory:
    def __init__(self, llm: GroqLLM | None = None, max_agents: int | None = None):
        self.llm = llm or GroqLLM(temperature=0.2)
        self.max_agents = max_agents or config.max_agents

    def generate(self, requirement: str) -> list[AgentSpec]:
        user_prompt = (
            f'User requirement: "{requirement}"\n\n'
            f"Design a team of at most {self.max_agents} specialized agents. "
            f"Return ONLY the JSON array described in the system prompt."
        )
        raw = self.llm.chat(
            [
                {"role": "system", "content": FACTORY_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=2500,
        )
        specs_data = self._parse_json_array(raw)
        specs = [AgentSpec(**s) for s in specs_data[: self.max_agents]]
        if not specs:
            raise ValueError("Agent factory returned no usable agent specs.")
        return specs

    @staticmethod
    def _parse_json_array(raw: str) -> list[dict]:
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(json)?", "", cleaned.strip())
        cleaned = re.sub(r"```$", "", cleaned.strip())
        cleaned = cleaned.strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: grab the first [...] block in case the model added prose.
            match = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if not match:
                raise ValueError(f"Could not parse agent specs from LLM output:\n{raw}")
            data = json.loads(match.group(0))
        if not isinstance(data, list):
            raise ValueError("Expected a JSON array of agent specs.")
        return data
