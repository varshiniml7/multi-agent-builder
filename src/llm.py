"""
Thin wrapper around Groq's chat completion API so the rest of the codebase
never has to think about SDK details, retries, or model selection.
"""
from groq import Groq
from .config import config
from . import tools as tool_lib


class GroqLLM:
    def __init__(self, model: str | None = None, temperature: float = 0.3):
        config.validate()
        self.client = Groq(api_key=config.groq_api_key)
        self.model = model or config.groq_model
        self.temperature = temperature

    def chat(self, messages: list[dict], temperature: float | None = None,
              max_tokens: int = 2048) -> str:
        """messages: [{"role": "system"|"user"|"assistant", "content": "..."}]"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def chat_with_tools(self, messages: list[dict], tool_names: list[str],
                         temperature: float | None = None, max_tokens: int = 2048,
                         max_tool_rounds: int = 6, verbose: bool = False,
                         on_event=None) -> str:
        """
        Runs the standard tool-calling loop: give the model tools, let it call
        them, feed results back, repeat until it answers in plain text (or we
        hit max_tool_rounds as a safety cap).

        on_event(kind, payload): optional callback fired for "tool_call" and
        "tool_result" events, so a UI (CLI print, Streamlit, etc.) can show
        live progress without this module knowing anything about the UI.
        """
        messages = list(messages)  # don't mutate the caller's list
        schemas = tool_lib.get_schemas(tool_names)

        for _ in range(max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=schemas,
                tool_choice="auto",
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=max_tokens,
            )
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                return msg.content or ""

            # Record the assistant's tool-call turn, then execute each call.
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            })
            for tc in tool_calls:
                import json
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                if verbose:
                    print(f"   [tool call] {tc.function.name}({args})")
                if on_event:
                    on_event("tool_call", {"name": tc.function.name, "args": args})

                result = tool_lib.call_tool(tc.function.name, args)

                if verbose:
                    print(f"   [tool result] {result[:200]}")
                if on_event:
                    on_event("tool_result", {"name": tc.function.name, "result": result})

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        # Hit the round cap -- ask once more for a final answer, no more tool calls.
        final = self.client.chat.completions.create(
            model=self.model,
            messages=messages + [{"role": "user", "content": "Give your final answer now, no more tool calls."}],
            temperature=temperature if temperature is not None else self.temperature,
            max_tokens=max_tokens,
        )
        return final.choices[0].message.content or ""
