"""Talks to the local model through Ollama: builds the prompt, runs tools, streams the reply, measures speed."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

import ollama

from minigpt.tools import TOOL_FUNCTIONS, run_tool

MAX_TOOL_ROUNDS = 5  # stop runaway loops if the model keeps calling tools

TOOL_HINT = (
    "You can call tools. For ANY arithmetic, call the calculator tool instead of working it out yourself. "
    "For questions about today's date, the day or the time, call get_current_datetime. "
    "For unit conversions, call convert_units. Use the tool results in your answer."
)


@dataclass
class ReplyStats:
    """How long a reply took, how many tokens it had, and which tools it used."""
    tokens: int = 0
    seconds: float = 0.0
    tools: list[dict] = field(default_factory=list)  # [{"name", "args", "result"}, ...]
    sources: list[dict] = field(default_factory=list)  # file excerpts used: [{"name", "page", "text"}, ...]

    @property
    def tokens_per_sec(self) -> float:
        return self.tokens / self.seconds if self.seconds > 0 else 0.0

    def as_dict(self) -> dict:
        data = {"tokens": self.tokens, "seconds": round(self.seconds, 2)}
        if self.tools:
            data["tools"] = self.tools
        if self.sources:
            data["sources"] = self.sources
        return data

    def label(self) -> str:
        return f"{self.tokens} tokens · {self.seconds:.1f}s · {self.tokens_per_sec:.1f} tok/s"


def list_models() -> list[str]:
    """Names of the models Ollama has downloaded. Raises if Ollama isn't running."""
    return [m.model for m in ollama.list().models]


@lru_cache(maxsize=None)
def _capabilities(model: str) -> tuple[str, ...]:
    try:
        return tuple(ollama.show(model).capabilities or ())
    except Exception:
        return ()


def supports_thinking(model: str) -> bool:
    """Thinking models (like qwen3) can skip showing their reasoning; others reject that option."""
    return "thinking" in _capabilities(model)


@lru_cache(maxsize=None)
def always_thinks(model: str) -> bool:
    """'Thinking' editions (e.g. qwen3:4b, a Qwen3 Thinking-2507 build) can't switch reasoning off.

    Asking them not to think makes Ollama mix the reasoning into the answer, so instead we let
    them think and keep only the answer.
    """
    try:
        finetune = ollama.show(model).modelinfo.get("general.finetune") or ""
    except Exception:
        return False
    return "thinking" in finetune.lower()


def supports_tools(model: str) -> bool:
    """Only some models were trained to call tools (qwen3 can, gemma3:1b can't)."""
    return "tools" in _capabilities(model)


def build_messages(system_prompt: str, history: list[dict], memory_turns: int) -> list[dict]:
    """The model's 'memory': the system prompt plus the last `memory_turns` messages.

    The trimmed history always starts with a user message, and only role/content are sent.
    """
    recent = history[-memory_turns:] if memory_turns > 0 else []
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    messages = [{"role": m["role"], "content": m["content"]} for m in recent]
    if system_prompt.strip():
        messages.insert(0, {"role": "system", "content": system_prompt.strip()})
    return messages


def _with_tool_hint(messages: list[dict]) -> list[dict]:
    """Tell the model about its tools (small models rarely use them without a nudge)."""
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{messages[0]['content']}\n\n{TOOL_HINT}"}, *messages[1:]]
    return [{"role": "system", "content": TOOL_HINT}, *messages]


def stream_chat(model: str, messages: list[dict], temperature: float, stats: ReplyStats,
                use_tools: bool = True) -> Iterator[str]:
    """Yield the reply text chunk by chunk, running any tools the model calls along the way.

    The tool-calling loop:
      1. send the conversation (+ tool schemas) to the model
      2. if it asks for tools, run them and add their results to the conversation
      3. repeat until the model answers in plain text
    `stats` collects the token counts, timing and tool calls of all rounds.
    """
    tools = TOOL_FUNCTIONS if use_tools and supports_tools(model) else None
    convo = _with_tool_hint(messages) if tools else list(messages)
    # Reasoning arrives in chunk.message.thinking, which isn't shown; only the answer is streamed.
    extra = {"think": always_thinks(model)} if supports_thinking(model) else {}

    for _ in range(MAX_TOOL_ROUNDS):
        text, tool_calls = "", []
        for chunk in ollama.chat(model=model, messages=convo, tools=tools, stream=True,
                                 options={"temperature": temperature}, **extra):
            if chunk.message.content:
                text += chunk.message.content
                yield chunk.message.content
            if chunk.message.tool_calls:
                tool_calls.extend(chunk.message.tool_calls)
            if chunk.done:
                stats.tokens += chunk.eval_count or 0
                stats.seconds += (chunk.eval_duration or 0) / 1e9  # Ollama reports nanoseconds

        if not tool_calls:
            return  # plain-text answer: done

        calls = [{"function": {"name": c.function.name, "arguments": dict(c.function.arguments or {})}}
                 for c in tool_calls]
        convo.append({"role": "assistant", "content": text, "tool_calls": calls})
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            result = run_tool(name, args)
            stats.tools.append({"name": name, "args": args, "result": result})
            convo.append({"role": "tool", "content": result, "tool_name": name})

    yield "\n\n_(Stopped: the model kept calling tools without answering.)_"
