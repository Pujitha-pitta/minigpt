"""Talks to the model: builds the prompt, runs tools, streams the reply, measures speed.

Uses the local Ollama models by default, or Groq's cloud API when a GROQ_API_KEY is set (see cloud.py).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

import ollama

from minigpt import cloud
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
    """Names of the available models. Raises if Ollama isn't running (or the cloud API can't be reached)."""
    if cloud.enabled():
        return cloud.list_models()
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
    if cloud.enabled():
        return False
    try:
        finetune = ollama.show(model).modelinfo.get("general.finetune") or ""
    except Exception:
        return False
    return "thinking" in finetune.lower()


def supports_tools(model: str) -> bool:
    """Only some models were trained to call tools (qwen3 can, gemma3:1b can't)."""
    if cloud.enabled():
        return True  # the cloud models offered all support tools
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
    if cloud.enabled():
        yield from _stream_cloud(model, messages, temperature, stats, use_tools)
        return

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

    yield STOPPED_NOTE


STOPPED_NOTE = "\n\n_(Stopped: the model kept calling tools without answering.)_"


def _stream_cloud(model: str, messages: list[dict], temperature: float, stats: ReplyStats,
                  use_tools: bool) -> Iterator[str]:
    """The same tool-calling loop as stream_chat, over Groq's OpenAI-compatible API.

    Differences from Ollama: tool calls arrive in pieces (their JSON arguments are streamed as
    text and must be joined), each call has an id that its result must refer to, and token usage
    comes in a final chunk, so the time is measured here.
    """
    tools = cloud.tool_schemas(TOOL_FUNCTIONS) if use_tools else None
    convo = _with_tool_hint(messages) if tools else list(messages)

    for _ in range(MAX_TOOL_ROUNDS):
        text, calls = "", {}  # calls: index -> {"id", "name", "arguments" (JSON text)}
        started = time.perf_counter()
        stream = cloud.client().chat.completions.create(
            model=model, messages=convo, temperature=temperature, stream=True,
            stream_options={"include_usage": True}, **({"tools": tools} if tools else {}))
        for chunk in stream:
            if chunk.usage:
                stats.tokens += chunk.usage.completion_tokens or 0
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text += delta.content
                yield delta.content
            for position, part in enumerate(delta.tool_calls or []):
                # Groq streams each call in pieces under one index; Gemini sends whole calls, sometimes without one.
                index = part.index if part.index is not None else len(calls) + position
                call = calls.setdefault(index, {"id": f"call_{index}", "name": "", "arguments": ""})
                call["id"] = part.id or call["id"]
                # Gemini 3 attaches a "thought signature" to each call and rejects the next request (400)
                # unless it's sent back unchanged, so keep any extra fields the provider adds.
                extra = (getattr(part, "model_extra", None) or {}).get("extra_content")
                if extra:
                    call["extra_content"] = extra
                if part.function:
                    call["name"] += part.function.name or ""
                    call["arguments"] += part.function.arguments or ""
        stats.seconds += time.perf_counter() - started

        if not calls:
            return

        ordered = [calls[i] for i in sorted(calls)]
        convo.append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]},
             **({"extra_content": c["extra_content"]} if "extra_content" in c else {})}
            for c in ordered]})
        for c in ordered:
            try:
                args = json.loads(c["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = run_tool(c["name"], args if isinstance(args, dict) else {})
            stats.tools.append({"name": c["name"], "args": args, "result": result})
            convo.append({"role": "tool", "tool_call_id": c["id"], "content": result})

    yield STOPPED_NOTE
