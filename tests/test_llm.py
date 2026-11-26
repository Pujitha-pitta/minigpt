from types import SimpleNamespace

import pytest

from minigpt import llm
from minigpt.llm import ReplyStats, build_messages, stream_chat


def msg(role, content):
    return {"role": role, "content": content, "id": 1, "model": None}


# ---------- memory: build_messages ----------
def test_system_prompt_goes_first():
    out = build_messages("Be nice.", [msg("user", "hi")], memory_turns=10)
    assert out == [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"}]


def test_memory_keeps_only_recent_messages():
    history = [msg("user", "1"), msg("assistant", "2"), msg("user", "3"), msg("assistant", "4"), msg("user", "5")]
    out = build_messages("", history, memory_turns=3)
    assert [m["content"] for m in out] == ["3", "4", "5"]


def test_trimmed_memory_never_starts_with_an_assistant_message():
    history = [msg("user", "1"), msg("assistant", "2"), msg("user", "3")]
    out = build_messages("", history, memory_turns=2)  # would start with "2"
    assert out == [{"role": "user", "content": "3"}]


def test_blank_system_prompt_is_skipped_and_extra_fields_dropped():
    out = build_messages("   ", [msg("user", "hi")], memory_turns=5)
    assert out == [{"role": "user", "content": "hi"}]


# ---------- speed stats ----------
def test_reply_stats():
    stats = ReplyStats(tokens=100, seconds=2.0)
    assert stats.tokens_per_sec == 50
    assert stats.label() == "100 tokens · 2.0s · 50.0 tok/s"
    assert ReplyStats(**stats.as_dict()) == stats


def test_reply_stats_with_zero_time():
    assert ReplyStats().tokens_per_sec == 0


# ---------- streaming (Ollama is faked, so no model is needed) ----------
def fake_chunk(text, done=False, eval_count=None, eval_duration=None, tool_calls=None):
    return SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=tool_calls), done=done,
                           eval_count=eval_count, eval_duration=eval_duration)


def fake_tool_call(name, arguments):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


@pytest.fixture
def fake_ollama(monkeypatch):
    calls = {}

    def fake_chat(**kwargs):
        calls.update(kwargs)
        return iter([fake_chunk("Hel"), fake_chunk("lo!"),
                     fake_chunk("", done=True, eval_count=4, eval_duration=2_000_000_000)])

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    monkeypatch.setattr(llm, "supports_thinking", lambda model: model.startswith("qwen3"))
    monkeypatch.setattr(llm, "always_thinks", lambda model: model == "qwen3:4b")
    monkeypatch.setattr(llm, "supports_tools", lambda model: False)
    return calls


def test_stream_yields_text_and_fills_stats(fake_ollama):
    stats = ReplyStats()
    chunks = list(stream_chat("gemma3:1b", [{"role": "user", "content": "hi"}], 0.7, stats))
    assert "".join(chunks) == "Hello!"
    assert stats == ReplyStats(tokens=4, seconds=2.0)
    assert fake_ollama["options"] == {"temperature": 0.7}
    assert fake_ollama["stream"] is True
    assert "think" not in fake_ollama


def test_thinking_models_get_think_false(fake_ollama):
    list(stream_chat("qwen3:1.7b", [{"role": "user", "content": "hi"}], 0.2, ReplyStats()))
    assert fake_ollama["think"] is False


def test_always_thinking_models_think_but_only_the_answer_is_shown(monkeypatch, fake_ollama):
    def thinking_then_answer(**kwargs):
        fake_ollama.update(kwargs)
        reasoning = fake_chunk("")
        reasoning.message.thinking = "Let me work this out step by step..."
        return iter([reasoning, fake_chunk("It is 4."), fake_chunk("", done=True)])

    monkeypatch.setattr(llm.ollama, "chat", thinking_then_answer)
    reply = "".join(stream_chat("qwen3:4b", [{"role": "user", "content": "2**3-4?"}], 0.2, ReplyStats()))
    assert fake_ollama["think"] is True
    assert reply == "It is 4."


def test_no_tools_sent_to_models_without_tool_support(fake_ollama):
    list(stream_chat("gemma3:1b", [{"role": "user", "content": "hi"}], 0.7, ReplyStats()))
    assert fake_ollama["tools"] is None


# ---------- the tool-calling loop ----------
@pytest.fixture
def fake_tool_ollama(monkeypatch):
    """Round 1: the model asks for the calculator. Round 2: it answers using the result."""
    requests = []

    def fake_chat(**kwargs):
        requests.append([dict(m) for m in kwargs["messages"]])
        if len(requests) == 1:
            return iter([fake_chunk("", done=True, eval_count=10, eval_duration=1_000_000_000,
                                    tool_calls=[fake_tool_call("calculator", {"expression": "2 ** 3 - 4"})])])
        return iter([fake_chunk("The answer is 4."),
                     fake_chunk("", done=True, eval_count=6, eval_duration=500_000_000)])

    monkeypatch.setattr(llm.ollama, "chat", fake_chat)
    monkeypatch.setattr(llm, "supports_thinking", lambda model: False)
    monkeypatch.setattr(llm, "always_thinks", lambda model: False)
    monkeypatch.setattr(llm, "supports_tools", lambda model: True)
    return requests


def test_tool_call_is_run_and_result_sent_back(fake_tool_ollama):
    stats = ReplyStats()
    reply = "".join(stream_chat("qwen3:1.7b", [{"role": "user", "content": "2**3-4?"}], 0.2, stats))

    assert reply == "The answer is 4."
    assert stats.tools == [{"name": "calculator", "args": {"expression": "2 ** 3 - 4"}, "result": "4"}]
    # stats add up across both rounds
    assert stats.tokens == 16 and stats.seconds == pytest.approx(1.5)
    # second request carries the tool call and its result
    second = fake_tool_ollama[1]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["function"]["name"] == "calculator"
    assert second[-1] == {"role": "tool", "content": "4", "tool_name": "calculator"}


def test_tool_hint_is_added_to_the_system_prompt(fake_tool_ollama):
    list(stream_chat("qwen3:1.7b", [{"role": "system", "content": "Be nice."},
                                    {"role": "user", "content": "hi"}], 0.2, ReplyStats()))
    system = fake_tool_ollama[0][0]
    assert system["role"] == "system"
    assert system["content"].startswith("Be nice.") and llm.TOOL_HINT in system["content"]


def test_tools_can_be_switched_off(fake_tool_ollama, monkeypatch):
    calls = {}
    monkeypatch.setattr(llm.ollama, "chat", lambda **kw: calls.update(kw) or iter([fake_chunk("ok", done=True)]))
    list(stream_chat("qwen3:1.7b", [{"role": "user", "content": "hi"}], 0.2, ReplyStats(), use_tools=False))
    assert calls["tools"] is None
    assert all(llm.TOOL_HINT not in m["content"] for m in calls["messages"])


def test_endless_tool_calls_are_stopped(monkeypatch):
    def always_tools(**kwargs):
        return iter([fake_chunk("", done=True, tool_calls=[fake_tool_call("get_current_datetime", {})])])

    monkeypatch.setattr(llm.ollama, "chat", always_tools)
    monkeypatch.setattr(llm, "supports_thinking", lambda model: False)
    monkeypatch.setattr(llm, "always_thinks", lambda model: False)
    monkeypatch.setattr(llm, "supports_tools", lambda model: True)
    stats = ReplyStats()
    reply = "".join(stream_chat("qwen3:1.7b", [{"role": "user", "content": "loop"}], 0.2, stats))
    assert "Stopped" in reply
    assert len(stats.tools) == llm.MAX_TOOL_ROUNDS
