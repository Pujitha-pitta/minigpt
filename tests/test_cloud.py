"""Cloud mode (Groq's OpenAI-compatible API). The API is faked, so no key or network is needed."""
from types import SimpleNamespace as NS

import pytest

from minigpt import cloud, llm
from minigpt.llm import ReplyStats, stream_chat
from minigpt.tools import TOOL_FUNCTIONS


def text_chunk(text):
    return NS(usage=None, choices=[NS(delta=NS(content=text, tool_calls=None))])


def tool_chunk(index, id=None, name=None, arguments=None):
    part = NS(index=index, id=id, function=NS(name=name, arguments=arguments))
    return NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=[part]))])


def usage_chunk(tokens):
    return NS(usage=NS(completion_tokens=tokens), choices=[])


class FakeClient:
    """Plays back one list of chunks per request, and records the requests."""

    def __init__(self, *rounds, models=()):
        self.rounds, self.requests = list(rounds), []
        self.chat = NS(completions=NS(create=self._create))
        self.models = NS(list=lambda: NS(data=[NS(id=m) for m in models]))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": [dict(m) for m in kwargs["messages"]]})
        return iter(self.rounds.pop(0))


@pytest.fixture
def use_cloud(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def install(client):
        monkeypatch.setattr(cloud, "client", lambda: client)
        return client
    return install


def test_ollama_is_used_without_a_key():
    assert not cloud.enabled()


def test_key_turns_on_cloud_mode(use_cloud):
    assert cloud.enabled()
    assert llm.supports_tools("llama-3.3-70b-versatile")
    assert not llm.always_thinks("llama-3.3-70b-versatile")


def test_model_list_hides_non_chat_models_and_puts_recommended_first(use_cloud):
    use_cloud(FakeClient(models=["whisper-large-v3", "llama-3.1-8b-instant", "meta-llama/llama-guard-4-12b",
                                 "zeta-model", "llama-3.3-70b-versatile", "playai-tts"]))
    assert llm.list_models() == ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "zeta-model"]


def test_gemini_key_is_used_first(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert cloud.provider().name == "Groq"
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert cloud.provider().name == "Google Gemini"


def test_gemini_model_list(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    fake = FakeClient(models=["models/gemini-2.5-flash", "models/text-embedding-004", "models/gemini-2.5-flash-preview-tts",
                              "models/gemini-2.0-flash", "models/gemini-zeta", "models/imagen-4.0-generate-001",
                              "models/gemini-2.5-flash-image"])
    monkeypatch.setattr(cloud, "client", lambda: fake)
    assert llm.list_models() == ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-zeta"]


def test_whole_tool_calls_without_index_or_id(use_cloud):
    """Gemini sends each tool call in one piece, and may leave out the index."""
    part = NS(index=None, id=None, function=NS(name="calculator", arguments='{"expression": "6 * 7"}'))
    round1 = [NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=[part]))])]
    client = use_cloud(FakeClient(round1, [text_chunk("42")]))
    stats = ReplyStats()
    assert "".join(stream_chat("gemini-2.5-flash", [{"role": "user", "content": "6*7"}], 0.2, stats)) == "42"
    assert stats.tools[0]["result"] == "42"
    sent = client.requests[1]["messages"]
    assert sent[-1]["tool_call_id"] == sent[-2]["tool_calls"][0]["id"] == "call_0"


def test_gemini_thought_signature_is_sent_back(use_cloud):
    """Gemini 3 rejects the follow-up request (400) unless each tool call's signature is returned."""
    signature = {"google": {"thought_signature": "sig-123"}}
    part = NS(index=0, id="c1", function=NS(name="calculator", arguments='{"expression": "1 + 1"}'),
              model_extra={"extra_content": signature})
    round1 = [NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=[part]))])]
    client = use_cloud(FakeClient(round1, [text_chunk("2")]))
    list(stream_chat("gemini-3.1-flash-lite", [{"role": "user", "content": "1+1"}], 0.2, ReplyStats()))
    assert client.requests[1]["messages"][-2]["tool_calls"][0]["extra_content"] == signature


def test_error_message_reads_gemini_error_bodies():
    gemini = NS(status_code=400, body=[{"error": {"code": 400, "message": "Function call is missing a thought_signature."}}])
    assert cloud.error_message(gemini) == "400 Function call is missing a thought_signature."
    groq = NS(status_code=429, body={"error": {"message": "Rate limit reached"}})
    assert cloud.error_message(groq) == "429 Rate limit reached"
    assert cloud.error_message(ValueError("boom")) == "boom"


def test_tool_schemas_come_from_the_docstrings():
    schemas = {s["function"]["name"]: s for s in cloud.tool_schemas(TOOL_FUNCTIONS)}
    assert set(schemas) == {"calculator", "get_current_datetime", "convert_units"}
    params = schemas["convert_units"]["function"]["parameters"]
    assert params["required"] == ["value", "from_unit", "to_unit"]
    assert schemas["calculator"]["type"] == "function"


def test_plain_answer_streams_and_counts_tokens(use_cloud):
    client = use_cloud(FakeClient([text_chunk("Hel"), text_chunk("lo!"), usage_chunk(5)]))
    stats = ReplyStats()
    reply = "".join(stream_chat("llama-3.3-70b-versatile", [{"role": "user", "content": "hi"}], 0.4, stats))
    assert reply == "Hello!"
    assert stats.tokens == 5 and stats.seconds > 0
    request = client.requests[0]
    assert request["stream"] is True and request["temperature"] == 0.4
    assert {t["function"]["name"] for t in request["tools"]} == {"calculator", "get_current_datetime",
                                                                 "convert_units"}


def test_streamed_tool_call_pieces_are_joined_run_and_sent_back(use_cloud):
    # Round 1: the calculator call arrives in 3 pieces, as the real API streams it.
    round1 = [tool_chunk(0, id="call_1", name="calculator", arguments='{"expres'),
              tool_chunk(0, arguments='sion": "2 ** 3'),
              tool_chunk(0, arguments=' - 4"}'), usage_chunk(12)]
    round2 = [text_chunk("The answer is 4."), usage_chunk(6)]
    client = use_cloud(FakeClient(round1, round2))
    stats = ReplyStats()

    reply = "".join(stream_chat("llama-3.3-70b-versatile", [{"role": "user", "content": "2**3-4?"}], 0.2, stats))

    assert reply == "The answer is 4."
    assert stats.tools == [{"name": "calculator", "args": {"expression": "2 ** 3 - 4"}, "result": "4"}]
    assert stats.tokens == 18
    second = client.requests[1]["messages"]
    assert second[-2]["tool_calls"][0] == {"id": "call_1", "type": "function", "function": {
        "name": "calculator", "arguments": '{"expression": "2 ** 3 - 4"}'}}
    assert second[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "4"}


def test_two_tools_in_one_round_and_bad_json(use_cloud):
    round1 = [tool_chunk(0, id="a", name="get_current_datetime", arguments="{}"),
              tool_chunk(1, id="b", name="calculator", arguments="not json")]
    client = use_cloud(FakeClient(round1, [text_chunk("Done.")]))
    stats = ReplyStats()
    assert "".join(stream_chat("m", [{"role": "user", "content": "x"}], 0.2, stats)) == "Done."
    assert [t["name"] for t in stats.tools] == ["get_current_datetime", "calculator"]
    assert stats.tools[1]["result"].startswith("Error:")  # broken arguments become an error the model can see
    assert [m["tool_call_id"] for m in client.requests[1]["messages"][-2:]] == ["a", "b"]


def test_tools_can_be_switched_off_in_cloud_mode(use_cloud):
    client = use_cloud(FakeClient([text_chunk("ok")]))
    list(stream_chat("m", [{"role": "user", "content": "hi"}], 0.2, ReplyStats(), use_tools=False))
    assert "tools" not in client.requests[0]


def test_endless_tool_calls_are_stopped_in_cloud_mode(use_cloud):
    loop = [tool_chunk(0, id="t", name="get_current_datetime", arguments="{}")]
    use_cloud(FakeClient(*[list(loop) for _ in range(llm.MAX_TOOL_ROUNDS)]))
    stats = ReplyStats()
    assert "Stopped" in "".join(stream_chat("m", [{"role": "user", "content": "x"}], 0.2, stats))
    assert len(stats.tools) == llm.MAX_TOOL_ROUNDS
