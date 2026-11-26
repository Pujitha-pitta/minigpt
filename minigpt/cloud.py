"""Cloud mode: use Groq's free, OpenAI-compatible API instead of Ollama.

Free hosting (like Streamlit Community Cloud) has no GPU, so it can't run local models.
When a GROQ_API_KEY is set (an environment variable, or a Streamlit secret), MiniGPT
talks to Groq instead. Without a key, nothing changes: Ollama is used as usual.
"""
from __future__ import annotations

import os
from functools import lru_cache

BASE_URL = "https://api.groq.com/openai/v1"

# Good general chat models with tool calling, best first. Only ones Groq actually offers are shown.
PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
# Groq also serves speech, moderation and other non-chat models: hide those.
_NOT_CHAT = ("whisper", "tts", "guard", "playai", "orpheus", "compound", "embed")


def api_key() -> str | None:
    return os.environ.get("GROQ_API_KEY") or None


def enabled() -> bool:
    return api_key() is not None


@lru_cache(maxsize=1)
def client():
    from openai import OpenAI  # only needed in cloud mode
    return OpenAI(api_key=api_key(), base_url=BASE_URL)


def list_models() -> list[str]:
    """Chat models Groq offers, the recommended ones first."""
    available = sorted(m.id for m in client().models.list().data
                       if not any(word in m.id.lower() for word in _NOT_CHAT))
    preferred = [m for m in PREFERRED_MODELS if m in available]
    return preferred + [m for m in available if m not in preferred]


def tool_schemas(functions) -> list[dict]:
    """OpenAI-style tool schemas, built from each function's type hints and docstring."""
    from ollama._utils import convert_function_to_tool
    return [convert_function_to_tool(f).model_dump(exclude_none=True) for f in functions]
