"""Cloud mode: use a free, OpenAI-compatible cloud API instead of Ollama.

Free hosting (like Streamlit Community Cloud) has no GPU, so it can't run local models.
When an API key is set (an environment variable, or a Streamlit secret), MiniGPT talks
to that provider instead. Without a key, nothing changes: Ollama is used as usual.

Supported providers (the first key found is used):
  GEMINI_API_KEY  Google Gemini (free key from https://aistudio.google.com/apikey)
  GROQ_API_KEY    Groq          (free key from https://console.groq.com/keys)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Provider:
    name: str
    env_var: str
    base_url: str
    preferred_models: tuple[str, ...]  # good chat models with tool calling, best first
    must_contain: str = ""             # ids must include this (e.g. "gemini")
    hide: tuple[str, ...] = ()         # non-chat models (speech, images, embeddings...)


PROVIDERS = [
    Provider(
        name="Google Gemini", env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        preferred_models=("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.5-pro"),
        must_contain="gemini",
        hide=("embed", "tts", "image", "audio", "live", "vision", "aqa", "robotics", "computer-use"),
    ),
    Provider(
        name="Groq", env_var="GROQ_API_KEY", base_url="https://api.groq.com/openai/v1",
        preferred_models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant",
                          "openai/gpt-oss-120b", "openai/gpt-oss-20b"),
        hide=("whisper", "tts", "guard", "playai", "orpheus", "compound", "embed"),
    ),
]


def provider() -> Provider | None:
    """The provider whose API key is set, or None (local Ollama mode)."""
    return next((p for p in PROVIDERS if os.environ.get(p.env_var)), None)


def enabled() -> bool:
    return provider() is not None


@lru_cache(maxsize=4)
def _client(base_url: str, key: str):
    from openai import OpenAI  # only needed in cloud mode
    return OpenAI(api_key=key, base_url=base_url)


def client():
    p = provider()
    return _client(p.base_url, os.environ[p.env_var])


def is_chat_model(p: Provider, model_id: str) -> bool:
    name = model_id.lower()
    return p.must_contain in name and not any(word in name for word in p.hide)


def list_models() -> list[str]:
    """Chat models the provider offers, the recommended ones first."""
    p = provider()
    ids = {m.id.removeprefix("models/") for m in client().models.list().data}  # Gemini ids start with "models/"
    available = sorted(m for m in ids if is_chat_model(p, m))
    preferred = [m for m in p.preferred_models if m in available]
    return preferred + [m for m in available if m not in preferred]


def tool_schemas(functions) -> list[dict]:
    """OpenAI-style tool schemas, built from each function's type hints and docstring."""
    from ollama._utils import convert_function_to_tool
    return [convert_function_to_tool(f).model_dump(exclude_none=True) for f in functions]
