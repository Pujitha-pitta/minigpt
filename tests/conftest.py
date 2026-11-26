import pytest


@pytest.fixture(autouse=True)
def local_mode_by_default(monkeypatch):
    """Tests use local (Ollama) mode unless they turn cloud mode on themselves."""
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
