import pytest


@pytest.fixture(autouse=True)
def local_mode_by_default(monkeypatch):
    """Tests use local (Ollama) mode unless they turn cloud mode on themselves."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
