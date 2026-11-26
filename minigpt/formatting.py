"""Small text helpers: chat titles, tool-call labels and Markdown export."""
from __future__ import annotations

import json
import re


def format_tool_call(tool: dict) -> str:
    """One-line label for a tool call, e.g. 'calculator("2 ** 3 - 4") → 4'."""
    args = ", ".join(json.dumps(v) if isinstance(v, str) else str(v) for v in (tool.get("args") or {}).values())
    return f"{tool['name']}({args}) → {tool['result']}"


def make_title(prompt: str, max_len: int = 40) -> str:
    """Turn the first message of a chat into a short one-line title."""
    text = " ".join(prompt.split())
    if not text:
        return "New chat"
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def to_markdown(title: str, messages: list[dict]) -> str:
    """Export a chat as a readable Markdown document."""
    lines = [f"# {title}", ""]
    for m in messages:
        if m["role"] == "user":
            who = "🧑 You"
        else:
            who = "🤖 MiniGPT" + (f" ({m['model']})" if m.get("model") else "")
        lines += [f"**{who}**", ""]
        for tool in (m.get("stats") or {}).get("tools", []):
            lines.append(f"> 🛠️ `{format_tool_call(tool)}`")
        if lines[-1].startswith("> "):
            lines.append("")
        lines += [m["content"], ""]
        sources = (m.get("stats") or {}).get("sources", [])
        if sources:
            lines += ["*Sources: " + "; ".join(format_source(i, s) for i, s in enumerate(sources, 1)) + "*", ""]
    return "\n".join(lines).rstrip() + "\n"


def format_source(number: int, source: dict) -> str:
    """'[1] notes.pdf, page 2' (text files have one page, so no page number)."""
    page = f", page {source['page']}" if source["name"].lower().endswith(".pdf") else ""
    return f"[{number}] {source['name']}{page}"


def slugify(title: str) -> str:
    """Safe file name from a chat title, e.g. 'Quiz me on Python!' -> 'quiz-me-on-python'."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "chat"
