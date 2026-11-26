from minigpt.formatting import format_tool_call, make_title, slugify, to_markdown


def test_format_tool_call():
    assert format_tool_call({"name": "calculator", "args": {"expression": "2 ** 3 - 4"}, "result": "4"}) \
        == 'calculator("2 ** 3 - 4") → 4'
    assert format_tool_call({"name": "convert_units", "args": {"value": 5, "from_unit": "km", "to_unit": "mi"},
                             "result": "5 km = 3.1069 mi"}) == 'convert_units(5, "km", "mi") → 5 km = 3.1069 mi'
    assert format_tool_call({"name": "get_current_datetime", "args": {}, "result": "Monday"}) \
        == "get_current_datetime() → Monday"


def test_markdown_export_includes_tool_calls():
    md = to_markdown("Math", [
        {"role": "user", "content": "2**3-4?"},
        {"role": "assistant", "content": "It's 4.", "model": "qwen3:1.7b",
         "stats": {"tokens": 5, "seconds": 1, "tools": [
             {"name": "calculator", "args": {"expression": "2 ** 3 - 4"}, "result": "4"}]}},
    ])
    assert '> 🛠️ `calculator("2 ** 3 - 4") → 4`\n\nIt\'s 4.' in md


def test_short_prompt_becomes_title():
    assert make_title("Quiz me on Python") == "Quiz me on Python"


def test_long_prompt_is_shortened_with_ellipsis():
    title = make_title("Explain in detail how the internet works from cables to browsers", max_len=20)
    assert len(title) <= 20
    assert title.endswith("…")


def test_title_collapses_whitespace_and_handles_empty():
    assert make_title("  hello \n\n world  ") == "hello world"
    assert make_title("   ") == "New chat"


def test_markdown_export():
    md = to_markdown("Greetings", [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!", "model": "qwen3:1.7b"},
    ])
    assert md.startswith("# Greetings\n")
    assert "**🧑 You**\n\nhi" in md
    assert "**🤖 MiniGPT (qwen3:1.7b)**\n\nhello!" in md


def test_slugify():
    assert slugify("Quiz me on Python!") == "quiz-me-on-python"
    assert slugify("???") == "chat"
