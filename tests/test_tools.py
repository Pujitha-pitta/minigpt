from datetime import datetime

import pytest

from minigpt.tools import TOOL_FUNCTIONS, calculator, convert_units, get_current_datetime, run_tool


# ---------- calculator ----------
@pytest.mark.parametrize("expression, expected", [
    ("2 ** 3 - 4", "4"),          # the one the model got wrong without tools
    ("2 + 3 * 4", "14"),          # operator precedence
    ("(2 + 3) * 4", "20"),
    ("10 / 4", "2.5"),
    ("10 // 4", "2"),
    ("-5 + 2", "-3"),
    ("2^10", "1024"),             # ^ is accepted as power
    ("sqrt(16) * 3", "12"),
    ("round(pi, 2)", "3.14"),
    ("0.17 * 2499", "424.83"),
    ("factorial(5)", "120"),
])
def test_calculator(expression, expected):
    assert calculator(expression) == expected


@pytest.mark.parametrize("unsafe", [
    "__import__('os').system('dir')",
    "open('secret.txt').read()",
    "x + 1",
    "(1).__class__",
    "'a' * 3",
])
def test_calculator_rejects_anything_but_math(unsafe):
    with pytest.raises(ValueError):
        calculator(unsafe)


def test_calculator_blocks_huge_numbers():
    with pytest.raises(ValueError):
        calculator("9 ** 999999")
    with pytest.raises(ValueError):
        calculator("factorial(100000)")


# ---------- units ----------
@pytest.mark.parametrize("args, expected", [
    ((5, "km", "mi"), "5 km = 3.1069 mi"),
    ((5, "kilometers", "feet"), "5 km = 16404.2 ft"),
    ((100, "c", "f"), "100 c = 212 f"),
    ((0, "celsius", "kelvin"), "0 c = 273.15 k"),
    ((1, "lb", "kg"), "1 lb = 0.4536 kg"),
    (("2", "kg", "g"), "2 kg = 2000 g"),   # models sometimes send numbers as strings
])
def test_convert_units(args, expected):
    assert convert_units(*args) == expected


def test_convert_units_rejects_mixed_kinds():
    with pytest.raises(ValueError):
        convert_units(5, "km", "kg")


# ---------- date & time ----------
def test_current_datetime_format():
    text = get_current_datetime()
    parsed = datetime.strptime(text, "%A, %d %B %Y, %I:%M %p")
    assert parsed.date() == datetime.now().date()


def test_current_datetime_uses_the_visitors_time_zone():
    from zoneinfo import ZoneInfo

    from minigpt.tools import user_timezone
    token = user_timezone.set("Asia/Kolkata")
    try:
        text = get_current_datetime()
    finally:
        user_timezone.reset(token)
    expected = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p")
    assert text == expected


def test_unknown_time_zone_falls_back_to_server_time():
    from minigpt.tools import user_timezone
    token = user_timezone.set("Not/AZone")
    try:
        assert get_current_datetime() == datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
    finally:
        user_timezone.reset(token)


# ---------- run_tool ----------
def test_run_tool_returns_result():
    assert run_tool("calculator", {"expression": "6 * 7"}) == "42"


def test_run_tool_turns_errors_into_text():
    assert run_tool("calculator", {"expression": "1 / 0"}) == "Error: division by zero"
    assert run_tool("calculator", {"wrong_arg": "1"}).startswith("Error:")
    assert run_tool("delete_everything", {}) == "Error: unknown tool 'delete_everything'"


def test_run_tool_ignores_invented_arguments():
    # seen live: qwen3:1.7b called get_current_datetime(date="today")
    assert run_tool("get_current_datetime", {"date": "today"}) == get_current_datetime()
    assert run_tool("calculator", {"expression": "2 + 2", "precision": 3}) == "4"


def test_every_tool_documents_its_arguments():
    """Ollama builds the schema the model sees from these docstrings."""
    for func in TOOL_FUNCTIONS:
        assert func.__doc__
        if func.__code__.co_argcount:
            assert "Args:" in func.__doc__
