"""Tools the model can call: real Python functions for things small models get wrong.

Ollama turns each function's signature + docstring (the "Args:" section) into the
schema the model sees, so keep the docstrings accurate.
"""
from __future__ import annotations

import ast
import inspect
import math
import operator
from contextvars import ContextVar
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


# ---------------------------------------------------------------- calculator
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "round": round, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _evaluate(node):
    """Safely evaluate a parsed math expression: numbers, operators and whitelisted functions only."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        args = [_evaluate(a) for a in node.args]
        if node.func.id == "factorial" and args and args[0] > 1000:
            raise ValueError("number too large for factorial")
        return _FUNCS[node.func.id](*args)
    raise ValueError("unsupported expression (only numbers, + - * / // % ** and math functions are allowed)")


def calculator(expression: str) -> str:
    """Calculate a math expression exactly. Use this for ANY arithmetic instead of guessing.

    Args:
        expression: The math expression, e.g. "2 ** 3 - 4" or "sqrt(16) * 3". Supports + - * / // % ** and parentheses, plus sqrt, sin, cos, tan, log, log10, exp, abs, round, floor, ceil, factorial, pi and e.
    """
    expr = str(expression).replace("^", "**").replace("×", "*").replace("÷", "/")
    result = _evaluate(ast.parse(expr, mode="eval"))
    if isinstance(result, float):
        if result.is_integer() and abs(result) < 1e15:
            result = int(result)
        else:
            result = round(result, 10)
    return str(result)


# ---------------------------------------------------------------- date & time
# The user's time zone (e.g. "Asia/Kolkata"). On a cloud server the machine's clock is usually UTC,
# so the app sets this per visitor from their browser. A ContextVar keeps visitors separate.
user_timezone: ContextVar[str | None] = ContextVar("user_timezone", default=None)


def get_current_datetime() -> str:
    """Get the current local date, day of the week and time. Use this for any question about today, now or dates."""
    tz = None
    if user_timezone.get():
        try:
            tz = ZoneInfo(user_timezone.get())
        except (ZoneInfoNotFoundError, ValueError):
            tz = None
    now = datetime.now(tz) if tz else datetime.now()
    return now.strftime("%A, %d %B %Y, %I:%M %p")


# ---------------------------------------------------------------- unit conversion
_LENGTH_M = {"m": 1, "km": 1000, "cm": 0.01, "mm": 0.001, "mi": 1609.344, "yd": 0.9144, "ft": 0.3048, "in": 0.0254}
_MASS_KG = {"kg": 1, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125}
_TEMPS = {"c", "f", "k"}
_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "centimeter": "cm", "centimeters": "cm", "millimeter": "mm", "millimeters": "mm",
    "mile": "mi", "miles": "mi", "yard": "yd", "yards": "yd",
    "foot": "ft", "feet": "ft", "inch": "in", "inches": "in",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg", "gram": "g", "grams": "g",
    "pound": "lb", "pounds": "lb", "lbs": "lb", "ounce": "oz", "ounces": "oz",
    "celsius": "c", "°c": "c", "fahrenheit": "f", "°f": "f", "kelvin": "k",
}


def _unit(name: str) -> str:
    key = str(name).strip().lower()
    return _ALIASES.get(key, key)


def _to_celsius(value: float, unit: str) -> float:
    return {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[unit]


def _from_celsius(value: float, unit: str) -> float:
    return {"c": value, "f": value * 9 / 5 + 32, "k": value + 273.15}[unit]


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between units of length, weight or temperature.

    Args:
        value: The number to convert, e.g. 5
        from_unit: Unit to convert from: km, m, cm, mm, mi, yd, ft, in, kg, g, lb, oz, c, f or k
        to_unit: Unit to convert to (same list as from_unit, and the same kind of unit)
    """
    value = float(value)
    src, dst = _unit(from_unit), _unit(to_unit)
    if src in _TEMPS and dst in _TEMPS:
        result = _from_celsius(_to_celsius(value, src), dst)
    elif src in _LENGTH_M and dst in _LENGTH_M:
        result = value * _LENGTH_M[src] / _LENGTH_M[dst]
    elif src in _MASS_KG and dst in _MASS_KG:
        result = value * _MASS_KG[src] / _MASS_KG[dst]
    else:
        raise ValueError(f"can't convert {from_unit} to {to_unit}")
    return f"{value:g} {src} = {round(result, 4):g} {dst}"


# ---------------------------------------------------------------- registry
TOOL_FUNCTIONS = [calculator, get_current_datetime, convert_units]
TOOLS_BY_NAME = {f.__name__: f for f in TOOL_FUNCTIONS}


def run_tool(name: str, arguments: dict | None) -> str:
    """Run a tool the model asked for. Errors become text, so the model can see them and recover.

    Small models sometimes invent extra arguments (e.g. get_current_datetime(date="today")),
    so arguments the function doesn't take are ignored instead of failing the call.
    """
    func = TOOLS_BY_NAME.get(name)
    if func is None:
        return f"Error: unknown tool '{name}'"
    accepted = inspect.signature(func).parameters
    kwargs = {k: v for k, v in (arguments or {}).items() if k in accepted}
    try:
        return func(**kwargs)
    except Exception as e:  # missing arguments, division by zero, etc.
        return f"Error: {e}"
