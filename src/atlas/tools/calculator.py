"""Calculator tool backed by a *safe* expression evaluator.

LLMs are unreliable at arithmetic, so the agent delegates math here. Using Python's `eval`
would let a prompt-injected expression run arbitrary code, so instead we parse the
expression into an AST and evaluate only a whitelist of node types, operators and functions,
with limits that stop resource-exhaustion inputs such as `9**9**9` or `factorial(10**6)`.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

MAX_EXPRESSION_CHARS = 500
MAX_EXPONENT = 10_000
MAX_FACTORIAL = 500
MAX_RESULT_MAGNITUDE = 1e300
# A comma between digits followed by exactly three digits is a thousands separator;
# "max(1, 250)" keeps its comma because of the space.
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


class CalculatorError(ValueError):
    """Raised for invalid or disallowed expressions."""


_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _factorial(n: float) -> int:
    if n != int(n) or n < 0:
        raise CalculatorError("factorial() is only defined for non-negative integers")
    if n > MAX_FACTORIAL:
        raise CalculatorError(f"factorial() argument must be <= {MAX_FACTORIAL}")
    return math.factorial(int(n))


def _percent(part: float, whole: float) -> float:
    """percent(part, whole) -> what percentage `part` is of `whole`."""
    return part / whole * 100


def _pct_change(old: float, new: float) -> float:
    """pct_change(old, new) -> percentage change from old to new."""
    return (new - old) / old * 100


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "cbrt": math.cbrt,
    "exp": math.exp,
    "log": math.log,  # log(x) natural, log(x, base)
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": _factorial,
    "percent": _percent,
    "pct_change": _pct_change,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise CalculatorError(f"unsupported literal: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"unknown name: {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"exponent too large (max {MAX_EXPONENT})")
        if (
            isinstance(node.op, ast.Pow)
            and abs(left) > 1
            and abs(right) * math.log10(abs(left)) > math.log10(MAX_RESULT_MAGNITUDE)
        ):
            raise CalculatorError("result too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculatorError("only whitelisted math functions may be called")
        if node.keywords:
            raise CalculatorError("keyword arguments are not supported")
        return _FUNCTIONS[node.func.id](*[_eval(arg) for arg in node.args])
    raise CalculatorError(f"unsupported syntax: {type(node).__name__}")


def safe_eval(expression: str) -> int | float:
    """Evaluate a math expression safely. Raises CalculatorError on anything disallowed."""
    expression = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    expression = _THOUSANDS_SEPARATOR.sub("", expression)  # "1,250,000" -> "1250000"
    if not expression:
        raise CalculatorError("empty expression")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"invalid expression: {exc.msg}") from exc
    try:
        result = _eval(tree)
    except ZeroDivisionError as exc:
        raise CalculatorError("division by zero") from exc
    except (OverflowError, ValueError, TypeError) as exc:
        if isinstance(exc, CalculatorError):
            raise
        raise CalculatorError(str(exc)) from exc
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise CalculatorError("result is not a finite number")
    return result


def format_number(value: int | float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


class CalculatorInput(BaseModel):
    expression: str = Field(
        description=(
            "A math expression, e.g. '(1250 - 980) / 980 * 100', 'sqrt(2) * pi', "
            "'pct_change(980, 1250)'. Supports + - * / // % ** and functions: "
            + ", ".join(sorted(_FUNCTIONS))
        )
    )


@tool("calculator", args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """Evaluate a math expression exactly. Use this for ANY arithmetic, percentages, growth
    rates or unit conversions instead of computing in your head."""
    try:
        return f"{expression} = {format_number(safe_eval(expression))}"
    except CalculatorError as exc:
        return f"Error: {exc}"
