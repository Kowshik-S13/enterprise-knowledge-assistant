import math

import pytest

from atlas.tools.calculator import CalculatorError, calculator, safe_eval


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(53.1 - 46.8) / 46.8 * 100", (53.1 - 46.8) / 46.8 * 100),
        ("2 ^ 10", 1024),
        ("-5 + +3", -2),
        ("17 // 5 + 17 % 5", 5),
        ("sqrt(16) + log10(1000)", 7),
        ("round(pi, 3)", 3.142),
        ("max(1, 250) - min(3, 4)", 247),
        ("1,250,000 * 2", 2_500_000),
        ("pct_change(46.8, 53.1)", (53.1 - 46.8) / 46.8 * 100),
        ("percent(9, 214)", 9 / 214 * 100),
        ("factorial(5)", 120),
        ("38500 × 12", 462_000),
    ],
)
def test_valid_expressions(expression: str, expected: float) -> None:
    assert math.isclose(safe_eval(expression), expected, rel_tol=1e-12)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo pwned')",  # code execution
        "().__class__.__bases__[0].__subclasses__()",  # sandbox escape via dunder walk
        "open('/etc/passwd').read()",
        "x + 1",  # unknown names
        "lambda: 1",
        "[1, 2, 3]",
        "'a' * 10",  # strings are not numbers
        "9 ** 9 ** 9",  # resource exhaustion
        "10 ** 400",  # overflow beyond float range
        "factorial(100000)",
        "1 / 0",
        "sqrt(-1)",
        "round(1.5, ndigits=0)",  # keyword args
        "True + 1",
        "",
        "1" * 600,  # too long
    ],
)
def test_rejected_expressions(expression: str) -> None:
    with pytest.raises(CalculatorError):
        safe_eval(expression)


def test_tool_returns_errors_as_text_instead_of_raising() -> None:
    assert calculator.invoke({"expression": "2 * 21"}) == "2 * 21 = 42"
    assert calculator.invoke({"expression": "import os"}).startswith("Error:")
