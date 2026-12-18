"""Test package.

Imported before conftest.py, so a run with the wrong Python (a global `pytest`, or an IDE
interpreter without the project installed) fails once with a clear message instead of a
confusing import error.
"""

try:
    import atlas.service  # noqa: F401  (pulls in langgraph, langchain, ... too)
except ModuleNotFoundError as exc:  # pragma: no cover - depends on how pytest was started
    raise ImportError(
        f"Can't import {exc.name!r}: this Python doesn't have the project installed. Run the "
        "tests with `uv run pytest` from the enterprise-knowledge-assistant folder, or select "
        "enterprise-knowledge-assistant/.venv as the Python interpreter in your editor."
    ) from exc
