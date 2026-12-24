import pytest

from app.tools import (
    TOOL_DEFINITIONS,
    analyze_text,
    execute_tool,
    safe_calculate,
)


def test_calculate():
    assert safe_calculate("125 * 8") == 1000.0
    assert safe_calculate("10 / 2") == 5.0


def test_calculate_rejects_python_code():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('whoami')")


def test_calculate_rejects_large_power():
    with pytest.raises(ValueError):
        safe_calculate("2 ** 100")


def test_calculate_rejects_division_by_zero():
    with pytest.raises(ZeroDivisionError):
        safe_calculate("10 / 0")


def test_analyze_text():
    result = analyze_text("Привет! Как дела?")

    assert result.char_count == 17
    assert result.word_count == 3
    assert result.sentence_count == 2
    assert result.line_count == 1


def test_execute_calculate():
    result = execute_tool("calculate", '{"expression": "125 * 8"}')

    assert result["result"] == 1000.0


def test_execute_analyze_text():
    result = execute_tool("analyze_text", '{"text": "Привет мир!"}')

    assert result["word_count"] == 2
    assert result["sentence_count"] == 1


def test_execute_rejects_unknown_tool():
    result = execute_tool("unknown", "{}")

    assert "error" in result


def test_tool_definitions():
    names = [tool["function"]["name"] for tool in TOOL_DEFINITIONS]

    assert names == [
        "search_knowledge",
        "calculate",
        "analyze_text",
    ]
