"""Unit tests for built-in framework tools."""

from litellm_adk.tools.builtin.web_search import perform_web_search, create_web_search_tool
from litellm_adk.tools.builtin.calculator import calculate, create_calculator_tool


def test_builtin_web_search_tool():
    tool = create_web_search_tool(max_results=3)
    assert tool.name == "web_search"
    assert "query" in tool.definition["function"]["parameters"]["properties"]

    res = perform_web_search("Python FastAPI", max_results=2)
    assert "Web Search Results" in res
    assert "FastAPI" in res or "Python" in res


def test_builtin_calculator_tool():
    tool = create_calculator_tool()
    assert tool.name == "calculator"
    assert calculate("10 + 5 * 2") == "20"
    assert calculate("sqrt(144) + 8") == "20"
    assert calculate("2 ** 3") == "8"
    assert "Calculation Error" in calculate("invalid syntax !!")
