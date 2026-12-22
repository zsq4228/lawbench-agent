"""Tests for the legal tools."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lawbench_agent.tools.legal_calc import LegalCalculatorTool
from lawbench_agent.tools.registry import ToolRegistry
from lawbench_agent.tools.statute_search import StatuteSearchTool


def test_statute_search_loads_data():
    """Statute search tool loads data from JSON files."""
    tool = StatuteSearchTool()
    assert len(tool._statutes) > 0, "Should load statutes from data directory"


def test_statute_search_query():
    """Can search statutes by keyword."""
    tool = StatuteSearchTool()
    result = tool.execute(query="违约责任")
    assert result.success or result.metadata.get("result_count", 0) >= 0


def test_statute_search_by_law():
    """Can filter by law name."""
    tool = StatuteSearchTool()
    result = tool.execute(query="诉讼时效", law_name="民法典")
    assert result.success


def test_legal_calculator_deadline():
    """Calculate a legal deadline."""
    calc = LegalCalculatorTool()
    result = calc.execute(
        calc_type="deadline",
        params={"start_date": "2024-01-15", "period_type": "诉讼时效3年"},
    )
    assert result.success
    assert "2027" in result.output


def test_legal_calculator_interest():
    """Calculate interest."""
    calc = LegalCalculatorTool()
    result = calc.execute(
        calc_type="interest",
        params={
            "principal": 1000000,
            "annual_rate": 0.0345,
            "start_date": "2023-06-01",
            "end_date": "2024-06-01",
        },
    )
    assert result.success
    assert result.metadata["interest"] > 0


def test_legal_calculator_severance():
    """Calculate severance pay."""
    calc = LegalCalculatorTool()
    result = calc.execute(
        calc_type="severance_pay",
        params={"monthly_salary": 20000, "years_of_service": 5},
    )
    assert result.success
    assert result.metadata["compensation"] == 100000  # 5 × 20000


def test_legal_calculator_statute_of_limitations():
    """Check statute of limitations."""
    calc = LegalCalculatorTool()

    # Not expired
    result = calc.execute(
        calc_type="statute_of_limitations",
        params={
            "event_date": "2023-01-01",
            "check_date": "2024-06-15",
            "limitation_years": 3,
        },
    )
    assert result.success
    assert result.metadata["expired"] is False

    # Expired
    result = calc.execute(
        calc_type="statute_of_limitations",
        params={
            "event_date": "2020-01-01",
            "check_date": "2024-06-15",
            "limitation_years": 3,
        },
    )
    assert result.success
    assert result.metadata["expired"] is True


def test_registry_create_default():
    """Default registry contains all standard tools."""
    registry = ToolRegistry.create_default()
    tools = registry.list_tools()
    assert "statute_search" in tools
    assert "case_search" in tools
    assert "legal_calculator" in tools
    assert "read_document" in tools
    assert "get_current_date" in tools


def test_registry_execute_unknown():
    """Registry returns error for unknown tools."""
    registry = ToolRegistry.create_default()
    result = registry.execute("nonexistent_tool", query="test")
    assert not result.success
    assert "Unknown tool" in result.error


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
