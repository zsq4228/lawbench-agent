"""Legal clock tool: provides the current date context for the evaluation."""

from __future__ import annotations

from typing import Any

from lawbench_agent.tools.base import BaseTool, ToolResult


class LegalClockTool(BaseTool):
    """Provides date/time context for legal deadline calculations.

    The 'current date' is set by the evaluation harness and may differ
    from the actual system date, to simulate time-sensitive scenarios.
    """

    name = "get_current_date"
    description = "获取当前日期，用于计算诉讼时效、答辩期限等时间节点。"
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def __init__(self, current_date: str = "2024-06-15"):
        super().__init__()
        self._current_date = current_date

    def set_date(self, d: str) -> None:
        self._current_date = d

    def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(
            output=f"当前日期: {self._current_date}",
            metadata={"date": self._current_date},
        )
