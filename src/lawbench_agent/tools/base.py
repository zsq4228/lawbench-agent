"""Base class for all legal tools."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Result of a tool execution."""

    output: str
    success: bool = True
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTool(abc.ABC):
    """Abstract base class for tools available to agents.

    Each tool provides:
    - A name and description (shown to the agent)
    - A JSON Schema for parameters
    - An execute method that returns a ToolResult
    - Logging of calls for trajectory scoring
    """

    name: str
    description: str
    parameters_schema: dict[str, Any]

    def __init__(self):
        self._call_log: list[dict[str, Any]] = []

    @abc.abstractmethod
    def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given arguments."""
        ...

    def __call__(self, **kwargs: Any) -> ToolResult:
        """Execute and log the call."""
        result = self.execute(**kwargs)
        self._call_log.append(
            {
                "tool": self.name,
                "arguments": kwargs,
                "success": result.success,
                "output_length": len(result.output),
            }
        )
        return result

    def get_call_log(self) -> list[dict[str, Any]]:
        return list(self._call_log)

    def reset_log(self) -> None:
        self._call_log.clear()

    def to_schema(self) -> dict[str, Any]:
        """Return the tool definition in the standard format."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema,
        }
