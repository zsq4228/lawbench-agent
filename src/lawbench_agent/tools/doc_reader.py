"""Document reader tool: read task-attached documents."""

from __future__ import annotations

from typing import Any

from lawbench_agent.tools.base import BaseTool, ToolResult


class DocumentReaderTool(BaseTool):
    """Read documents attached to the current task.

    Documents are loaded from the task instance and made available
    by name. This tool simulates reading files in a workspace.
    """

    name = "read_document"
    description = (
        "读取当前任务附带的文件。输入文件名称，返回文件内容。"
        "可以指定读取的起止位置（按字符偏移）。"
        "先不带参数调用可以列出所有可用文件。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "文件名称（不带参数时列出所有文件）",
            },
            "offset": {
                "type": "integer",
                "description": "起始字符位置（可选，默认0）",
                "default": 0,
            },
            "length": {
                "type": "integer",
                "description": "读取字符数（可选，默认全部）",
                "default": -1,
            },
        },
        "required": [],
    }

    def __init__(self):
        super().__init__()
        self._documents: dict[str, str] = {}

    def load_documents(self, documents: list[dict[str, str]]) -> None:
        """Load documents for the current task."""
        self._documents = {doc["name"]: doc["content"] for doc in documents}

    def clear(self) -> None:
        self._documents.clear()

    def execute(self, **kwargs: Any) -> ToolResult:
        filename = kwargs.get("filename", "")

        if not filename:
            if not self._documents:
                return ToolResult(output="当前任务没有附带文件。")
            listing = "\n".join(
                f"  - {name} ({len(content)}字符)" for name, content in self._documents.items()
            )
            return ToolResult(
                output=f"可用文件:\n{listing}",
                metadata={"file_count": len(self._documents)},
            )

        if filename not in self._documents:
            available = ", ".join(self._documents.keys()) if self._documents else "无"
            return ToolResult(
                output=f"文件 '{filename}' 不存在。可用文件: {available}",
                success=False,
                error=f"File not found: {filename}",
            )

        content = self._documents[filename]
        offset = kwargs.get("offset", 0)
        length = kwargs.get("length", -1)

        if offset > 0:
            content = content[offset:]
        if length > 0:
            content = content[:length]

        return ToolResult(
            output=f"=== {filename} ===\n{content}",
            metadata={"filename": filename, "char_count": len(content)},
        )
