"""Case law search tool: search Chinese court decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lawbench_agent.tools.base import BaseTool, ToolResult


class CaseSearchTool(BaseTool):
    """Search Chinese court case database.

    Returns anonymized case summaries including facts, holdings,
    cited statutes, court level, and case type.
    """

    name = "case_search"
    description = (
        "搜索中国裁判文书数据库。可以按关键词、案由、法院级别搜索。"
        "返回案件摘要，包括案件事实、裁判结果、引用法条、法院和案件类型。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，如 '劳动合同解除 经济补偿'",
            },
            "case_type": {
                "type": "string",
                "enum": ["民事", "刑事", "行政", "知识产权", ""],
                "description": "案件类型（可选）",
            },
            "court_level": {
                "type": "string",
                "enum": ["最高人民法院", "高级人民法院", "中级人民法院", "基层人民法院", ""],
                "description": "法院级别（可选）",
            },
            "cause_of_action": {
                "type": "string",
                "description": "案由，如 '劳动争议' '买卖合同纠纷'（可选）",
            },
            "date_range": {
                "type": "string",
                "description": "判决日期范围，如 '2023-01-01~2024-12-31'（可选）",
            },
            "max_results": {
                "type": "integer",
                "description": "最多返回条数（默认5）",
                "default": 5,
            },
        },
        "required": ["query"],
    }

    def __init__(self, data_dir: str | None = None):
        super().__init__()
        self._data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data" / "cases"
        self._cases: list[dict] = []
        self._load_data()

    def _load_data(self) -> None:
        if not self._data_dir.exists():
            return
        for f in sorted(self._data_dir.glob("*.json")):
            try:
                with open(f, encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, list):
                        self._cases.extend(data)
                    elif isinstance(data, dict) and "cases" in data:
                        self._cases.extend(data["cases"])
            except (json.JSONDecodeError, KeyError):
                continue

    def execute(self, **kwargs: Any) -> ToolResult:
        query = kwargs.get("query", "")
        case_type = kwargs.get("case_type", "")
        court_level = kwargs.get("court_level", "")
        cause_of_action = kwargs.get("cause_of_action", "")
        max_results = kwargs.get("max_results", 5)

        if not self._cases:
            return ToolResult(
                output="裁判文书数据库为空。请确认数据文件已正确加载。",
                success=False,
                error="No case data loaded",
            )

        results = []
        for case in self._cases:
            if case_type and case.get("case_type", "") != case_type:
                continue
            if court_level and case.get("court_level", "") != court_level:
                continue
            if cause_of_action and cause_of_action not in case.get("cause_of_action", ""):
                continue

            score = self._relevance_score(query, case)
            if score > 0:
                results.append((score, case))

        results.sort(key=lambda x: x[0], reverse=True)
        results = results[:max_results]

        if not results:
            return ToolResult(
                output=f"未找到与 '{query}' 相关的案例。请尝试调整搜索条件。",
                metadata={"result_count": 0},
            )

        output_parts = []
        for _score, case in results:
            parts = [
                f"案号: {case.get('case_number', 'N/A')}",
                f"案由: {case.get('cause_of_action', 'N/A')}",
                f"法院: {case.get('court', 'N/A')} ({case.get('court_level', '')})",
                f"判决日期: {case.get('judgment_date', 'N/A')}",
                f"\n案件事实:\n{case.get('facts', 'N/A')}",
                f"\n裁判结果:\n{case.get('holding', 'N/A')}",
            ]
            if case.get("cited_statutes"):
                parts.append(f"\n引用法条: {', '.join(case['cited_statutes'])}")
            if case.get("key_reasoning"):
                parts.append(f"\n裁判要旨:\n{case['key_reasoning']}")
            output_parts.append("\n".join(parts))

        output = f"找到 {len(results)} 个相关案例:\n\n" + "\n\n{'='*60}\n\n".join(output_parts)
        return ToolResult(output=output, metadata={"result_count": len(results)})

    def _relevance_score(self, query: str, case: dict) -> float:
        searchable = " ".join(
            str(v)
            for v in [
                case.get("facts", ""),
                case.get("holding", ""),
                case.get("key_reasoning", ""),
                case.get("cause_of_action", ""),
                " ".join(case.get("cited_statutes", [])),
                " ".join(case.get("tags", [])),
            ]
        ).lower()

        terms = query.lower().split()
        if not terms:
            return 1.0
        return sum(1.0 for t in terms if t in searchable) / len(terms)
