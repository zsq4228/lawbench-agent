"""Statute search tool: search Chinese legal statutes by keyword or article number."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lawbench_agent.tools.base import BaseTool, ToolResult


class StatuteSearchTool(BaseTool):
    """Search Chinese legal statutes.

    Supports keyword search and direct article lookup. Returns matching
    articles with their full text, source law, effective date, and
    chapter/section context.
    """

    name = "statute_search"
    description = (
        "搜索中国法律法规条文。可以通过关键词搜索相关条文，"
        "也可以通过法律名称和条文号直接查找。返回条文全文、"
        "所属法律、生效日期和章节信息。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，如 '劳动合同解除' 或 '违约责任'",
            },
            "law_name": {
                "type": "string",
                "description": "法律名称，如 '民法典' '刑法' '劳动合同法'（可选，用于缩小范围）",
            },
            "article_number": {
                "type": "string",
                "description": "条文编号，如 '第五百七十七条'（可选，直接定位）",
            },
            "version_date": {
                "type": "string",
                "description": "法律版本日期 (YYYY-MM-DD)，返回该日期生效的版本（可选）",
            },
            "max_results": {
                "type": "integer",
                "description": "最多返回条数（默认10）",
                "default": 10,
            },
        },
        "required": ["query"],
    }

    def __init__(self, data_dir: str | None = None):
        super().__init__()
        self._data_dir = Path(data_dir) if data_dir else Path(__file__).parent.parent / "data" / "statutes"
        self._statutes: list[dict] = []
        self._load_data()

    def _load_data(self) -> None:
        """Load statute database from JSON files."""
        if not self._data_dir.exists():
            return
        for f in sorted(self._data_dir.glob("*.json")):
            try:
                with open(f, encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, list):
                        self._statutes.extend(data)
                    elif isinstance(data, dict) and "articles" in data:
                        for art in data["articles"]:
                            art.setdefault("law_name", data.get("law_name", ""))
                            art.setdefault("effective_date", data.get("effective_date", ""))
                        self._statutes.extend(data["articles"])
            except (json.JSONDecodeError, KeyError):
                continue

    def execute(self, **kwargs: Any) -> ToolResult:
        query = kwargs.get("query", "")
        law_name = kwargs.get("law_name", "")
        article_number = kwargs.get("article_number", "")
        version_date = kwargs.get("version_date", "")
        max_results = kwargs.get("max_results", 10)

        if not self._statutes:
            return ToolResult(
                output="法律法规数据库为空。请确认数据文件已正确加载。",
                success=False,
                error="No statute data loaded",
            )

        results = []
        for art in self._statutes:
            # Filter by law name
            if law_name and law_name not in art.get("law_name", ""):
                continue

            # Filter by article number
            if article_number and article_number not in art.get("article_number", ""):
                continue

            # Filter by version date
            if version_date and art.get("effective_date", ""):
                if art["effective_date"] > version_date:
                    continue

            # Keyword match (simple but effective for the benchmark)
            score = self._relevance_score(query, art)
            if score > 0:
                results.append((score, art))

        results.sort(key=lambda x: x[0], reverse=True)
        results = results[:max_results]

        if not results:
            return ToolResult(
                output=f"未找到与 '{query}' 相关的法律条文。请尝试其他关键词。",
                metadata={"result_count": 0},
            )

        output_parts = []
        for _score, art in results:
            parts = [
                f"【{art.get('law_name', '未知')}】",
                f"{art.get('article_number', '')}",
            ]
            if art.get("chapter"):
                parts.append(f"（{art['chapter']}）")
            parts.append(f"\n{art.get('content', '')}")
            if art.get("effective_date"):
                parts.append(f"\n生效日期: {art['effective_date']}")
            output_parts.append(" ".join(parts))

        output = f"找到 {len(results)} 条相关法律条文:\n\n" + "\n\n---\n\n".join(output_parts)
        return ToolResult(output=output, metadata={"result_count": len(results)})

    def _relevance_score(self, query: str, article: dict) -> float:
        """Simple keyword-based relevance scoring."""
        if not query:
            return 1.0  # Return all if no query keywords

        text = f"{article.get('content', '')} {article.get('chapter', '')} {article.get('tags', '')}"
        text_lower = text.lower()
        query_terms = query.lower().split()

        score = 0.0
        for term in query_terms:
            if term in text_lower:
                score += 1.0
                # Bonus for exact article content match
                if term in article.get("content", "").lower():
                    score += 0.5

        # Normalize by number of query terms
        return score / len(query_terms) if query_terms else 0.0
