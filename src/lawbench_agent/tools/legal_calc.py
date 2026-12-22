"""Legal calculator: deadlines, interest, damages, statute of limitations."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

from lawbench_agent.tools.base import BaseTool, ToolResult


class LegalCalculatorTool(BaseTool):
    """Legal calculation tool for common legal computations.

    Supports:
    - Deadline calculation (诉讼时效, 答辩期, 上诉期)
    - Interest calculation (逾期利息, LPR利率)
    - Damages calculation (经济补偿金, 赔偿金)
    - Statute of limitations check
    """

    name = "legal_calculator"
    description = (
        "法律计算工具。支持期限计算（诉讼时效、答辩期、上诉期等）、"
        "利息计算（逾期利息、LPR利率）、经济补偿和赔偿金计算、"
        "诉讼时效判断等。"
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "calc_type": {
                "type": "string",
                "enum": [
                    "deadline",
                    "interest",
                    "severance_pay",
                    "damages_2x",
                    "statute_of_limitations",
                    "working_days",
                ],
                "description": "计算类型",
            },
            "params": {
                "type": "object",
                "description": "计算参数（根据calc_type不同而不同）",
                "properties": {
                    "start_date": {"type": "string", "description": "起始日期 YYYY-MM-DD"},
                    "period_type": {
                        "type": "string",
                        "description": "期限类型: '诉讼时效3年', '答辩期15天', '上诉期15天', '上诉期10天(裁定)', 或自定义天数",
                    },
                    "principal": {"type": "number", "description": "本金（元）"},
                    "annual_rate": {
                        "type": "number",
                        "description": "年利率（如 0.0385 表示 3.85%）",
                    },
                    "end_date": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
                    "monthly_salary": {"type": "number", "description": "月工资（元）"},
                    "years_of_service": {"type": "number", "description": "工作年限"},
                    "event_date": {
                        "type": "string",
                        "description": "权利受侵害日期 YYYY-MM-DD",
                    },
                    "check_date": {
                        "type": "string",
                        "description": "检查时效的日期 YYYY-MM-DD",
                    },
                    "limitation_years": {
                        "type": "integer",
                        "description": "时效年限（默认3年）",
                    },
                },
            },
        },
        "required": ["calc_type", "params"],
    }

    def __init__(self):
        super().__init__()

    def execute(self, **kwargs: Any) -> ToolResult:
        calc_type = kwargs.get("calc_type", "")
        params = kwargs.get("params", {})

        try:
            if calc_type == "deadline":
                return self._calc_deadline(params)
            elif calc_type == "interest":
                return self._calc_interest(params)
            elif calc_type == "severance_pay":
                return self._calc_severance(params)
            elif calc_type == "damages_2x":
                return self._calc_double_damages(params)
            elif calc_type == "statute_of_limitations":
                return self._check_limitations(params)
            elif calc_type == "working_days":
                return self._calc_working_days(params)
            else:
                return ToolResult(
                    output="",
                    success=False,
                    error=f"Unknown calc_type: {calc_type}",
                )
        except Exception as e:
            return ToolResult(output="", success=False, error=f"计算错误: {e}")

    def _calc_deadline(self, params: dict) -> ToolResult:
        start = date.fromisoformat(params["start_date"])
        period = params.get("period_type", "")

        period_map = {
            "诉讼时效3年": 365 * 3,
            "答辩期15天": 15,
            "上诉期15天": 15,
            "上诉期10天": 10,
            "上诉期10天(裁定)": 10,
            "举证期限30天": 30,
            "管辖异议期15天": 15,
        }

        days = period_map.get(period)
        if days is None:
            try:
                days = int(period.rstrip("天日"))
            except ValueError:
                return ToolResult(
                    output="", success=False, error=f"无法解析期限类型: {period}"
                )

        end = start + timedelta(days=days)
        # If falls on weekend, move to next Monday
        while end.weekday() >= 5:
            end += timedelta(days=1)

        output = (
            f"期限计算结果:\n"
            f"  起算日: {start.isoformat()}\n"
            f"  期限: {period} ({days}天)\n"
            f"  届满日: {end.isoformat()} (星期{'一二三四五六日'[end.weekday()]})\n"
            f"  备注: 若届满日为法定节假日，顺延至节假日后第一个工作日"
        )
        return ToolResult(
            output=output,
            metadata={"deadline": end.isoformat(), "days": days},
        )

    def _calc_interest(self, params: dict) -> ToolResult:
        principal = params["principal"]
        rate = params.get("annual_rate", 0.0345)  # Default: 2024 1-year LPR reference
        start = date.fromisoformat(params["start_date"])
        end = date.fromisoformat(params["end_date"])
        days = (end - start).days

        interest = principal * rate * days / 365
        total = principal + interest

        output = (
            f"利息计算结果:\n"
            f"  本金: ¥{principal:,.2f}\n"
            f"  年利率: {rate*100:.2f}%\n"
            f"  计算期间: {start.isoformat()} 至 {end.isoformat()} ({days}天)\n"
            f"  利息: ¥{interest:,.2f}\n"
            f"  本息合计: ¥{total:,.2f}\n"
            f"  备注: 按全国银行间同业拆借中心公布的贷款市场报价利率(LPR)计算"
        )
        return ToolResult(
            output=output,
            metadata={"interest": round(interest, 2), "total": round(total, 2), "days": days},
        )

    def _calc_severance(self, params: dict) -> ToolResult:
        salary = params["monthly_salary"]
        years = params["years_of_service"]

        # 经济补偿金 = N × 月工资 (N = 工作年限, 不满半年算0.5, 满半年不满1年算1)
        n = math.ceil(years) if years % 1 >= 0.5 else math.floor(years) + 0.5
        if years == int(years):
            n = int(years)

        # Cap at 12 years if salary > 3x local average (simplified)
        compensation = n * salary

        output = (
            f"经济补偿金计算结果:\n"
            f"  月工资: ¥{salary:,.2f}\n"
            f"  工作年限: {years}年\n"
            f"  补偿月数(N): {n}\n"
            f"  经济补偿金: ¥{compensation:,.2f}\n"
            f"  法律依据: 《劳动合同法》第四十七条\n"
            f"  备注: 月工资超过当地上年度职工月平均工资三倍的，"
            f"补偿标准按三倍计算，年限最高不超过十二年"
        )
        return ToolResult(
            output=output,
            metadata={"months": n, "compensation": round(compensation, 2)},
        )

    def _calc_double_damages(self, params: dict) -> ToolResult:
        salary = params["monthly_salary"]
        years = params["years_of_service"]
        n = math.ceil(years) if years % 1 >= 0.5 else math.floor(years) + 0.5
        if years == int(years):
            n = int(years)

        compensation = n * salary
        damages = compensation * 2

        output = (
            f"违法解除赔偿金计算结果:\n"
            f"  月工资: ¥{salary:,.2f}\n"
            f"  工作年限: {years}年\n"
            f"  经济补偿金(N): ¥{compensation:,.2f}\n"
            f"  赔偿金(2N): ¥{damages:,.2f}\n"
            f"  法律依据: 《劳动合同法》第八十七条"
        )
        return ToolResult(
            output=output,
            metadata={"compensation": round(compensation, 2), "damages": round(damages, 2)},
        )

    def _check_limitations(self, params: dict) -> ToolResult:
        event = date.fromisoformat(params["event_date"])
        check = date.fromisoformat(params["check_date"])
        years = params.get("limitation_years", 3)
        deadline = event.replace(year=event.year + years)
        expired = check > deadline
        remaining = (deadline - check).days

        status = "已过诉讼时效" if expired else f"未过诉讼时效（剩余{remaining}天）"

        output = (
            f"诉讼时效判断:\n"
            f"  权利受侵害日: {event.isoformat()}\n"
            f"  时效期限: {years}年\n"
            f"  时效届满日: {deadline.isoformat()}\n"
            f"  检查日期: {check.isoformat()}\n"
            f"  结论: {status}\n"
            f"  法律依据: 《民法典》第一百八十八条\n"
            f"  备注: 存在中止、中断、延长情形的除外"
        )
        return ToolResult(
            output=output,
            metadata={"expired": expired, "remaining_days": remaining},
        )

    def _calc_working_days(self, params: dict) -> ToolResult:
        start = date.fromisoformat(params["start_date"])
        end = date.fromisoformat(params["end_date"])
        total = 0
        current = start
        while current <= end:
            if current.weekday() < 5:
                total += 1
            current += timedelta(days=1)

        output = (
            f"工作日计算:\n"
            f"  起始日: {start.isoformat()}\n"
            f"  结束日: {end.isoformat()}\n"
            f"  工作日数: {total}天\n"
            f"  备注: 未扣除法定节假日"
        )
        return ToolResult(output=output, metadata={"working_days": total})
