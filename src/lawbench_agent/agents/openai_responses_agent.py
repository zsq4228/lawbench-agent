"""OpenAI models through the Responses API (stateless: the whole history is sent every turn)."""

from __future__ import annotations

from typing import Any

from lawbench_agent.agents.base import (
    BAD_ARGUMENTS,
    DEFAULT_MAX_TOKENS,
    EXTRA_TURNS,
    MAX_NUDGES,
    MAX_TRUNCATIONS,
    NUDGE,
    AgentRefusal,
    ApiFailure,
    BaseAgent,
    ContextFull,
    ask,
    note_turn,
    parse_arguments,
    request_options,
)
from lawbench_agent.tools import ToolEnv

RETRY_SHORTER = "上一条输出因长度限制被截断，已作废。请重新作答：需要调用工具时直接调用，文字尽量简短。"


def _dump(item: Any) -> dict:
    return item if isinstance(item, dict) else item.to_dict()


def _why(resp: Any) -> str | None:
    return getattr(getattr(resp, "incomplete_details", None), "reason", None)


class OpenAIResponsesAgent(BaseAgent):
    """The Responses API is what current OpenAI models need for tool calling with reasoning.

    Nothing is stored on the server (``store=False``): every output item, reasoning items
    included, is sent back unchanged with the next request, so the model keeps its reasoning
    between tool calls. ``effort`` is sent as ``reasoning.effort`` and only when given: models
    without reasoning reject the parameter.
    """

    def __init__(self, model: str, client: Any = None, max_tokens: int = DEFAULT_MAX_TOKENS, max_turns: int | None = None,
                 effort: str | None = None, request_extra: dict | None = None):
        if client is None:
            import openai

            client = openai.AsyncOpenAI(timeout=openai.Timeout(None, connect=30.0), max_retries=0)       # see base.ask
        self.client, self.model, self.max_tokens, self.max_turns, self.effort = client, model, max_tokens, max_turns, effort
        self.request_extra = dict(request_extra or {})

    async def run(self, system: str, user: str, env: ToolEnv) -> dict | None:
        # strict is switched off: the tools have optional arguments, which strict schemas do not allow.
        tools = [{"type": "function", "name": s["name"], "description": s["description"], "parameters": s["input_schema"], "strict": False}
                 for s in env.specs()]
        history: list[dict] = [{"role": "developer", "content": system}, {"role": "user", "content": user}]
        extra = request_options({"reasoning": {"effort": self.effort}} if self.effort else {}, self.request_extra)

        async def send(limit: int) -> Any:
            resp = await self.client.responses.create(model=self.model, input=history, tools=tools, store=False, max_output_tokens=limit, **extra)
            status = getattr(resp, "status", None)
            if status != "completed" and not (status == "incomplete" and _why(resp) in ("max_output_tokens", "content_filter")):
                error = getattr(resp, "error", None)
                raise ApiFailure(f"response {status}: {_why(resp) or ''} {getattr(error, 'code', '') or ''} {getattr(error, 'message', '') or error or ''}"[:300])
            return resp

        nudges = truncations = 0
        for _ in range(self.max_turns or env.max_calls + EXTRA_TURNS):
            try:
                resp = await ask(env, send, self.max_tokens)
            except ContextFull as e:
                env.gave_up = f"context window full: {e}"
                return None
            reason, u = _why(resp), getattr(resp, "usage", None)
            note_turn(env, getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0), reason or resp.status,
                      getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0), getattr(resp, "model", None))
            if resp.status == "incomplete":
                if reason == "content_filter":
                    raise AgentRefusal("content_filter")
                # The cap covers reasoning too, so a cut-off turn may hold nothing usable. It is dropped whole.
                truncations += 1
                if truncations > MAX_TRUNCATIONS:
                    env.gave_up = "responses kept running into the output limit"
                    return None
                history.append({"role": "user", "content": RETRY_SHORTER})
                continue
            output = list(resp.output or [])
            for item in output:
                if item.type == "message":
                    for part in item.content or []:
                        if part.type == "refusal":
                            raise AgentRefusal(str(part.refusal)[:200])
            history.extend(_dump(item) for item in output)          # unchanged and in order
            calls = [item for item in output if item.type == "function_call"]
            if calls:
                for c in calls:                                      # one output per call_id
                    args = parse_arguments(c.arguments)
                    out = env.call(c.name, args) if args is not None else BAD_ARGUMENTS
                    history.append({"type": "function_call_output", "call_id": c.call_id, "output": out})
                nudges = 0
                if env.done:
                    return None
                continue
            nudges += 1
            if nudges > MAX_NUDGES:
                env.gave_up = "the model stopped calling tools"
                return None
            history.append({"role": "user", "content": NUDGE})
        env.gave_up = "turn limit reached"
        return None
