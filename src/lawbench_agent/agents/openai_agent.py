"""Models behind an OpenAI-style Chat Completions endpoint."""

from __future__ import annotations

from typing import Any

from lawbench_agent.agents.base import (
    BAD_ARGUMENTS,
    CONTINUE,
    CUT_OFF,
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

_CUT = ("length", "max_tokens", "model_length")
_DECLINED = ("content_filter", "sensitive")
# What servers that speak this protocol report for a turn that ended normally. Anything else is a failed generation.
_ENDED = ("stop", "tool_calls", "function_call", "tool_use", "stop_sequence", "end_turn", "eos", "", None)
_REASONING = ("reasoning_content", "reasoning", "reasoning_details")


def _more(obj: Any) -> dict:
    """The fields of a response object that the SDK does not know, e.g. the signature some vendors attach to a tool call."""
    extra = getattr(obj, "model_extra", None)
    return dict(extra) if isinstance(extra, dict) else {}


class OpenAIChatAgent(BaseAgent):
    """Chat Completions with function tools: the protocol most vendors' compatible endpoints speak.

    ``compat=True`` sends ``max_tokens`` for servers that do not know ``max_completion_tokens``.
    The endpoint and key come from the client: by default the OPENAI_API_KEY and OPENAI_BASE_URL
    environment variables, which is also how to point this at another vendor's compatible API.
    Reasoning a server returns (``reasoning_content``, ``reasoning``, ``reasoning_details``) and fields it
    adds to a tool call go back with the message they came on, as servers that send them require.
    """

    def __init__(self, model: str, client: Any = None, max_tokens: int = DEFAULT_MAX_TOKENS, max_turns: int | None = None,
                 effort: str | None = None, compat: bool = False, request_extra: dict | None = None):
        if client is None:
            import openai

            client = openai.AsyncOpenAI(timeout=openai.Timeout(None, connect=30.0), max_retries=0)       # see base.ask
        self.client, self.model, self.max_tokens, self.max_turns, self.effort, self.compat = client, model, max_tokens, max_turns, effort, compat
        self.request_extra = dict(request_extra or {})

    async def run(self, system: str, user: str, env: ToolEnv) -> dict | None:
        tools = [{"type": "function", "function": {"name": s["name"], "description": s["description"], "parameters": s["input_schema"]}}
                 for s in env.specs()]
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        async def send(limit: int) -> Any:
            defaults: dict = {"max_tokens" if self.compat else "max_completion_tokens": limit}
            if self.effort:
                defaults["reasoning_effort"] = self.effort
            resp = await self.client.chat.completions.create(model=self.model, messages=messages, tools=tools, **request_options(defaults, self.request_extra))
            choices = getattr(resp, "choices", None)
            if not choices or getattr(choices[0], "message", None) is None:              # e.g. an error object sent with HTTP 200
                raise ApiFailure(f"the API did not return a completion: {str(resp)[:300]}")
            reason, error = choices[0].finish_reason, getattr(choices[0], "error", None)
            if error or reason not in (*_ENDED, *_CUT, *_DECLINED):
                raise ApiFailure(f"the API aborted the response: {reason}{f' {error}' if error else ''}"[:300])
            return resp

        nudges = truncations = 0
        for _ in range(self.max_turns or env.max_calls + EXTRA_TURNS):
            try:
                resp = await ask(env, send, self.max_tokens)
            except ContextFull as e:
                env.gave_up = f"context window full: {e}"
                return None
            choice, u = resp.choices[0], getattr(resp, "usage", None)
            msg = choice.message
            note_turn(env, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0), choice.finish_reason,
                      getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0), getattr(resp, "model", None))
            if getattr(msg, "refusal", None):
                raise AgentRefusal(str(msg.refusal)[:200])
            if choice.finish_reason in _DECLINED:
                raise AgentRefusal(choice.finish_reason)
            truncated = choice.finish_reason in _CUT
            if truncated:
                truncations += 1
                if truncations > MAX_TRUNCATIONS:
                    env.gave_up = "responses kept running into the output limit"
                    return None
            calls = list(msg.tool_calls or [])
            reasoning = {k: v for k in _REASONING if (v := getattr(msg, k, None)) is not None}
            assistant: dict = {"role": "assistant", "content": msg.content or "", **reasoning}
            if calls:
                echoed, answers = [], []
                for i, c in enumerate(calls):          # every tool_call_id gets an answer, whatever happened
                    text = c.function.arguments or "{}"
                    args = parse_arguments(text)
                    if truncated and i == len(calls) - 1:
                        out = CUT_OFF
                    elif args is None:
                        out = f"{BAD_ARGUMENTS}\n收到的参数（开头）：{text[:200]}"
                    else:
                        out = env.call(c.function.name, args)
                    # arguments that are not a JSON object go back as {}: some servers parse the history and reject the whole request
                    echoed.append({**_more(c), "id": c.id, "type": "function",
                                   "function": {**_more(c.function), "name": c.function.name, "arguments": "{}" if args is None else text}})
                    answers.append({"role": "tool", "tool_call_id": c.id, "content": out})
                messages += [{**assistant, "tool_calls": echoed}, *answers]
                nudges = 0
                if env.done:
                    return None
                continue
            if assistant["content"] or reasoning:
                messages.append(assistant)
            if truncated:
                messages.append({"role": "user", "content": CONTINUE})
                continue
            nudges += 1
            if nudges > MAX_NUDGES:
                env.gave_up = "the model stopped calling tools"
                return None
            messages.append({"role": "user", "content": NUDGE})
        env.gave_up = "turn limit reached"
        return None


OpenAIAgent = OpenAIChatAgent
