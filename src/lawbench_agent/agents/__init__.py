"""Agents that can be evaluated: adapters for three API styles, and the interface for your own."""

from __future__ import annotations

from lawbench_agent.agents.base import AgentRefusal, BaseAgent

PROVIDERS = {
    "anthropic": "Claude through the Anthropic Messages API",
    "openai": "OpenAI models through the Responses API",
    "openai-chat": "Chat Completions (max_completion_tokens)",
    "openai-compat": "other vendors' Chat Completions-compatible endpoints (max_tokens)",
}


def make_agent(spec: str, effort: str | None = None, max_tokens: int | None = None, request_extra: dict | None = None) -> BaseAgent:
    """Build an agent from 'provider:model'. Providers: anthropic, openai, openai-chat, openai-compat."""
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"agent spec must be provider:model, got {spec!r}")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r} (use one of: {', '.join(PROVIDERS)})")
    options: dict = {"effort": effort, "request_extra": request_extra}
    if max_tokens:
        options["max_tokens"] = max_tokens
    try:
        if provider == "anthropic":
            from lawbench_agent.agents.anthropic_agent import AnthropicAgent

            return AnthropicAgent(model, **options)
        if provider == "openai":
            from lawbench_agent.agents.openai_responses_agent import OpenAIResponsesAgent

            return OpenAIResponsesAgent(model, **options)
        from lawbench_agent.agents.openai_agent import OpenAIChatAgent

        return OpenAIChatAgent(model, compat=provider == "openai-compat", **options)
    except ImportError as e:
        extra = "anthropic" if provider == "anthropic" else "openai"
        raise RuntimeError(f"the {extra} SDK is not installed: pip install 'lawbench-agent[{extra}]'") from e


__all__ = ["PROVIDERS", "AgentRefusal", "BaseAgent", "make_agent"]
