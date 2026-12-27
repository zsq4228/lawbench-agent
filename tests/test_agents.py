"""The model adapters, driven through the real SDK clients against a local fake API (tests/fake_api.py).

Every scenario goes through runner.run_attempt, so the assertions are on what an attempt leaves behind
(the record) and on what the adapter really sent (the request bodies the fake API received).
The first part holds for all three API styles; the parts after it are about one wire format each.
"""

import asyncio
import copy
import itertools
import json
import socket
import sys
from types import SimpleNamespace

import pytest

from lawbench_agent.agents import PROVIDERS, BaseAgent, base, make_agent
from lawbench_agent.agents.anthropic_agent import AnthropicAgent
from lawbench_agent.agents.base import (
    CONTINUE,
    DEFAULT_MAX_TOKENS,
    MAX_NUDGES,
    MAX_TRUNCATIONS,
    MIN_OUTPUT,
    NUDGE,
    ApiFailure,
    endpoint,
    note_turn,
    request_options,
)
from lawbench_agent.agents.openai_agent import OpenAIChatAgent
from lawbench_agent.agents.openai_responses_agent import RETRY_SHORTER, OpenAIResponsesAgent
from lawbench_agent.runner import run_attempt
from lawbench_agent.tools import ToolEnv, system_prompt, tool_specs, user_prompt
from tests.fake_api import (
    PATHS,
    STYLES,
    FakeAPI,
    anthropic_message,
    function_call,
    http_error,
    model_turn,
    openai_completion,
    openai_response,
    output_message,
    reasoning_item,
    tool_use,
)
from tests.sample import BANK, DOC_NAME, GOLD, GOLD2, TASK

anthropic = pytest.importorskip("anthropic")
openai = pytest.importorskip("openai")

KINDS = STYLES                                   # "anthropic", "chat" (Chat Completions), "responses"
SAMPLING = {"temperature", "top_p", "top_k"}
SECRETS = ("SECRET-NOTE", TASK.rubric[0], "provenance", "rubric", '"key"')         # parts of a bank entry no request may contain
LOOKUP = ("get_article", {"law": "公司法", "article": "84"})
SUM = ("calculate", {"expression": "6*7"})
SUBMIT = ("submit_answer", GOLD)

# what a request holds when no option is set: anything more (a sampling setting, include, stream, ...) changes what is measured
DEFAULT_PARAMETERS = {"anthropic": {"model", "max_tokens", "system", "tools", "messages"},
                      "chat": {"model", "max_completion_tokens", "messages", "tools"},
                      "responses": {"model", "max_output_tokens", "input", "tools", "store"}}
EFFORT = {"anthropic": ("output_config", {"effort": "high"}), "chat": ("reasoning_effort", "high"), "responses": ("reasoning", {"effort": "high"})}
CUT_NOTE = {"anthropic": CONTINUE, "chat": CONTINUE, "responses": RETRY_SHORTER}


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    """The SDK clients pick up proxy settings from the environment; the fake API is on this machine."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def build(kind, api, **options):
    """The adapter for one API style on a real SDK client that talks to the fake API. No retries: a failure is seen once."""
    if kind == "anthropic":
        return AnthropicAgent("test-model", client=anthropic.AsyncAnthropic(api_key="test", base_url=api.url, max_retries=0), **options)
    client = openai.AsyncOpenAI(api_key="test", base_url=api.url + "/v1", max_retries=0)
    return (OpenAIChatAgent if kind == "chat" else OpenAIResponsesAgent)("test-model", client=client, **options)


def attempt(agent, corpus, task=TASK, bank=BANK, **settings):
    """One attempt, run to its record; the SDK client's connections are closed afterwards."""
    async def main():
        try:
            return await run_attempt(agent, task, bank, corpus, **settings)
        finally:
            await agent.client.close()
    return asyncio.run(main())


@pytest.fixture
def drive(corpus):
    """drive(kind, script, **adapter options) runs one attempt at TASK against a scripted fake API and returns (record, api).

    Each request is checked against the rules that hold whatever the model does (check_requests), and a request the
    script did not provide for (for example one made after the answer was accepted) fails the test.
    """
    def go(kind, script, closed_book=False, **options):
        with FakeAPI(script) as api:
            record = attempt(build(kind, api, **options), corpus, closed_book=closed_book)
        assert api.errors == [], "the adapter sent a request the script did not expect"
        check_requests(kind, api)
        return record, api
    return go


# ------------------------------------------------------------------ reading request bodies in any of the three formats
def history(kind, body):
    """The conversation a request carries: messages (Anthropic, Chat Completions) or input items (Responses)."""
    return body["input"] if kind == "responses" else body["messages"]


def harness_notes(kind, body):
    """The plain user messages the adapter added after the task prompt: nudges and requests to continue."""
    return [m["content"] for m in history(kind, body) if m.get("role") == "user" and isinstance(m["content"], str)][1:]


def tool_results(kind, body):
    """The tool results at the end of a request, in order, as (call id, text)."""
    turns = history(kind, body)
    if kind == "anthropic":
        blocks = turns[-1]["content"] if turns[-1]["role"] == "user" and isinstance(turns[-1]["content"], list) else []
        return [(b["tool_use_id"], b["content"]) for b in blocks]
    tail = list(itertools.takewhile(lambda m: m.get("role") == "tool" or m.get("type") == "function_call_output", reversed(turns)))[::-1]
    return [(m["tool_call_id"], m["content"]) if kind == "chat" else (m["call_id"], m["output"]) for m in tail]


def calls_in(kind, item):
    """For one element of a history: (ids of the tool calls it makes, ids of the calls it answers)."""
    if kind == "anthropic":
        blocks = item["content"] if isinstance(item["content"], list) else []
        return [b["id"] for b in blocks if b["type"] == "tool_use"], [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"]
    if kind == "chat":
        return [c["id"] for c in item.get("tool_calls", [])], [item["tool_call_id"]] if item["role"] == "tool" else []
    return ([item["call_id"]] if item.get("type") == "function_call" else []), ([item["call_id"]] if item.get("type") == "function_call_output" else [])


def check_requests(kind, api):
    """Rules for every request of every scenario: the right endpoint, no sampling parameters, a history that only grows
    (reasoning that is sent back is only valid in an unedited conversation), every tool call answered exactly once and
    in order before anything else is said, no empty Anthropic message, and nothing from the answer side of the bank."""
    waits_for_results = ("user",) if kind == "responses" else ("user", "assistant")     # a Responses turn is several items
    previous = []
    for request in api.requests:
        body = request["body"]
        assert request["path"] == PATHS[kind]
        assert not SAMPLING & set(body), "sampling parameters must not be sent"
        turns = history(kind, body)
        assert turns[:len(previous)] == previous, "the history is only ever appended to"
        previous = turns
        open_calls = []
        for item in turns:
            assert kind != "anthropic" or item["content"], "the Messages API rejects a message with empty content"
            asked, answered = calls_in(kind, item)
            assert answered == open_calls[:len(answered)], "a result answers the next open call"
            open_calls = open_calls[len(answered):]
            if item.get("role") in waits_for_results:
                assert not open_calls, "all results come before the next message"
            open_calls += asked
        assert not open_calls, "every tool call gets a result"
    sent = json.dumps(api.bodies, ensure_ascii=False)
    assert not [secret for secret in SECRETS if secret in sent], "a request reveals part of the answer key"


def wire_tools(kind, specs):
    """The tool definitions of the environment in the form each API takes them."""
    if kind == "anthropic":
        return [{"name": s["name"], "description": s["description"], "input_schema": s["input_schema"]} for s in specs]
    if kind == "chat":
        return [{"type": "function", "function": {"name": s["name"], "description": s["description"], "parameters": s["input_schema"]}} for s in specs]
    return [{"type": "function", "name": s["name"], "description": s["description"], "parameters": s["input_schema"], "strict": False} for s in specs]


def opening(kind, body):
    """The part of a request that states the system prompt and the task."""
    return (body["system"], body["messages"][:1]) if kind == "anthropic" else (None, history(kind, body)[:2])


def expected_opening(kind, closed_book=False):
    system, task = system_prompt(BANK.as_of, closed_book), {"role": "user", "content": user_prompt(TASK.public())}
    if kind == "anthropic":
        return system, [task]
    return None, [{"role": "developer" if kind == "responses" else "system", "content": system}, task]


# ------------------------------------------------------------------ the tool loop, for all three adapters
@pytest.mark.parametrize("kind", KINDS)
def test_tool_loop_runs_until_the_submission_is_accepted(drive, kind):
    search = ("search_law", {"query": "股东向股东以外的人转让股权 优先购买权", "law": "公司法"})
    rec, api = drive(kind, [model_turn(kind, "先查法条。", [search]), model_turn(kind, calls=[LOOKUP, SUM]),
                            model_turn(kind, calls=[("submit_answer", {**GOLD, "analysis": "依据公司法第八十四条。"})])])
    assert (rec["status"], rec["error"]) == ("submitted", "") and rec["result"]["passed"] is True
    assert [c["tool"] for c in rec["tool_calls"]] == ["search_law", "get_article", "calculate", "submit_answer"]
    assert rec["submission"]["answers"] == GOLD and rec["submission"]["analysis"] == "依据公司法第八十四条。"
    assert len(api.requests) == 3                        # and no fourth after the answer was accepted: drive() would have failed
    (_, found), = tool_results(kind, api.bodies[1])
    assert "第八十四条" in found
    (_, article), (_, product) = tool_results(kind, api.bodies[2])
    assert "三十日内未答复的，视为放弃优先购买权" in article and product == "42"


@pytest.mark.parametrize("kind", KINDS)
def test_rejected_submission_goes_on_and_a_wrong_answer_is_scored(drive, kind):
    """The loop ends when a submission is accepted, not when submit_answer is first called; a wrong answer is not an error."""
    rec, api = drive(kind, [model_turn(kind, calls=[("submit_answer", {**GOLD, "consent": "Z"})]),
                            model_turn(kind, calls=[("submit_answer", {**GOLD, "consent": "A"})])])
    (_, rejection), = tool_results(kind, api.bodies[1])
    assert "未被接受" in rejection and "consent" in rejection
    assert rec["status"] == "submitted" and rec["submit_attempts"] == 2
    assert rec["result"]["passed"] is False and rec["result"]["n_correct"] == 4 and rec["result"]["fields"]["consent"]["correct"] is False


@pytest.mark.parametrize("kind", KINDS)
def test_every_request_carries_the_prompts_the_tools_and_nothing_unasked(drive, kind):
    _, api = drive(kind, [model_turn(kind, calls=[LOOKUP]), model_turn(kind, "答案是 B。"), model_turn(kind, calls=[SUBMIT])])
    specs = tool_specs(TASK.public())
    assert specs[-1]["name"] == "submit_answer" and len(api.bodies) == 3
    for body in api.bodies:
        assert set(body) == DEFAULT_PARAMETERS[kind]
        assert body["model"] == "test-model" and body["tools"] == wire_tools(kind, specs)
        assert opening(kind, body) == expected_opening(kind)
        assert body.get("store") is (False if kind == "responses" else None)         # nothing is kept on the server


@pytest.mark.parametrize("kind", KINDS)
def test_closed_book_attempt_is_offered_no_lookup_tools(drive, kind):
    """The adapter offers what the environment offers; it has no tool list or prompt of its own."""
    rec, api = drive(kind, [model_turn(kind, calls=[LOOKUP]), model_turn(kind, calls=[SUBMIT])], closed_book=True)
    specs = tool_specs(TASK.public(), closed_book=True)
    assert {"search_law", "get_article"}.isdisjoint(s["name"] for s in specs)
    for body in api.bodies:
        assert body["tools"] == wire_tools(kind, specs) and opening(kind, body) == expected_opening(kind, closed_book=True)
    (_, answer), = tool_results(kind, api.bodies[1])
    assert "不提供法规原文" in answer and rec["status"] == "submitted" and rec["closed_book"] is True


@pytest.mark.parametrize("kind", KINDS)
def test_turns_without_a_tool_call_are_nudged_then_given_up(drive, kind):
    rec, api = drive(kind, lambda path, body, n: model_turn(kind, "我认为答案是 B。"))
    assert len(api.requests) == MAX_NUDGES + 1
    assert harness_notes(kind, api.bodies[-1]) == [NUDGE] * MAX_NUDGES and "submit_answer" in NUDGE
    assert json.dumps(history(kind, api.bodies[-1]), ensure_ascii=False).count("我认为答案是 B。") == MAX_NUDGES     # what the model said stays
    assert rec["status"] == "no_submission" and rec["submission"] is None
    assert rec["result"]["passed"] is False and rec["result"]["n_correct"] == 0          # scored as failed, unlike an error


@pytest.mark.parametrize("kind", KINDS)
def test_nudge_count_starts_again_after_a_tool_call(drive, kind):
    def talk():
        return [model_turn(kind, "让我想想。") for _ in range(MAX_NUDGES)]

    rec, api = drive(kind, [*talk(), model_turn(kind, calls=[SUM]), *talk(), model_turn(kind, calls=[SUBMIT])])
    assert rec["status"] == "submitted" and len(api.requests) == 2 * MAX_NUDGES + 2
    assert harness_notes(kind, api.bodies[-1]) == [NUDGE] * (2 * MAX_NUDGES)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("calls", [[], [SUBMIT]], ids=["text", "tool call"])
def test_turns_cut_off_by_the_output_limit_are_tolerated_only_so_often(drive, kind, calls):
    """A model that keeps running into the limit ends as no_submission, and its cut-off call is never executed."""
    rec, api = drive(kind, lambda path, body, n: model_turn(kind, "……", calls, cut=True))
    assert len(api.requests) == MAX_TRUNCATIONS + 1
    assert rec["status"] == "no_submission" and rec["tool_calls"] == [] and rec["result"]["passed"] is False


@pytest.mark.parametrize("kind", KINDS)
def test_attempt_goes_on_after_the_tolerated_truncations(drive, kind):
    cut = [model_turn(kind, "……", cut=True) for _ in range(MAX_TRUNCATIONS)]
    rec, api = drive(kind, [*cut, model_turn(kind, calls=[SUBMIT])])
    assert rec["status"] == "submitted" and rec["result"]["passed"] is True
    assert harness_notes(kind, api.bodies[-1]) == [CUT_NOTE[kind]] * MAX_TRUNCATIONS         # told what happened, and not nudged for it


@pytest.mark.parametrize("kind", ["anthropic", "chat"])
def test_cut_off_tool_call_is_not_executed_but_the_complete_ones_before_it_are(drive, kind):
    rec, api = drive(kind, [model_turn(kind, calls=[SUM, LOOKUP, ("submit_answer", {"consent": "B"})], cut=True), model_turn(kind, calls=[SUBMIT])])
    (_, product), (_, article), (_, cut) = tool_results(kind, api.bodies[1])
    assert product == "42" and "第八十四条" in article and "截断" in cut and "没有执行" in cut
    assert [c["tool"] for c in rec["tool_calls"]] == ["calculate", "get_article", "submit_answer"]
    assert rec["status"] == "submitted" and rec["submit_attempts"] == 1 and rec["result"]["passed"] is True


@pytest.mark.parametrize("kind", KINDS)
def test_max_turns_bounds_a_model_that_never_submits(drive, kind):
    rec, api = drive(kind, lambda path, body, n: model_turn(kind, calls=[SUM]), max_turns=3)
    assert len(api.requests) == 3 and rec["n_tool_calls"] == 3 and rec["status"] == "no_submission"


@pytest.mark.parametrize("kind", KINDS)
def test_one_adapter_serves_concurrent_attempts_without_mixing_them(mini, corpus, kind):
    """run_eval hands one adapter instance to all concurrent attempts, so no part of a conversation may live on the instance."""
    def script(path, body, n):
        said = json.dumps(history(kind, body), ensure_ascii=False)
        loan = "借款合同" in said                                               # the task with the attached contract
        assert ("股东" in said) != loan, "a request holds material of both tasks"
        if not tool_results(kind, body):
            return model_turn(kind, calls=[("read_document", {"name": DOC_NAME})] if loan else [LOOKUP])
        return model_turn(kind, calls=[("submit_answer", GOLD2 if loan else GOLD)])

    with FakeAPI(script) as api:
        async def both():
            agent = build(kind, api)
            try:
                return await asyncio.gather(*(run_attempt(agent, task, mini, corpus) for task in mini.tasks))
            finally:
                await agent.client.close()
        records = asyncio.run(both())
    assert api.errors == [] and len(api.requests) == 4
    assert {r["task_id"]: (r["status"], r["result"]["passed"], r["n_tool_calls"]) for r in records} == {
        "zz_001": ("submitted", True, 2), "zz_002": ("submitted", True, 2)}


# ------------------------------------------------------------------ failures of the API are not answers of the model
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("status", [400, 401, 429, 500, 529])
def test_http_error_is_an_error_not_a_wrong_answer(drive, kind, status):
    rec, api = drive(kind, [http_error(kind, status, "boom")])
    assert rec["status"] == "error" and rec["result"] is None and "boom" in rec["error"]
    assert rec["submission"] is None and rec["usage"]["turns"] == 0 and len(api.requests) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_unreachable_api_is_an_error(corpus, kind):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))                                            # a port that is bound but not listening refuses connections
        rec = attempt(build(kind, SimpleNamespace(url=f"http://127.0.0.1:{taken.getsockname()[1]}")), corpus)
    assert rec["status"] == "error" and rec["result"] is None and rec["error"] and rec["usage"]["turns"] == 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("payload", ["error object", "empty object"])
def test_reply_that_is_not_a_model_response_is_an_error(drive, kind, payload):
    """Some gateways report an upstream failure with HTTP 200. That is a failure of the API: it must not be nudged
    like a model that said nothing and then be scored as the model's failed attempt."""
    body = http_error(kind, 200, "upstream overloaded")[1] if payload == "error object" else {}
    rec, _ = drive(kind, lambda path, request, n: body)
    assert rec["status"] == "error" and rec["result"] is None


@pytest.mark.parametrize("kind", KINDS)
def test_usage_is_summed_over_all_turns(drive, kind):
    stops = {"anthropic": ["tool_use", "end_turn", "max_tokens", "tool_use"], "chat": ["tool_calls", "stop", "length", "tool_calls"],
             "responses": ["completed", "completed", "max_output_tokens", "completed"]}
    rec, _ = drive(kind, [model_turn(kind, calls=[SUM], tokens=(1000, 50)), model_turn(kind, "想一想。", tokens=(1200, 7)),
                          model_turn(kind, "……", cut=True, tokens=(1300, 16000)), model_turn(kind, calls=[SUBMIT], tokens=(1500, 300))])
    usage = rec["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["turns"]) == (5000, 16357, 4) and usage["stop_reasons"] == stops[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_usage_and_tool_calls_survive_a_later_api_failure(drive, kind):
    rec, _ = drive(kind, [model_turn(kind, calls=[SUM], tokens=(1000, 50)), http_error(kind, 500, "boom")])
    assert rec["status"] == "error" and rec["result"] is None and "boom" in rec["error"]
    assert (rec["usage"]["input_tokens"], rec["usage"]["output_tokens"], rec["usage"]["turns"]) == (1000, 50, 1)
    assert [c["tool"] for c in rec["tool_calls"]] == ["calculate"]


# ------------------------------------------------------------------ refusals
REFUSALS = {
    "anthropic, with category": ("anthropic", anthropic_message([], "refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": "…"}),
                                 "cyber"),
    "anthropic, with text": ("anthropic", anthropic_message([{"type": "text", "text": "我不能协助。"}], "refusal"), "refusal"),
    "anthropic, no details": ("anthropic", anthropic_message([], "refusal", stop_details=None), "refusal"),
    "anthropic, cutting off a tool call": ("anthropic", anthropic_message([tool_use(1, *SUBMIT)], "refusal"), "refusal"),
    "chat, refusal field": ("chat", openai_completion(None, refusal="我不能协助这个请求。"), "我不能协助这个请求。"),
    "chat, content filter": ("chat", openai_completion("", finish_reason="content_filter"), "content_filter"),
    "chat, filtered with a tool call": ("chat", openai_completion(None, [SUBMIT], finish_reason="content_filter"), "content_filter"),
    "responses, refusal part": ("responses", openai_response([reasoning_item(1), output_message(1, refusal="我不能协助这个请求。")]), "我不能协助这个请求。"),
    "responses, content filter": ("responses", openai_response([], "incomplete", "content_filter"), "content_filter"),
}


@pytest.mark.parametrize("kind, reply, reason", REFUSALS.values(), ids=REFUSALS.keys())
def test_refusal_is_recorded_as_refused_and_scored_as_failed(drive, kind, reply, reason):
    rec, api = drive(kind, [reply])                                             # one request: no retry, no other model
    assert rec["status"] == "refused" and reason in rec["error"]
    assert rec["result"] is not None and rec["result"]["passed"] is False and rec["result"]["n_correct"] == 0
    assert rec["tool_calls"] == [] and rec["submission"] is None                # a call in a refused turn may be cut off: it is not run
    assert rec["usage"]["turns"] == 1 and len(api.requests) == 1


@pytest.mark.parametrize("name", ["anthropic, no details", "chat, refusal field", "responses, refusal part"])
def test_refusal_after_tool_calls_keeps_what_was_done(drive, name):
    kind, reply, _ = REFUSALS[name]
    rec, _ = drive(kind, [model_turn(kind, calls=[SUM]), reply])
    assert rec["status"] == "refused" and rec["usage"]["turns"] == 2 and [c["tool"] for c in rec["tool_calls"]] == ["calculate"]


# ------------------------------------------------------------------ options
@pytest.mark.parametrize("kind, options, name", [("anthropic", {}, "max_tokens"), ("chat", {}, "max_completion_tokens"),
                                                  ("chat", {"compat": True}, "max_tokens"), ("responses", {}, "max_output_tokens")],
                         ids=["anthropic", "chat", "chat compat", "responses"])
def test_output_limit_goes_out_under_the_name_the_api_uses(drive, kind, options, name):
    _, api = drive(kind, [model_turn(kind, calls=[SUM]), model_turn(kind, calls=[SUBMIT])], max_tokens=4321, **options)
    for body in api.bodies:
        assert {k: body[k] for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") if k in body} == {name: 4321}


@pytest.mark.parametrize("kind", KINDS)
def test_effort_is_sent_when_given_and_only_then(drive, kind):
    name, value = EFFORT[kind]
    _, api = drive(kind, [model_turn(kind, calls=[SUM]), model_turn(kind, calls=[SUBMIT])], effort="high")
    assert [body[name] for body in api.bodies] == [value, value]
    _, api = drive(kind, [model_turn(kind, calls=[SUBMIT])], effort=None)
    assert name not in api.bodies[0]


@pytest.mark.parametrize("kind, extra", [("anthropic", {"thinking": {"type": "adaptive"}, "metadata": {"user_id": "bench"}}),
                                          ("chat", {"parallel_tool_calls": False, "service_tier": "flex"}),
                                          ("responses", {"parallel_tool_calls": False, "metadata": {"run": "bench"}})], ids=KINDS)
def test_request_extra_is_merged_into_every_request(drive, kind, extra):
    given = copy.deepcopy(extra)
    _, api = drive(kind, [model_turn(kind, calls=[SUM]), model_turn(kind, calls=[SUBMIT])], effort="high", request_extra=given)
    for body in api.bodies:
        assert {k: body[k] for k in extra} == extra and body[EFFORT[kind][0]] == EFFORT[kind][1]
        assert set(body) == DEFAULT_PARAMETERS[kind] | set(extra) | {EFFORT[kind][0]}
    assert given == extra                                                       # the caller's dict is left alone


@pytest.mark.parametrize("kind", KINDS)
def test_request_extra_reaches_the_api_when_the_sdk_has_no_such_parameter(drive, kind):
    """Vendor switches the SDK does not know (enable_thinking on some compatible endpoints) are what request_extra is for."""
    rec, api = drive(kind, [model_turn(kind, calls=[SUBMIT])], request_extra={"enable_thinking": False})
    assert rec["status"] == "submitted", rec["error"]
    assert api.bodies[0]["enable_thinking"] is False


@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "as extra_body"])
@pytest.mark.parametrize("kind, extra", [("anthropic", {"output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}}),
                                          ("responses", {"reasoning": {"summary": "auto"}})], ids=["anthropic", "responses"])
def test_effort_is_not_dropped_when_request_extra_adds_to_the_same_parameter(drive, kind, extra, wrapped):
    """The effort is recorded with the results as a setting of the run, so it must not silently fail to reach the API."""
    name, value = EFFORT[kind]
    _, api = drive(kind, [model_turn(kind, calls=[SUBMIT])], effort="high", request_extra={"extra_body": extra} if wrapped else extra)
    assert api.bodies[0][name] == {**value, **extra[name]}


# ------------------------------------------------------------------ Anthropic Messages API
def test_anthropic_assistant_content_goes_back_whole_and_results_in_one_message(drive):
    first = [{"type": "thinking", "thinking": "先确定适用的条文。", "signature": "sig-1"}, {"type": "redacted_thinking", "data": "b3BhcXVl"},
             {"type": "text", "text": "先查法条。", "citations": None},
             {**tool_use(1, "search_law", {"query": "股东向股东以外的人转让股权", "law": "公司法", "top_k": 3}), "caller": {"type": "direct"}}]
    second = [{"type": "thinking", "thinking": "", "signature": "sig-2"}, tool_use(2, *LOOKUP), tool_use(3, *SUM), tool_use(4, "no_such_tool", {})]
    rec, api = drive("anthropic", [anthropic_message(first), anthropic_message(second), anthropic_message([tool_use(5, *SUBMIT)])])
    assistant, results = api.bodies[1]["messages"][1:]
    assert assistant == {"role": "assistant", "content": first}                 # thinking blocks stay with their tool call, untouched
    assert results["role"] == "user" and [(b["type"], b["tool_use_id"]) for b in results["content"]] == [("tool_result", "toolu_1")]
    assert "第八十四条" in results["content"][0]["content"]
    assistant, results = api.bodies[2]["messages"][3:]
    assert assistant == {"role": "assistant", "content": second}
    assert results["role"] == "user" and [b["tool_use_id"] for b in results["content"]] == ["toolu_2", "toolu_3", "toolu_4"]
    assert results["content"][1] == {"type": "tool_result", "tool_use_id": "toolu_3", "content": "42"}
    assert "no_such_tool" in results["content"][2]["content"]                   # an unknown tool is answered, not fatal
    assert rec["status"] == "submitted" and rec["n_tool_calls"] == 5


def test_anthropic_cut_off_tool_use_gets_an_error_result(drive):
    cut = anthropic_message([{"type": "text", "text": "提交。"}, tool_use(1, *SUM), tool_use(2, "submit_answer", {"consent": "B"})], "max_tokens")
    rec, api = drive("anthropic", [cut, anthropic_message([tool_use(3, *SUBMIT)])])
    done, skipped = api.bodies[1]["messages"][-1]["content"]
    assert done == {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}
    assert skipped["tool_use_id"] == "toolu_2" and skipped["is_error"] is True and "截断" in skipped["content"]
    assert rec["submit_attempts"] == 1 and rec["result"]["passed"] is True


def test_anthropic_pause_turn_is_resumed_without_a_nudge(drive):
    paused = [{"type": "text", "text": "正在处理。"}]
    script = [anthropic_message(paused, "pause_turn"), *[anthropic_message([], "pause_turn")] * (MAX_NUDGES + 1), anthropic_message([tool_use(1, *SUBMIT)])]
    rec, api = drive("anthropic", script)
    first, second, third = (body["messages"] for body in api.bodies[:3])
    assert second == first + [{"role": "assistant", "content": paused}]         # what the model has so far, and nothing from the harness
    assert third == second                                                      # an empty paused turn adds nothing: the request is repeated
    assert harness_notes("anthropic", api.bodies[-1]) == []
    assert rec["status"] == "submitted" and rec["usage"]["turns"] == MAX_NUDGES + 3


def test_anthropic_endless_pausing_is_bounded_by_max_turns(drive):
    rec, api = drive("anthropic", lambda path, body, n: anthropic_message([], "pause_turn"), max_turns=4)
    assert len(api.requests) == 4 and rec["status"] == "no_submission"


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "pause_turn", "stop_sequence"])
@pytest.mark.parametrize("content", [[], None], ids=["empty list", "null"])
def test_anthropic_turn_without_content_is_never_sent_back(drive, stop_reason, content):
    rec, api = drive("anthropic", [anthropic_message(content, stop_reason), anthropic_message([tool_use(1, *SUBMIT)])])
    assert [m["role"] for m in api.bodies[1]["messages"]].count("assistant") == 0
    assert rec["status"] == "submitted"


def test_anthropic_cut_off_text_is_kept_and_followed_by_a_request_to_continue(drive):
    text = [{"type": "text", "text": "根据公司法第八十四条，股东向股东以外的人转让股权的，应当"}]
    _, api = drive("anthropic", [anthropic_message(text, "max_tokens"), anthropic_message([tool_use(1, *SUBMIT)])])
    assert api.bodies[1]["messages"][1:] == [{"role": "assistant", "content": text}, {"role": "user", "content": CONTINUE}]


# ------------------------------------------------------------------ OpenAI Chat Completions
def test_chat_tool_calls_go_back_as_sent_and_each_gets_one_tool_message(drive):
    calls = [LOOKUP, SUM, ("get_article", '{"law": "公司法", "arti'), ("no_such_tool", {})]
    first = openai_completion("先查。", calls)
    rec, api = drive("chat", [first, openai_completion(calls=[SUBMIT])])
    assistant, *answers = api.bodies[1]["messages"][2:]
    sent = copy.deepcopy(first["choices"][0]["message"]["tool_calls"])
    sent[2]["function"]["arguments"] = "{}"                                     # broken JSON is not sent back: some servers parse the history and reject it
    assert assistant == {"role": "assistant", "content": "先查。", "tool_calls": sent}
    assert [(m["role"], m["tool_call_id"]) for m in answers] == [("tool", f"call_{i}") for i in range(4)]
    assert all(set(m) == {"role", "tool_call_id", "content"} for m in answers)
    article, product, malformed, unknown = (m["content"] for m in answers)
    assert "第八十四条" in article and product == "42" and "JSON" in malformed and '{"law": "公司法", "arti' in malformed and "no_such_tool" in unknown
    assert [c["tool"] for c in rec["tool_calls"]] == ["get_article", "calculate", "no_such_tool", "submit_answer"]


def test_chat_cut_off_arguments_are_not_parsed_or_executed(drive):
    cut = openai_completion(None, [SUM, ("submit_answer", '{"consent": "B", "silent_da')], finish_reason="length")
    rec, api = drive("chat", [cut, openai_completion(calls=[SUBMIT])])
    (_, product), (_, skipped) = tool_results("chat", api.bodies[1])
    assert product == "42" and "截断" in skipped
    assert rec["submit_attempts"] == 1 and rec["result"]["passed"] is True


def test_chat_cut_off_text_is_kept_and_followed_by_a_request_to_continue(drive):
    _, api = drive("chat", [openai_completion("根据公司法第八十四条，应当", finish_reason="length"), openai_completion(calls=[SUBMIT])])
    assert api.bodies[1]["messages"][2:] == [{"role": "assistant", "content": "根据公司法第八十四条，应当"}, {"role": "user", "content": CONTINUE}]


def test_chat_reasoning_content_goes_back_on_the_message_it_came_with(drive):
    """Vendors that return their reasoning in reasoning_content want it back, with tool calls and without."""
    script = [openai_completion(None, [SUM], reasoning_content="需要先算一下。"),             # with a tool call
              openai_completion("我认为答案是 B。", reasoning_content="再想想。"),             # with text only
              openai_completion(None, reasoning_content="只有推理，没有正文。"),               # with nothing else
              openai_completion(None, [SUM]),                                               # a server that has no such field
              openai_completion(None, [SUBMIT])]
    rec, api = drive("chat", script)
    assistants = [m for m in api.bodies[-1]["messages"] if m["role"] == "assistant"]
    assert [m.get("reasoning_content") for m in assistants] == ["需要先算一下。", "再想想。", "只有推理，没有正文。", None]
    assert "tool_calls" in assistants[0] and assistants[1]["content"] == "我认为答案是 B。"
    assert "reasoning_content" not in assistants[3]                             # never invented for a server that did not send it
    assert rec["status"] == "submitted"


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}], ids=["no usage", "null counts"])
def test_chat_reply_without_token_counts_is_still_a_turn(drive, usage):
    reply = openai_completion(calls=[SUBMIT])
    reply["usage"] = usage
    rec, _ = drive("chat", [reply])
    assert rec["status"] == "submitted" and (rec["usage"]["input_tokens"], rec["usage"]["output_tokens"], rec["usage"]["turns"]) == (0, 0, 1)


# ------------------------------------------------------------------ malformed tool arguments (the two OpenAI formats carry them as text)
MALFORMED = {"not json": "{not json", "unfinished": '{"consent": "B", "silent_da', "array": '["B", 30]', "string": '"B"', "number": "30",
             "null": "null", "python dict": "{'consent': 'B'}", "two objects": '{"consent": "B"} {"silent_days": 30}',
             "deeply nested": "[" * 100_000}


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("arguments", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_tool_arguments_are_explained_to_the_model_and_not_executed(drive, kind, arguments):
    rec, api = drive(kind, [model_turn(kind, calls=[("submit_answer", arguments)]), model_turn(kind, calls=[SUBMIT])])
    assert rec["status"] == "submitted", rec["error"]                           # whatever the model wrote, the attempt goes on
    (_, explanation), = tool_results(kind, api.bodies[1])
    assert "JSON" in explanation
    assert rec["submit_attempts"] == 1 and rec["n_tool_calls"] == 1 and rec["result"]["passed"] is True


@pytest.mark.parametrize("kind", ["chat", "responses"])
@pytest.mark.parametrize("arguments", ["", "{}", " {} "], ids=["empty string", "empty object", "padded"])
def test_empty_tool_arguments_mean_a_call_without_arguments(drive, kind, arguments):
    rec, api = drive(kind, [model_turn(kind, calls=[("list_laws", arguments)]), model_turn(kind, calls=[SUBMIT])])
    (_, listing), = tool_results(kind, api.bodies[1])
    assert "中华人民共和国公司法" in listing and [c["tool"] for c in rec["tool_calls"]] == ["list_laws", "submit_answer"]


# ------------------------------------------------------------------ OpenAI Responses API
def test_responses_output_items_go_back_unchanged_followed_by_one_output_per_call(drive):
    """Reasoning items are opaque and must return exactly as received; fields this SDK version does not know included."""
    items = [{**reasoning_item(1), "status": None, "content": [{"type": "reasoning_text", "text": "先确定条文。"}]},
             {**output_message(1, "先查法条。"), "phase": "commentary"},
             function_call(1, *LOOKUP), reasoning_item(2), {**function_call(2, *SUM), "some_future_field": {"a": 1}}]
    rec, api = drive("responses", [openai_response(items), openai_response([reasoning_item(3), function_call(3, *SUBMIT)])])
    first, second = api.bodies[0]["input"], api.bodies[1]["input"]
    assert second[:len(first) + len(items)] == first + items
    outputs = second[len(first) + len(items):]
    assert [(o["type"], o["call_id"]) for o in outputs] == [("function_call_output", "call_1"), ("function_call_output", "call_2")]
    assert all(set(o) == {"type", "call_id", "output"} for o in outputs)
    assert "第八十四条" in outputs[0]["output"] and outputs[1]["output"] == "42"
    assert rec["status"] == "submitted" and rec["result"]["passed"] is True


def test_responses_cut_off_turn_is_dropped_whole(drive):
    """The limit covers reasoning too, so a cut-off response may end anywhere: none of it is sent back or executed."""
    cut = openai_response([reasoning_item(1), output_message(1, "提交答案。"), function_call(1, *SUBMIT)], "incomplete", "max_output_tokens")
    rec, api = drive("responses", [cut, openai_response([function_call(2, *SUBMIT)])])
    assert api.bodies[1]["input"] == api.bodies[0]["input"] + [{"role": "user", "content": RETRY_SHORTER}]
    assert rec["status"] == "submitted" and rec["submit_attempts"] == 1 and rec["usage"]["stop_reasons"] == ["max_output_tokens", "completed"]


UNUSABLE = {"failed": openai_response([function_call(1, *SUBMIT)], "failed", error={"code": "server_error", "message": "kaput"}),
            "cancelled": openai_response([function_call(1, *SUBMIT)], "cancelled"),
            "still in progress": openai_response([function_call(1, *SUBMIT)], "in_progress"),
            "incomplete, unknown reason": openai_response([function_call(1, *SUBMIT)], "incomplete", "some_new_reason"),
            "incomplete, no reason": openai_response([function_call(1, *SUBMIT)], "incomplete")}


@pytest.mark.parametrize("reply", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_responses_that_did_not_complete_are_errors_and_nothing_in_them_is_executed(drive, reply):
    rec, api = drive("responses", [reply])
    assert rec["status"] == "error" and rec["result"] is None and rec["tool_calls"] == [] and len(api.requests) == 1
    assert reply["status"] in rec["error"] and (reply["error"] is None or "kaput" in rec["error"])


# ------------------------------------------------------------------ make_agent
@pytest.fixture
def sdk_keys(monkeypatch):
    """make_agent builds the SDK's default client, which wants a key (and makes no request until used)."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")


@pytest.mark.parametrize("spec, cls, model, compat", [
    ("anthropic:claude-test", AnthropicAgent, "claude-test", None),
    ("openai:gpt-test", OpenAIResponsesAgent, "gpt-test", None),
    ("openai-chat:gpt-test", OpenAIChatAgent, "gpt-test", False),
    ("openai-compat:deepseek-test", OpenAIChatAgent, "deepseek-test", True),
    ("openai-compat:org/model:free", OpenAIChatAgent, "org/model:free", True),       # everything after the first colon is the model
    ("openai:ft:gpt-test:org::abc", OpenAIResponsesAgent, "ft:gpt-test:org::abc", None),
    ("anthropic:openai:x", AnthropicAgent, "openai:x", None),
])
def test_make_agent_picks_the_adapter_and_keeps_the_model_name(sdk_keys, spec, cls, model, compat):
    agent = make_agent(spec)
    assert type(agent) is cls and isinstance(agent, BaseAgent)
    assert agent.model == model and getattr(agent, "compat", None) is compat
    assert agent.effort is None and agent.request_extra == {} and agent.max_tokens > 0          # the adapter's own defaults


@pytest.mark.parametrize("spec", ["", ":", "claude-test", "anthropic", "anthropic:", ":claude-test", "someone:model", "claude:claude-test",
                                  "openai_chat:gpt-test"])
def test_make_agent_rejects_a_spec_without_model_or_with_an_unknown_provider(sdk_keys, spec):
    with pytest.raises(ValueError):
        make_agent(spec)


def test_make_agent_names_the_providers_it_knows(sdk_keys):
    with pytest.raises(ValueError) as e:
        make_agent("someone:model")
    assert "someone" in str(e.value) and all(provider in str(e.value) for provider in PROVIDERS)


@pytest.mark.parametrize("spec, kind, limit", [("anthropic:claude-test", "anthropic", "max_tokens"), ("openai:gpt-test", "responses", "max_output_tokens"),
                                              ("openai-chat:gpt-test", "chat", "max_completion_tokens"),
                                              ("openai-compat:vendor/model:free", "chat", "max_tokens")])
def test_make_agent_options_reach_the_api_through_the_default_client(corpus, monkeypatch, spec, kind, limit):
    """Key and endpoint come from the environment; model name, effort, output limit and extras from the arguments."""
    with FakeAPI([model_turn(kind, calls=[SUBMIT])]) as api:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_BASE_URL", api.url + "/v1")
        rec = attempt(make_agent(spec, effort="high", max_tokens=4321, request_extra={"metadata": {"user_id": "bench"}}), corpus)
    assert rec["status"] == "submitted" and rec["result"]["passed"] is True and api.errors == []
    (request,) = api.requests
    body = request["body"]
    assert request["path"] == PATHS[kind] and body["model"] == spec.partition(":")[2]
    assert body[limit] == 4321 and body[EFFORT[kind][0]] == EFFORT[kind][1] and body["metadata"] == {"user_id": "bench"}


@pytest.mark.parametrize("spec, sdk", [("anthropic:m", "anthropic"), ("openai:m", "openai"), ("openai-chat:m", "openai"), ("openai-compat:m", "openai")])
def test_make_agent_without_the_sdk_says_which_extra_to_install(sdk_keys, monkeypatch, spec, sdk):
    monkeypatch.setitem(sys.modules, sdk, None)                                 # makes `import <sdk>` raise ImportError
    with pytest.raises(RuntimeError) as e:
        make_agent(spec)
    assert f"lawbench-agent[{sdk}]" in str(e.value) and "pip install" in str(e.value)


@pytest.mark.parametrize("missing, spec", [("anthropic", "openai:m"), ("anthropic", "openai-compat:m"), ("openai", "anthropic:m")])
def test_make_agent_needs_only_the_sdk_of_the_chosen_provider(sdk_keys, monkeypatch, missing, spec):
    monkeypatch.setitem(sys.modules, missing, None)
    assert isinstance(make_agent(spec), BaseAgent)


# ------------------------------------------------------------------ the interface in base.py
def test_base_agent_cannot_be_used_without_a_run_method():
    with pytest.raises(TypeError):
        BaseAgent()


def test_note_turn_counts_turns_without_numbers_and_bounds_the_list_of_stop_reasons(corpus):
    env = ToolEnv(TASK, corpus, BANK.as_of)
    note_turn(env, None, None, None)                                            # an API that reports no usage and no stop reason
    note_turn(env, 10, 5, "end_turn")
    assert (env.usage["input_tokens"], env.usage["output_tokens"], env.usage["turns"]) == (10, 5, 2)
    assert env.usage["stop_reasons"] == ["None", "end_turn"]
    for _ in range(1000):
        note_turn(env, 1, 1, "tool_use")
    assert (env.usage["turns"], env.usage["input_tokens"], env.usage["output_tokens"]) == (1002, 1010, 1005)
    assert len(env.usage["stop_reasons"]) < 1002                                # the record of an endless loop stays small


def test_custom_agent_may_return_its_usage(corpus):
    """The documented alternative to writing env.usage: return the numbers from run()."""
    class Custom(BaseAgent):
        async def run(self, system, user, env):
            assert [s["name"] for s in env.specs()][-1] == "submit_answer" and not env.task.has_keys
            env.call("submit_answer", GOLD)
            return {"input_tokens": 1234, "output_tokens": 56, "turns": 1}

    rec = asyncio.run(run_attempt(Custom(), TASK, BANK, corpus))
    assert rec["status"] == "submitted" and rec["result"]["passed"] is True
    assert (rec["usage"]["input_tokens"], rec["usage"]["output_tokens"], rec["usage"]["turns"]) == (1234, 56, 1)


# ------------------------------------------------------------------ one set of rules for a failing API
@pytest.fixture
def repeats(monkeypatch):
    """Failed requests are repeated as in real runs, without the waiting."""
    monkeypatch.setattr(base, "RETRIES", 4)


def aborted(kind):
    """HTTP 200 with a generation the server broke off; the tool call in it must not be executed."""
    if kind == "anthropic":
        return anthropic_message([tool_use(1, *SUBMIT)], "schema_enforcement_failed")
    if kind == "chat":
        return openai_completion(None, [SUBMIT], finish_reason="insufficient_system_resource")
    return openai_response([function_call(1, *SUBMIT)], "failed", error={"code": "server_error", "message": "kaput"})


TRANSIENT = {"rate limit": lambda kind: http_error(kind, 429, "slow down"), "server error": lambda kind: http_error(kind, 500), "overloaded": lambda kind: http_error(kind, 529),
             "error object with status 200": lambda kind: http_error(kind, 200, "upstream overloaded")[1], "aborted generation": aborted}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("failure", TRANSIENT.values(), ids=TRANSIENT.keys())
def test_a_passing_failure_is_repeated_with_the_same_request(drive, repeats, kind, failure):
    rec, api = drive(kind, [model_turn(kind, calls=[SUM]), failure(kind), failure(kind), model_turn(kind, calls=[SUBMIT])])
    assert rec["status"] == "submitted" and rec["result"]["passed"] is True and rec["submit_attempts"] == 1
    assert api.bodies[1] == api.bodies[2] == api.bodies[3]                      # the model is not told about it
    assert rec["usage"]["turns"] == 2 and rec["usage"]["api_failures"] == 2 and rec["usage"]["api_lost_seconds"] >= 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("failure", TRANSIENT.values(), ids=TRANSIENT.keys())
def test_a_failure_that_goes_on_is_an_error_whatever_the_model_had_done(drive, repeats, kind, failure):
    rec, api = drive(kind, lambda path, body, n: model_turn(kind, calls=[SUM]) if n == 1 else failure(kind))
    assert rec["status"] == "error" and rec["result"] is None and [c["tool"] for c in rec["tool_calls"]] == ["calculate"]
    billed = failure in (TRANSIENT["aborted generation"], TRANSIENT["error object with status 200"])
    assert len(api.requests) == 2 + (base.ABORTED_RETRIES if billed else base.RETRIES)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_request_that_cannot_succeed_is_not_repeated(drive, repeats, kind, status):
    rec, api = drive(kind, [http_error(kind, status, "no")])
    assert rec["status"] == "error" and len(api.requests) == 1


def test_an_exhausted_quota_is_not_waited_for(drive, repeats):
    body = {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota", "param": None, "code": "insufficient_quota"}}
    rec, api = drive("chat", [(429, body)])
    assert rec["status"] == "error" and "quota" in rec["error"] and len(api.requests) == 1


class Told(Exception):
    """An error as the SDKs raise it: a status, a body and the response's headers."""

    def __init__(self, status, headers=None, body=None):
        super().__init__(f"HTTP {status}")
        self.status_code, self.body, self.response = status, body, SimpleNamespace(headers=headers or {})


@pytest.mark.parametrize("headers,wait", [({"retry-after": "7"}, 7), ({"retry-after-ms": "1500"}, 1.5), ({"retry-after": "86400"}, base.MAX_WAIT)])
def test_the_server_decides_how_long_to_wait_up_to_a_limit(headers, wait):
    assert base._delay(Told(429, headers), 1) == wait


@pytest.mark.parametrize("headers", [{}, {"retry-after": "soon"}, {"retry-after": "0"}, {"retry-after": "-3"}])
def test_without_a_usable_answer_the_wait_doubles(monkeypatch, headers):
    monkeypatch.setattr(base, "BACKOFF", 2.0)
    for n in range(1, 12):
        longest = min(2.0 * 2 ** (n - 1), base.MAX_WAIT)
        assert 0.75 * longest <= base._delay(Told(503, headers), n) <= longest


@pytest.mark.parametrize("status,header,again", [(500, "false", False), (400, "true", True), (429, None, True), (400, None, False), (408, None, True), (409, None, True)])
def test_the_server_can_say_whether_to_repeat(status, header, again):
    assert base._transient(Told(status, {"x-should-retry": header} if header else {})) is again


def test_an_outage_is_given_up_after_a_while(corpus, monkeypatch):
    """Whatever the number of repetitions, an attempt does not wait for ever."""
    monkeypatch.setattr(base, "RETRIES", 10 ** 6)
    monkeypatch.setattr(base, "MAX_OUTAGE", 0.3)
    monkeypatch.setattr(base, "BACKOFF", 0.05)
    env, sent = ToolEnv(TASK, corpus, BANK.as_of), []

    async def send(limit):
        sent.append(limit)
        raise ApiFailure("overloaded") if len(sent) % 2 == 0 else Told(503)

    monkeypatch.setattr(base, "ABORTED_RETRIES", 10 ** 6)
    with pytest.raises((ApiFailure, Told)):
        asyncio.run(asyncio.wait_for(base.ask(env, send, 1000), 20))
    assert len(sent) > 2 and env.outage.failing and env.outage.seconds(0) > 0.3


# ------------------------------------------------------------------ refusals and long conversations that come as errors
def declined(kind, status, code, message):
    if kind == "anthropic":
        return status, {"type": "error", "error": {"type": code, "message": message}}
    return status, {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}}


DECLINED = [("anthropic", declined("anthropic", 400, "invalid_request_error", "Output blocked by content filtering policy")),
            ("chat", declined("chat", 400, "content_filter", "The response was filtered due to the prompt triggering a content management policy.")),
            ("chat", declined("chat", 400, "data_inspection_failed", "Input data may contain inappropriate content.")),
            ("chat", declined("chat", 400, "invalid_request_error", "Content Exists Risk")), ("chat", declined("chat", 400, "1301", "可能包含不安全或敏感内容")),
            ("responses", declined("responses", 400, "invalid_prompt", "Your prompt was flagged as potentially violating our usage policy.")),
            ("responses", openai_response([], "failed", error={"code": "bio_policy", "message": "blocked"})), ("chat", openai_completion("", finish_reason="sensitive"))]


@pytest.mark.parametrize("kind,reply", DECLINED)
def test_a_provider_that_declines_with_an_error_has_refused(drive, repeats, kind, reply):
    """The same event as a refusal in the answer, so it is scored the same way for every provider, and not repeated."""
    rec, api = drive(kind, [model_turn(kind, calls=[SUM]), reply])
    assert rec["status"] == "refused" and rec["result"]["passed"] is False and len(api.requests) == 2 and rec["error"]


TOO_LONG = {"anthropic": declined("anthropic", 400, "invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum"),
            "chat": declined("chat", 400, "context_length_exceeded", "This model's maximum context length is 32768 tokens."),
            "responses": declined("responses", 400, "context_length_exceeded", "Your input exceeds the context window of this model.")}
LIMIT = {"anthropic": "max_tokens", "chat": "max_completion_tokens", "responses": "max_output_tokens"}


@pytest.mark.parametrize("kind", KINDS)
def test_a_conversation_that_outgrows_the_model_ends_without_a_submission(drive, repeats, kind):
    rec, api = drive(kind, lambda path, body, n: model_turn(kind, calls=[SUM]) if n == 1 else TOO_LONG[kind])
    assert rec["status"] == "no_submission" and rec["error"].startswith("context window full") and rec["result"]["passed"] is False
    asked = [b[LIMIT[kind]] for b in api.bodies[1:]]
    assert asked == [DEFAULT_MAX_TOKENS // 2 ** i for i in range(len(asked))] and MIN_OUTPUT <= asked[-1] < 2 * MIN_OUTPUT


@pytest.mark.parametrize("kind", KINDS)
def test_a_request_too_long_only_because_of_the_output_limit_is_made_with_a_smaller_one(drive, repeats, kind):
    rec, api = drive(kind, lambda path, body, n: TOO_LONG[kind] if body[LIMIT[kind]] > 9000 else model_turn(kind, calls=[SUBMIT]))
    assert rec["status"] == "submitted" and [b[LIMIT[kind]] for b in api.bodies] == [32000, 16000, 8000]


def test_an_error_about_something_else_is_not_taken_for_a_refusal(drive):
    for code, message in (("invalid_request_error", "Range of max_tokens should be [1, 8192]"), ("invalid_api_key", "Incorrect API key provided")):
        rec, api = drive("chat", [declined("chat", 400, code, message)])
        assert rec["status"] == "error" and message in rec["error"] and len(api.requests) == 1


def test_anthropic_window_exceeded_mid_answer_counts_as_cut_off(drive):
    cut = anthropic_message([tool_use(1, *SUM), tool_use(2, "submit_answer", {"consent": "B"})], "model_context_window_exceeded")
    rec, api = drive("anthropic", [cut, anthropic_message([tool_use(3, *SUBMIT)])])
    assert api.bodies[1]["messages"][-1]["content"][1]["is_error"] is True and rec["submit_attempts"] == 1


# ------------------------------------------------------------------ equal treatment
def test_every_adapter_has_the_same_defaults(sdk_keys):
    agents = [make_agent(f"{p}:m") for p in PROVIDERS]
    assert {a.max_tokens for a in agents} == {DEFAULT_MAX_TOKENS} and {a.max_turns for a in agents} == {None}
    for a in agents:                                                            # repeating and timing belong to the harness
        assert a.client.max_retries == 0 and a.client.timeout.read is None and a.client.timeout.connect == 30.0


@pytest.mark.parametrize("kind", KINDS)
def test_the_turn_limit_follows_the_limit_on_tool_calls(corpus, kind):
    """A model that makes one call per turn can use every call it is allowed, whatever the operator has set."""
    with FakeAPI(lambda path, body, n: model_turn(kind, calls=[SUM])) as api:
        rec = attempt(build(kind, api), corpus, max_tool_calls=3)
    assert rec["error"] == "turn limit reached" and len(api.requests) == 3 + base.EXTRA_TURNS


@pytest.mark.parametrize("kind", KINDS)
def test_the_reason_for_giving_up_is_recorded(drive, kind):
    assert drive(kind, lambda path, body, n: model_turn(kind, "答案是 B。"))[0]["error"] == "the model stopped calling tools"
    assert drive(kind, lambda path, body, n: model_turn(kind, "……", cut=True))[0]["error"] == "responses kept running into the output limit"
    assert drive(kind, lambda path, body, n: model_turn(kind, calls=[SUM]), max_turns=2)[0]["error"] == "turn limit reached"


def test_cached_input_tokens_are_part_of_the_input(drive):
    turn = anthropic_message([tool_use(1, *SUBMIT)], usage={"input_tokens": 20, "cache_creation_input_tokens": 1500, "cache_read_input_tokens": 41000, "output_tokens": 9})
    rec, _ = drive("anthropic", [turn])
    assert (rec["usage"]["input_tokens"], rec["usage"]["cached_input_tokens"], rec["usage"]["output_tokens"]) == (42520, 41000, 9)
    turn = openai_completion(None, [SUBMIT], usage={"prompt_tokens": 42520, "completion_tokens": 9, "total_tokens": 42529, "prompt_tokens_details": {"cached_tokens": 41000}})
    rec, _ = drive("chat", [turn])
    assert (rec["usage"]["input_tokens"], rec["usage"]["cached_input_tokens"], rec["usage"]["output_tokens"]) == (42520, 41000, 9)


@pytest.mark.parametrize("kind", KINDS)
def test_the_model_name_the_api_returns_is_recorded(drive, kind):
    rec, _ = drive(kind, [model_turn(kind, calls=[SUM]), {**model_turn(kind, calls=[SUBMIT]), "model": "test-model-2026-12-01"}])
    assert rec["usage"]["models"] == ["test-model", "test-model-2026-12-01"]


def test_chat_fields_other_vendors_need_back_are_sent_back(drive):
    """A thought signature on a tool call, and reasoning under the names newer servers use."""
    first = openai_completion(None, [SUM], reasoning="先算一下。", reasoning_details=[{"type": "reasoning.text", "text": "先算一下。", "signature": "sig"}])
    call = first["choices"][0]["message"]["tool_calls"][0]
    call["extra_content"] = {"google": {"thought_signature": "abc"}}
    rec, api = drive("chat", [first, openai_completion(None, [SUBMIT])])
    back = api.bodies[1]["messages"][2]
    assert back == {"role": "assistant", "content": "", "tool_calls": [call], **{k: first["choices"][0]["message"][k] for k in ("reasoning", "reasoning_details")}}
    assert rec["status"] == "submitted"


# ------------------------------------------------------------------ what is recorded about the endpoint
@pytest.mark.parametrize("url,recorded", [
    ("https://api.example.com/v1/", "https://api.example.com/v1"), ("http://user:secret@127.0.0.1:8000/v1?key=secret", "http://127.0.0.1:8000/v1"), ("https://x.example", "https://x.example")])
def test_the_endpoint_is_recorded_without_credentials(url, recorded):
    assert endpoint(SimpleNamespace(base_url=url)) == recorded


def test_the_endpoint_of_something_that_is_not_a_client_is_empty():
    assert endpoint(None) == "" and endpoint(SimpleNamespace(base_url="http://[bad")) == ""


def test_request_options_leave_their_arguments_alone():
    defaults, extra = {"reasoning": {"effort": "high"}}, {"extra_body": {"reasoning": {"summary": "auto"}, "a": 1}, "a": 2, "timeout": 5}
    before = copy.deepcopy((defaults, extra))
    assert request_options(defaults, extra) == {"timeout": 5, "extra_body": {"reasoning": {"effort": "high", "summary": "auto"}, "a": 2}}
    assert (defaults, extra) == before and request_options({}, {}) == {}
