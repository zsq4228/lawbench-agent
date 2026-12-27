"""A local stand-in for the model APIs, so the adapters can be tested through the real SDK clients without a key or a bill.

It speaks just enough of three protocols: the Anthropic Messages API (/v1/messages), OpenAI Chat
Completions (/v1/chat/completions) and the OpenAI Responses API (/v1/responses). The helpers below
build the response bodies; FakeAPI serves them and keeps every request body it was sent.

`model_turn` and `http_error` build the same turn or error in any of the three wire formats, for
tests that hold for every adapter; the per-protocol helpers give full control over one format.
"""

import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STYLES = ("anthropic", "chat", "responses")
PATHS = {"anthropic": "/v1/messages", "chat": "/v1/chat/completions", "responses": "/v1/responses"}


class FakeAPI:
    """Serves POST requests from a script and records them in `requests` as {"path", "body"}.

    The script is either a function `script(path, body, n)` (n counts requests from 1) or a list of
    replies served in order. A reply is a dict (HTTP 200) or a tuple (status, dict).

    Nothing a script does can pass silently: an exception raised by a script function, and a request
    that arrives after a list has run out, are answered with HTTP 500 and noted in `errors`.
    Tests assert `api.errors == []` (or look at the number of requests) after the run.
    """

    def __init__(self, script):
        self.script, self.requests, self.errors = script, [], []
        lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    outer.requests.append({"path": self.path, "body": body})
                    n = len(outer.requests)
                try:
                    out = outer._reply(self.path, body, n)
                except BaseException as e:  # noqa: BLE001 - reported to the test through `errors`
                    outer.errors.append(f"request {n}: {type(e).__name__}: {e}")
                    out = (500, {"type": "error", "error": {"type": "api_error", "message": f"fake API script failed: {e}"}})
                status, payload = out if isinstance(out, tuple) else (200, out)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        # a short poll interval, because close() waits for the serving loop to notice the shutdown request
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def _reply(self, path, body, n):
        if callable(self.script):
            return self.script(path, body, n)
        if n > len(self.script):
            raise IndexError(f"unexpected request: the script has only {len(self.script)} replies")
        return self.script[n - 1]

    @property
    def bodies(self):
        """The JSON bodies of the requests received so far, in order."""
        return [r["body"] for r in self.requests]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------ Anthropic Messages API
def anthropic_message(content, stop_reason="tool_use", **extra):
    """A Messages API response. Pass e.g. usage=... or stop_details=... to override or add top-level fields."""
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "test-model", "content": content,
            "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20}, **extra}


def tool_use(i, name, args):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}


# ------------------------------------------------------------------ OpenAI Chat Completions
def _arguments(args):
    """Tool arguments as the JSON string the OpenAI APIs carry; a str is passed through as is (to send malformed JSON)."""
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def openai_completion(content=None, calls=(), finish_reason=None, usage=None, **message_extra):
    """A chat completion. `calls` is a list of (name, args); the ids are call_0, call_1, ...

    Extra keyword arguments become fields of the assistant message (refusal=..., reasoning_content=...).
    """
    message = {"role": "assistant", "content": content, **message_extra}
    if calls:
        message["tool_calls"] = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": _arguments(a)}}
                                 for i, (n, a) in enumerate(calls)]
    return {"id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or ("tool_calls" if calls else "stop")}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


# ------------------------------------------------------------------ OpenAI Responses API
def reasoning_item(i):
    """A reasoning output item as returned when nothing is stored on the server: opaque, to be sent back as is."""
    return {"type": "reasoning", "id": f"rs_{i}", "summary": [], "encrypted_content": f"encrypted-reasoning-{i}"}


def function_call(i, name, args):
    """A function_call output item with call_id `call_{i}`; `args` may be a str to send malformed JSON."""
    return {"type": "function_call", "id": f"fc_{i}", "call_id": f"call_{i}", "name": name, "arguments": _arguments(args), "status": "completed"}


def output_message(i, text=None, refusal=None):
    """An assistant message output item holding one output_text part, or one refusal part when `refusal` is given."""
    part = {"type": "refusal", "refusal": refusal} if refusal is not None else {"type": "output_text", "text": text or "", "annotations": []}
    return {"type": "message", "id": f"msg_{i}", "role": "assistant", "status": "completed", "content": [part]}


def response_usage(input_tokens=100, output_tokens=20):
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}


def openai_response(output=(), status="completed", incomplete=None, error=None, **extra):
    """A Responses API response object. `incomplete` is the incomplete_details reason (with status='incomplete').

    Pass e.g. usage=response_usage(1000, 50) to override or add top-level fields.
    """
    return {"id": "resp_test", "object": "response", "created_at": 0, "model": "test-model", "status": status,
            "output": list(output), "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "incomplete_details": {"reason": incomplete} if incomplete else None, "error": error, "usage": response_usage(), **extra}


# ------------------------------------------------------------------ the same thing in any of the three formats
_serial = itertools.count(1)


def model_turn(style, text=None, calls=(), cut=False, tokens=(100, 20)):
    """One model turn in the wire format of `style` ('anthropic', 'chat' or 'responses').

    `text` is optional prose before the tool calls and `calls` a list of (name, args). cut=True marks the turn as stopped by
    the output limit (stop_reason max_tokens / finish_reason length / status incomplete). `tokens` is (input, output).
    Call ids are unique across turns, as they are on the real APIs. For 'chat' and 'responses', args may be a str
    to send malformed JSON.
    """
    ids = [next(_serial) for _ in calls]
    if style == "anthropic":
        content = ([{"type": "text", "text": text}] if text else []) + [tool_use(i, n, a) for i, (n, a) in zip(ids, calls)]
        stop = "max_tokens" if cut else ("tool_use" if calls else "end_turn")
        return anthropic_message(content, stop, usage={"input_tokens": tokens[0], "output_tokens": tokens[1]})
    if style == "chat":
        out = openai_completion(text, calls, "length" if cut else None,
                                usage={"prompt_tokens": tokens[0], "completion_tokens": tokens[1], "total_tokens": sum(tokens)})
        for call, i in zip(out["choices"][0]["message"].get("tool_calls", []), ids):
            call["id"] = f"call_{i}"
        return out
    if style == "responses":
        output = ([output_message(next(_serial), text)] if text else []) + [function_call(i, n, a) for i, (n, a) in zip(ids, calls)]
        return openai_response(output, "incomplete" if cut else "completed", "max_output_tokens" if cut else None, usage=response_usage(*tokens))
    raise ValueError(f"unknown API style {style!r}")


def http_error(style, status=500, message="boom"):
    """A reply (status, body) carrying an error in the error format of `style`."""
    if style == "anthropic":
        return status, {"type": "error", "error": {"type": "api_error", "message": message}}
    return status, {"error": {"message": message, "type": "server_error", "param": None, "code": None}}
