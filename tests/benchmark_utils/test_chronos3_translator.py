"""The Chronos-3 translator on the Claude API, against a local transport.

No network access or key is required: the requests of the ``anthropic`` SDK
are answered by a handler in this file.
"""

import json

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")
pytest.importorskip("chronos.chronos3.text")

from chronos.chronos3.text import TranslationError  # noqa: E402

from benchmark_utils.chronos3_translator import AnthropicTranslator  # noqa: E402

TOOL = {"name": "emit", "description": "Emit.", "input_schema": {"type": "object"}}


class Api:
    """Answers a streamed Messages request with one tool call."""

    def __init__(self, stop_reason="tool_use", status=200, name="emit"):
        self.stop_reason, self.status, self.name = stop_reason, status, name
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((dict(request.headers), body))
        if self.status != 200:
            error = {"type": "error", "error": {"type": "api_error", "message": "no"}}
            return httpx2.Response(self.status, json=error)
        message = dict(id="m", type="message", role="assistant", model=body["model"])
        message |= dict(content=[], stop_reason=None, stop_sequence=None)
        message["usage"] = {"input_tokens": 1, "output_tokens": 1}
        block = {"type": "tool_use", "id": "t", "name": self.name, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": '{"per_variate": []}'}
        stop = {"stop_reason": self.stop_reason, "stop_sequence": None}
        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": stop, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ]
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=text
        )


def translator(api, model="claude-opus-5-5", **kwargs):
    client = anthropic.Anthropic(
        api_key="offline-test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(api)),
    )
    return AnthropicTranslator(model, client=client, **kwargs)


def test_request_and_reply():
    api = Api()
    claude = translator(api, effort="low")
    reply = claude._complete(["RULES"], "ITEM", TOOL)
    assert reply == {"per_variate": []}
    assert +claude.usage == {"requests": 1, "input_tokens": 1, "output_tokens": 2}
    headers, body = api.requests[0]
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True
    assert body["messages"] == [{"role": "user", "content": "ITEM"}]
    # The rules are the same for every item of a call: cached.
    assert body["system"] == [
        {"type": "text", "text": "RULES", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["tools"] == [TOOL] and body["tool_choice"] == {"type": "auto"}
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "low"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]


def test_options_left_out():
    api = Api()
    haiku = translator(api, "claude-haiku-5-5", cache_prompt=False)
    haiku._complete(["RULES"], "ITEM", TOOL)
    headers, body = api.requests[0]
    # No server-side fallback on Haiku, no effort unless asked, no cache point.
    assert "fallbacks" not in body and "anthropic-beta" not in headers
    assert "output_config" not in body
    assert body["system"] == [{"type": "text", "text": "RULES"}]


@pytest.mark.parametrize(
    "api",
    [Api(stop_reason="max_tokens"), Api(stop_reason="refusal"), Api(name="other")],
)
def test_no_complete_call_is_asked_again(api):
    with pytest.raises(TranslationError, match="no complete tool call"):
        translator(api)._complete(["RULES"], "ITEM", TOOL)


def test_errors():
    # A server error is one failed attempt; a rejected key is not.
    with pytest.raises(TranslationError):
        translator(Api(status=529))._complete(["RULES"], "ITEM", TOOL)
    with pytest.raises(anthropic.AuthenticationError):
        translator(Api(status=401))._complete(["RULES"], "ITEM", TOOL)
