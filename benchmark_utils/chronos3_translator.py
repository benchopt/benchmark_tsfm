"""A Chronos-3 text ``Translator`` on the Claude API, with an Anthropic key.

A Chronos-3 text checkpoint reads statements in fixed sentence forms, which a
``Translator`` (an LLM) writes from plain text. ``chronos-forecasting`` ships
one on Amazon Bedrock, which needs AWS credentials; this one makes the same
request on the Claude API through the ``anthropic`` SDK
(``pip install anthropic``), with the credentials it finds in the environment
(``ANTHROPIC_API_KEY``, or an ``ant auth login`` profile). Each translated
item is one billed request.
"""

import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from chronos.chronos3.text import TranslationError, Translator

# The model upstream evaluated its translations with (as the Bedrock profile
# "us.anthropic.claude-opus-5-5"); "claude-haiku-5-5" is its cheaper one.
DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicTranslator(Translator):
    """``Translator`` with a Claude model on the Claude API.

    Parameters
    ----------
    model
        Claude API model id.
    client
        An ``anthropic.Anthropic`` client, by default one with the credentials
        of the environment.
    max_tokens
        Most output tokens of a call, reasoning included.
    effort
        ``output_config.effort`` (``"low"`` to ``"max"``); None leaves the
        default of the model.
    fallbacks
        Server-side fallback when the model declines a request for safety
        reasons: ``"default"`` lets the API route it to another model, None
        sends none. ``"auto"`` asks for it on the models that support it.
    cache_prompt
        Whether to cache the system prompt, the same for every item of a call.
    **kwargs
        Passed to ``Translator``.

    Attributes
    ----------
    usage : collections.Counter
        The tokens of all calls so far, by the fields of the API's ``usage``
        (``input_tokens``, ``output_tokens``, ``cache_creation_input_tokens``,
        ``cache_read_input_tokens``), and their number as ``requests``.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: Any = None,
        max_tokens: int = 64_000,
        effort: str | None = None,
        fallbacks: str | None = "auto",
        cache_prompt: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ImportError(
                    "AnthropicTranslator needs anthropic: pip install anthropic"
                ) from e
            client = anthropic.Anthropic()
        if fallbacks == "auto":
            # Claude Haiku has no server-side fallback.
            fallbacks = None if "haiku" in model else "default"
        self.model = model
        self.client = client
        self.max_tokens = max_tokens
        self.effort = effort
        self.fallbacks = fallbacks
        self.cache_prompt = cache_prompt
        self.usage: Counter = Counter()
        self._usage_lock = threading.Lock()

    def _request(self, system: Sequence[str], user: str, tool: Mapping[str, Any]):
        cache = {"cache_control": {"type": "ephemeral"}} if self.cache_prompt else {}
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": part, **cache} for part in system],
            "messages": [{"role": "user", "content": user}],
            # Not forced, so that the model can think before it calls the tool.
            # Its input is small: it is left buffered, and so validated by the API.
            "tools": [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "input_schema": tool["input_schema"],
                }
            ],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "adaptive"},
        }
        if self.effort is not None:
            request["output_config"] = {"effort": self.effort}
        if self.fallbacks is not None:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = self.fallbacks
        return request

    def _complete(
        self, system: Sequence[str], user: str, tool: Mapping[str, Any]
    ) -> dict[str, Any]:
        import anthropic

        request = self._request(system, user, tool)
        # The fallback is a beta parameter. Streamed: max_tokens is large.
        messages = (
            self.client.messages
            if self.fallbacks is None
            else self.client.beta.messages
        )
        try:
            with messages.stream(**request) as stream:
                response = stream.get_final_message()
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as e:
            # Transient, after the retries of the SDK: the item is asked again.
            raise TranslationError(str(e)) from e
        except anthropic.APIStatusError as e:
            if e.status_code >= 500:
                raise TranslationError(str(e)) from e
            raise  # a bad request, key or model: not a matter of asking again
        with self._usage_lock:  # items are translated in parallel
            self.usage["requests"] += 1
            for field in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ):
                self.usage[field] += getattr(response.usage, field, None) or 0
        calls = [
            block.input
            for block in response.content
            if block.type == "tool_use" and block.name == tool["name"]
        ]
        # A reply cut at max_tokens or declined may hold part of a call.
        if response.stop_reason in ("tool_use", "end_turn") and calls:
            return calls[0]
        raise TranslationError(
            f"no complete tool call, stop reason {response.stop_reason!r}"
        )
