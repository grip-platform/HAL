"""HAL#1031: a pinned call makes one billed attempt.

A read timeout comes after the request was sent, so the provider may already
have processed the prompt and billed the attempt. Before this fix the
OpenAI-compatible provider retried it up to three times inside one call and
reported only the last attempt's usage, so a caller's cost brake (GRIP's
lib/connect_meter.py) under-counted. Inside one_billed_attempt() a read timeout
ends the call; a failure while the request is sent is still retried, because
nothing reached the provider. Both pinned dispatchers, LimitSentinel.dispatch
and RAILLMSentinel.dispatch_with_history, run their provider call inside it.

Mutations, each turning a test here RED: drop the read-timeout branch in
_request; treat a send failure as a read timeout; keep the setting in a module
global instead of a context variable; drop the ``with`` in either dispatcher.
"""
import io
import socket
import sys
import threading
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from lib.hal.providers import openai_compat as oc  # noqa: E402
from lib.hal.providers.openai_compat import (  # noqa: E402
    OpenAICompatError,
    OpenAICompatProvider,
    one_billed_attempt,
)
from lib.hal.types import ChatResponse, TokenUsage  # noqa: E402

_ADDRESS = "deepseek/deepseek-v4-pro"
_REPLY = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 1}, "model": "deepseek-v4-pro"}


def _provider(outcomes):
    """A provider whose HTTP requests return or raise OUTCOMES in turn.

    Returns the provider and the list of requests it sent."""
    sent = []

    def one_request(method, url, body):
        sent.append(url)
        outcome = outcomes[len(sent) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return dict(outcome)

    provider = OpenAICompatProvider(name="deepseek", base_url="http://x", api_key="k",
                                    max_retries=3)
    provider._do_request = one_request
    return provider, sent


@pytest.fixture(autouse=True)
def _no_backoff_sleep():
    with patch.object(oc.time, "sleep"):
        yield


def test_a_read_timeout_inside_the_block_is_not_retried():
    provider, sent = _provider([TimeoutError("timed out"), _REPLY])
    with one_billed_attempt(), pytest.raises(OpenAICompatError, match="HAL#1031"):
        provider.chat("hi", model="deepseek-v4-pro")
    assert len(sent) == 1


def test_a_socket_timeout_inside_the_block_is_not_retried():
    """socket.timeout is TimeoutError since Python 3.10; both spellings end the call."""
    provider, sent = _provider([socket.timeout("timed out"), _REPLY])
    with one_billed_attempt(), pytest.raises(OpenAICompatError, match="HAL#1031"):
        provider.chat("hi", model="deepseek-v4-pro")
    assert len(sent) == 1


def test_a_send_failure_inside_the_block_is_still_retried():
    """urllib wraps a failure while it sends the request in URLError. Nothing
    reached the provider, so even a pinned call retries it."""
    provider, sent = _provider([urllib.error.URLError(socket.timeout("connect timed out")),
                                _REPLY])
    with one_billed_attempt():
        assert provider.chat("hi", model="deepseek-v4-pro").text == "ok"
    assert len(sent) == 2


def test_a_429_inside_the_block_is_still_retried():
    """A 429 is refused before any generation, so even a pinned call retries
    it, as the one_billed_attempt() docstring says (AGORA on HAL#1033)."""
    rate_limited = urllib.error.HTTPError(
        "http://x/chat/completions", 429, "Too Many Requests", {},
        io.BytesIO(b'{"error": {"code": "rate_limit_exceeded", "type": "requests"}}'))
    provider, sent = _provider([rate_limited, _REPLY])
    with one_billed_attempt():
        assert provider.chat("hi", model="deepseek-v4-pro").text == "ok"
    assert len(sent) == 2


def test_a_read_timeout_outside_the_block_is_still_retried():
    """An unpinned call keeps its retries: the next attempt answers."""
    provider, sent = _provider([TimeoutError("timed out"), _REPLY])
    assert provider.chat("hi", model="deepseek-v4-pro").text == "ok"
    assert len(sent) == 2


def test_an_inactive_block_changes_nothing():
    provider, sent = _provider([TimeoutError("timed out"), _REPLY])
    with one_billed_attempt(False):
        assert provider.chat("hi", model="deepseek-v4-pro").text == "ok"
    assert len(sent) == 2


def test_the_setting_ends_with_the_block_even_after_an_error():
    with pytest.raises(RuntimeError), one_billed_attempt():
        raise RuntimeError("the call failed")
    assert oc._RETRY_READ_TIMEOUT.get() is True


def test_a_pinned_call_does_not_reach_a_concurrent_unpinned_one():
    """The HAL server answers each request on its own thread, so one pinned
    call must not switch off the retries of another caller's call."""
    inside, finished = threading.Event(), threading.Event()
    seen = {}

    def pinned():
        with one_billed_attempt():
            inside.set()
            finished.wait(5)

    def unpinned():
        inside.wait(5)
        seen["retries a read timeout"] = oc._RETRY_READ_TIMEOUT.get()
        finished.set()

    threads = [threading.Thread(target=pinned), threading.Thread(target=unpinned)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert seen == {"retries a read timeout": True}


class _Probe:
    """A provider that records, when it is called, whether a read timeout
    would be retried."""

    def __init__(self):
        self.retries_read_timeout = []

    def chat(self, prompt, *, model, **kwargs):
        self.retries_read_timeout.append(oc._RETRY_READ_TIMEOUT.get())
        return ChatResponse(text="ok", model=model, provider="deepseek",
                            usage=TokenUsage(prompt_tokens=1, completion_tokens=1))


def _registry(provider):
    registry = MagicMock()
    registry.get.return_value = provider
    registry.routing.fallback_chain = []
    registry.list_providers.return_value = []
    return registry


@pytest.fixture
def no_state_file():
    """The Sentinel reads and writes HAL_HOME/state/hal/limits.json; a test touches neither."""
    from lib.hal.sentinel import LimitSentinel
    with patch.object(LimitSentinel, "_load_state"), patch.object(LimitSentinel, "_save_state"):
        yield


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
def test_the_sentinel_runs_a_pinned_call_as_one_billed_attempt(pinned, no_state_file):
    from lib.hal.sentinel import LimitSentinel
    probe = _Probe()
    LimitSentinel(_registry(probe)).dispatch(_ADDRESS, "hi", no_failover=pinned)
    assert probe.retries_read_timeout == [not pinned]


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
def test_raillm_runs_a_pinned_call_as_one_billed_attempt(pinned, no_state_file):
    from lib.hal.raillm import RAILLMSentinel
    probe = _Probe()
    RAILLMSentinel(_registry(probe)).dispatch_with_history(_ADDRESS, "hi", no_failover=pinned)
    assert probe.retries_read_timeout == [not pinned]


def test_a_pinned_raillm_call_sends_one_request_when_the_reply_times_out(no_state_file):
    """End to end through the dispatcher /api/infer uses for a text prompt:
    the provider's second attempt would answer, and a pinned call never sends it."""
    from lib.hal.raillm import RAILLMExhausted, RAILLMSentinel
    provider, sent = _provider([TimeoutError("timed out"), _REPLY])
    with pytest.raises(RAILLMExhausted, match="HAL#1031"):
        RAILLMSentinel(_registry(provider)).dispatch_with_history(_ADDRESS, "hi",
                                                                   no_failover=True)
    assert len(sent) == 1
