"""Offline unit tests for pipeline._classify_agentic_error.

The classifier maps an agentic-loop failure to a user-facing LUCYD [Info]/[Error]
notice. It classifies provider-agnostically on getattr(error, "status_code") — so
it is tested here with both minimal stub exceptions carrying a status_code and real
anthropic exception instances (tests may import anthropic; core code must not).
"""

from __future__ import annotations

import anthropic
import httpx

from pipeline import _classify_agentic_error
from providers import ModelRefusal

_FALLBACK = "LUCYD [Error] - fallback text"


class _StatusError(Exception):
    """Minimal exception carrying a status_code, like an HTTP-based provider error."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


def _anthropic_error(cls: type, status: int) -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code=status, request=request)
    body = {"type": "error", "error": {"type": "e", "message": "x"}}
    return cls(str(body), response=response, body=body)


class TestClassifyAgenticError:
    def test_429_rate_limited_is_info(self):
        msg = _classify_agentic_error(_StatusError(429), _FALLBACK)
        assert msg.startswith("LUCYD [Info] - ")
        assert "rate-limited" in msg

    def test_529_overloaded_is_info(self):
        msg = _classify_agentic_error(_StatusError(529), _FALLBACK)
        assert msg.startswith("LUCYD [Info] - ")
        assert "overloaded" in msg

    def test_5xx_upstream_is_error(self):
        msg = _classify_agentic_error(_StatusError(503), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "upstream" in msg

    def test_500_upstream_is_error(self):
        msg = _classify_agentic_error(_StatusError(500), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")

    def test_401_auth_is_error_needs_operator(self):
        msg = _classify_agentic_error(_StatusError(401), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "operator" in msg

    def test_403_auth_is_error_needs_operator(self):
        msg = _classify_agentic_error(_StatusError(403), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "operator" in msg

    def test_400_bad_request_is_error(self):
        msg = _classify_agentic_error(_StatusError(400), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "couldn't be processed" in msg

    def test_other_4xx_is_error(self):
        # A 413 (or any unlisted 4xx) falls into the generic bad-request branch.
        msg = _classify_agentic_error(_StatusError(413), _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "couldn't be processed" in msg

    def test_unknown_no_status_returns_fallback(self):
        assert _classify_agentic_error(ValueError("boom"), _FALLBACK) == _FALLBACK

    def test_non_int_status_returns_fallback(self):
        class _Weird(Exception):
            status_code = "not-an-int"

        assert _classify_agentic_error(_Weird(), _FALLBACK) == _FALLBACK

    def test_real_anthropic_rate_limit_error_is_info(self):
        err = _anthropic_error(anthropic.RateLimitError, 429)
        msg = _classify_agentic_error(err, _FALLBACK)
        assert msg.startswith("LUCYD [Info] - ")
        assert "rate-limited" in msg

    def test_real_anthropic_internal_server_error_is_error(self):
        err = _anthropic_error(anthropic.InternalServerError, 500)
        msg = _classify_agentic_error(err, _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "upstream" in msg

    def test_real_anthropic_overloaded_error_is_info(self):
        from anthropic._exceptions import OverloadedError

        err = _anthropic_error(OverloadedError, 529)
        msg = _classify_agentic_error(err, _FALLBACK)
        assert msg.startswith("LUCYD [Info] - ")
        assert "overloaded" in msg

    def test_real_anthropic_bad_request_error_is_error(self):
        err = _anthropic_error(anthropic.BadRequestError, 400)
        msg = _classify_agentic_error(err, _FALLBACK)
        assert msg.startswith("LUCYD [Error] - ")
        assert "couldn't be processed" in msg

    def test_model_refusal_says_the_model_declined(self):
        msg = _classify_agentic_error(ModelRefusal("declined on turn 0"), _FALLBACK)
        assert msg.startswith("LUCYD [Info] - ")
        assert "declined" in msg
