"""A provider section's keys in turn: a key that cannot pay hands the same call to the next one.

An agent can run on several Anthropic keys in turn: the first key until it
denies, then the next. A provider file's
``pool_key_envs`` names the keys after ``api_key_env``, in order; every call uses
the first key that is not out. A denial for money (Anthropic's documentation: 402
``billing_error``; 429 ``rate_limit_error`` with ``error.details.error_code``
``enforced_spend_limit_reached``, the monthly spend cap, access back at 00:00 UTC on
the 1st; 400 ``invalid_request_error`` for a self-set spend limit, its message naming
when access resumes; a used-up credit balance, whose status the documentation does
not name, by the words "credit balance") marks the key out until the time the
denial names, else the first of next month UTC, in a state file under data_dir, and
the same call goes to the next key. Any other error keeps today's handling.

The SDK runs for real over an httpx mock transport; the denial bodies follow the
documented shapes (status, error.type, details.error_code); their message texts
are made up in the documented form. No network, no key.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest

from agentic import LoopConfig, run_agentic_loop
from metering import MeteringDB
from providers import CostContext, OutOfCredit
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool, KeyState
from tools import ToolRegistry, ToolSpec

_UTC = _dt.timezone.utc

_SPEND_CAP_429 = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": "You have reached your API usage limits: the monthly spend cap. "
        "Access resumes 2027-01-01 at 00:00 UTC.",
        "details": {"error_code": "enforced_spend_limit_reached"},
    },
    "request_id": "req_011CSHoEeqs5C35K2UUqR7Fy",
}
_BILLING_402 = {
    "type": "error",
    "error": {
        "type": "billing_error",
        "message": "Check your payment details.",
        "details": {"error_code": "linked_organization_billing_unavailable"},
    },
    "request_id": "req_011CSHoEeqs5C35K2UUqR7Fz",
}
_SELF_SET_LIMIT_400 = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "The organization reached the spend limit it set; "
        "access resumes 2026-12-15 at 00:00 UTC.",
    },
}
_CREDIT_BALANCE_400 = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "Credit balance too low."},
}
# Not about money: each keeps today's handling and switches nothing.
_RATE_LIMIT_429 = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": "Number of request tokens exceeded.",
    },
}
_OVERLOADED_529 = {
    "type": "error",
    "error": {"type": "overloaded_error", "message": "Overloaded"},
}
_AUTH_401 = {
    "type": "error",
    "error": {"type": "authentication_error", "message": "invalid x-api-key"},
}
_INVALID_400 = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "messages: roles must alternate between user and assistant",
    },
}


def _sse(
    text: str, stop: str = "end_turn", tool: dict[str, Any] | None = None
) -> bytes:
    blocks: list[tuple[str, dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5-2",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ]
    if tool is not None:
        blocks += [
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "tool_use",
                        "id": tool["id"],
                        "name": tool["name"],
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(tool["input"]),
                    },
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ]
    blocks += [
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in blocks).encode()


class _Key:
    """One key's API: answers its scripted replies in order, recording each request."""

    def __init__(self, *replies: tuple[int, Any]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        status, body = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if status == 200:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=body
            )
        return httpx.Response(status, json=body)


def _member(env: str, key: _Key) -> AnthropicProvider:
    p = AnthropicProvider(
        api_key="k",
        model="claude-fable-5-2",
        thinking_mode="disabled",
        provider_name="anthropic",
        key_env=env,
    )
    p.client = anthropic.Anthropic(
        api_key="k",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(key.handler)),
    )
    return p


def _pool(tmp_path: Path, *keys: _Key) -> KeyPool:
    names = ["KEY_A", "KEY_B", "KEY_C"][: len(keys)]
    state = KeyState(tmp_path / "key-pool.json")
    for n in names:
        state.load_signed(n, n)
    return KeyPool("primary", [(n, _member(n, k)) for n, k in zip(names, keys)], state)


async def _ask(pool: KeyPool) -> Any:
    return await pool.complete(
        pool.format_system([{"text": "persona", "tier": "stable"}]),
        pool.format_messages([{"role": "user", "content": "hi"}]),
        [],
    )


def _state(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "key-pool.json").read_text())


class TestTheProviderReadsEachMoneyDenial:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body", "until"),
        [
            (429, _SPEND_CAP_429, _dt.datetime(2027, 1, 1, tzinfo=_UTC)),
            (402, _BILLING_402, None),
            (400, _SELF_SET_LIMIT_400, _dt.datetime(2026, 12, 15, tzinfo=_UTC)),
            (400, _CREDIT_BALANCE_400, None),
        ],
    )
    async def test_a_denial_for_money_is_out_of_credit(self, status, body, until):
        key = _Key((status, body))
        with pytest.raises(OutOfCredit) as denied:
            await _member("KEY_A", key).complete(
                [], [{"role": "user", "content": "hi"}], []
            )
        assert denied.value.until == until

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (429, _RATE_LIMIT_429),
            (529, _OVERLOADED_529),
            (401, _AUTH_401),
            (400, _INVALID_400),
        ],
    )
    async def test_any_other_error_stays_the_apis(self, status, body):
        with pytest.raises(anthropic.APIStatusError):
            await _member("KEY_A", _Key((status, body))).complete(
                [], [{"role": "user", "content": "hi"}], []
            )


class TestThePoolHandsTheCallOn:
    @pytest.mark.asyncio
    async def test_the_same_call_answers_on_the_next_key(self, tmp_path):
        a, b = _Key((429, _SPEND_CAP_429)), _Key((200, _sse("hello")))
        pool = _pool(tmp_path, a, b)

        response = await _ask(pool)

        assert response.text == "hello"
        assert response.key_env == "KEY_B"
        assert len(a.requests) == len(b.requests) == 1
        assert a.requests[0] == b.requests[0]
        assert _state(tmp_path)["KEY_A"]["until"] == "2027-01-01T00:00:00+00:00"

    @pytest.mark.asyncio
    async def test_a_denial_naming_no_time_is_probed_again_a_day_later(self, tmp_path):
        pool = _pool(tmp_path, _Key((402, _BILLING_402)), _Key((200, _sse("hi"))))
        before = _dt.datetime.now(_UTC)
        await _ask(pool)
        until = _dt.datetime.fromisoformat(_state(tmp_path)["KEY_A"]["until"])
        assert (
            _dt.timedelta(days=1) <= until - before < _dt.timedelta(days=1, minutes=1)
        )

    @pytest.mark.asyncio
    async def test_later_calls_go_to_the_next_key_alone(self, tmp_path):
        a, b = _Key((429, _SPEND_CAP_429)), _Key((200, _sse("hi")))
        pool = _pool(tmp_path, a, b)
        await _ask(pool)
        await _ask(pool)
        assert (len(a.requests), len(b.requests)) == (1, 2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (429, _RATE_LIMIT_429),
            (529, _OVERLOADED_529),
            (401, _AUTH_401),
            (400, _INVALID_400),
        ],
    )
    async def test_no_other_error_switches_or_marks(self, tmp_path, status, body):
        a, b = _Key((status, body)), _Key((200, _sse("hi")))
        pool = _pool(tmp_path, a, b)
        with pytest.raises(anthropic.APIStatusError):
            await _ask(pool)
        assert b.requests == []
        assert not (tmp_path / "key-pool.json").exists()

    @pytest.mark.asyncio
    async def test_when_every_key_denies_the_call_fails_and_the_log_says_so(
        self, tmp_path, caplog
    ):
        pool = _pool(tmp_path, _Key((429, _SPEND_CAP_429)), _Key((402, _BILLING_402)))
        with caplog.at_level(logging.ERROR, logger="providers.key_pool"):
            with pytest.raises(OutOfCredit):
                await _ask(pool)
        assert set(_state(tmp_path)) == {"KEY_A", "KEY_B"}
        assert any("every key" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_a_key_out_stays_out_across_a_restart(self, tmp_path):
        await _ask(
            _pool(tmp_path, _Key((429, _SPEND_CAP_429)), _Key((200, _sse("hi"))))
        )
        a, b = _Key((200, _sse("a"))), _Key((200, _sse("b")))
        response = await _ask(_pool(tmp_path, a, b))
        assert (response.text, len(a.requests)) == ("b", 0)

    @pytest.mark.asyncio
    async def test_an_out_key_is_never_tried_on_a_call_even_past_its_time(
        self, tmp_path
    ):
        _write_out(
            tmp_path,
            since="2026-11-20T10:00:00+00:00",
            until="2026-12-01T00:00:00+00:00",
        )
        a, b = _Key((200, _sse("a"))), _Key((200, _sse("b")))
        response = await _ask(_pool(tmp_path, a, b))
        assert (response.text, len(a.requests)) == ("b", 0)


class TestTheProbeBringsAKeyBack:
    """An out key comes back only through its own small call, from the maintenance cron."""

    @pytest.mark.asyncio
    async def test_a_due_key_that_answers_is_in_again(self, tmp_path):
        _write_out(
            tmp_path,
            since="2026-11-20T10:00:00+00:00",
            until="2026-12-01T00:00:00+00:00",
        )
        a, b = _Key((200, _sse("ok"))), _Key((200, _sse("b")))
        pool = _pool(tmp_path, a, b)
        answers = await pool.probe()
        assert [(env, r.key_env) for env, r in answers] == [("KEY_A", "KEY_A")]  # type: ignore[union-attr]
        assert _state(tmp_path) == {}
        response = await _ask(pool)
        assert (response.key_env, len(b.requests)) == ("KEY_A", 0)

    @pytest.mark.asyncio
    async def test_a_key_not_yet_due_is_not_asked(self, tmp_path):
        _write_out(
            tmp_path,
            since="2026-11-20T10:00:00+00:00",
            until="2099-01-01T00:00:00+00:00",
        )
        a = _Key((200, _sse("ok")))
        assert await _pool(tmp_path, a, _Key((200, _sse("b")))).probe() == []
        assert a.requests == []

    @pytest.mark.asyncio
    async def test_a_key_denied_again_keeps_the_day_it_first_went_out(self, tmp_path):
        _write_out(
            tmp_path,
            since="2026-10-03T10:00:00+00:00",
            until="2026-11-01T00:00:00+00:00",
        )
        before = _dt.datetime.now(_UTC)
        (probed,) = await _pool(
            tmp_path, _Key((402, _BILLING_402)), _Key((200, _sse("b")))
        ).probe()
        assert probed[0] == "KEY_A" and str(probed[1]).startswith("OutOfCredit: 402")
        entry = _state(tmp_path)["KEY_A"]
        assert entry["since"] == "2026-10-03T10:00:00+00:00"
        assert _dt.datetime.fromisoformat(entry["until"]) - before >= _dt.timedelta(
            days=1
        )

    @pytest.mark.asyncio
    async def test_another_error_leaves_the_key_out_for_the_next_cron(self, tmp_path):
        _write_out(
            tmp_path,
            since="2026-11-20T10:00:00+00:00",
            until="2026-12-01T00:00:00+00:00",
        )
        (probed,) = await _pool(
            tmp_path, _Key((529, _OVERLOADED_529)), _Key((200, _sse("b")))
        ).probe()
        assert probed[0] == "KEY_A" and isinstance(probed[1], str)
        assert _state(tmp_path)["KEY_A"]["until"] == "2026-12-01T00:00:00+00:00"

    @pytest.mark.asyncio
    async def test_a_key_whose_organization_refuses_the_beta_stays_out(self, tmp_path):
        """The probe is a turn's first call: a key that cannot take it is not brought back."""
        _write_out(
            tmp_path,
            since="2026-11-20T10:00:00+00:00",
            until="2026-12-01T00:00:00+00:00",
        )
        refused = {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "messages.1.clear_at: Extra inputs are not permitted",
            },
        }
        a = _Key((400, refused))
        probed = await _pool(tmp_path, a, _Key((200, _sse("b")))).probe()
        assert probed == [("KEY_A", "BadRequestError")]
        assert len(a.requests) == 1  # raised at once, never sent again
        assert "KEY_A" in _state(tmp_path)


class TestTheSmokeProbesEveryKey:
    """The deploy's smoke: one small call on every key of a pool, in or out, as a turn's first call."""

    @pytest.mark.asyncio
    async def test_every_key_answers_a_request_carrying_a_turn_scoped_message(
        self, tmp_path
    ):
        a, b = _Key((200, _sse("ok"))), _Key((200, _sse("ok")))
        probed = await _pool(tmp_path, a, b).probe(every=True)
        assert [(env, r.key_env) for env, r in probed] == [  # type: ignore[union-attr]
            ("KEY_A", "KEY_A"),
            ("KEY_B", "KEY_B"),
        ]
        for key in (a, b):
            (request,) = key.requests
            # the note, then the second turn's tool re-add
            assert request["messages"][-2]["role"] == "system"
            assert request["messages"][-2]["clear_at"] == "next_user_message"
            assert request["messages"][-1]["content"][0]["type"] == "tool_addition"
            assert request["system"]

    @pytest.mark.asyncio
    async def test_the_daemon_meters_each_answer_and_names_each_key(
        self, tmp_path, pool, minimal_toml_data, monkeypatch
    ):
        from config import Config
        from lucyd import LucydDaemon

        monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
        data = minimal_toml_data
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        daemon = LucydDaemon(Config(data))
        daemon._providers = {
            "primary": _pool(
                tmp_path, _Key((200, _sse("ok"))), _Key((402, _BILLING_402))
            )
        }
        daemon.metering_db = MeteringDB(pool)
        result = await daemon._handle_key_probe()
        assert result["ok"] is False
        assert [(k["key_env"], k["ok"]) for k in result["keys"]] == [
            ("KEY_A", True),
            ("KEY_B", False),
        ]
        assert result["keys"][1]["error"].startswith("OutOfCredit: 402")
        rows = await pool.fetch(
            "SELECT call_type, api_key_env, success FROM metering.costs ORDER BY id"
        )
        assert [tuple(r) for r in rows] == [("key_probe", "KEY_A", True)]


def _write_out(tmp_path: Path, since: str, until: str) -> None:
    (tmp_path / "key-pool.json").write_text(
        json.dumps({"KEY_A": {"since": since, "until": until}})
    )


class TestAToolLoopThroughASwitch:
    """A switch in the middle of a tool loop: every call pairs, nothing is sent twice."""

    @pytest.mark.asyncio
    async def test_the_loop_pairs_and_the_reply_is_written_once(self, tmp_path, pool):
        tool = {"id": "toolu_1", "name": "echo", "input": {"text": "x"}}
        a = _Key(
            (200, _sse("looking", stop="tool_use", tool=tool)), (429, _SPEND_CAP_429)
        )
        b = _Key((200, _sse("done")))
        kp = _pool(tmp_path, a, b)
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="echo",
                description="echo",
                input_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
                function=lambda text="": text,
            ),
            source="test",
        )
        messages: list[Any] = [{"role": "user", "content": "go"}]
        metering = MeteringDB(pool)
        cost = CostContext(
            metering=metering,
            session_id="s-pool",
            model_name="claude-fable-5-2",
            cost_rates=[8.0, 40.0],
            provider_name="anthropic",
        )
        response = await run_agentic_loop(
            kp,
            kp.format_system([{"text": "persona", "tier": "stable"}]),
            messages,
            registry.get_schemas(),
            registry,
            config=LoopConfig(api_retries=0),
            cost=cost,
        )
        assert response.text == "done"
        assert [m["role"] for m in messages] == [
            "user",
            "agent",
            "tool_result",
            "agent",
        ]
        assert [m.get("key_env") for m in messages if m["role"] == "agent"] == [
            "KEY_A",
            "KEY_B",
        ]
        # The denied call went again, unchanged, to the next key.
        assert a.requests[1] == b.requests[0]
        rows = await pool.fetch(
            "SELECT provider, api_key_env FROM metering.costs ORDER BY id"
        )
        assert [(r["provider"], r["api_key_env"]) for r in rows] == [
            ("anthropic", "KEY_A"),
            ("anthropic", "KEY_B"),
        ]


class TestReasoningStaysWithItsKey:
    def test_a_thinking_block_goes_back_only_under_the_key_that_signed_it(self):
        from messages import mark_turn_opener

        signed = {"type": "thinking", "thinking": "t", "signature": "sig"}
        rows: list[Any] = [{"role": "user", "content": "hi"}]
        mark_turn_opener(rows)
        rows.append(
            {
                "role": "agent",
                "model": "claude-fable-5-2",
                "key_env": "KEY_A",
                "text": "ok",
                "content_blocks": [signed, {"type": "text", "text": "ok"}],
            }
        )
        under_a = _member("KEY_A", _Key((200, b""))).format_messages(rows)
        under_b = _member("KEY_B", _Key((200, b""))).format_messages(rows)
        assert under_a[1]["content"][0] == signed
        assert [b["type"] for b in under_b[1]["content"]] == ["text"]


class TestTheDaemonBuildsThePool:
    def test_pool_key_envs_names_the_keys_after_the_first(
        self, minimal_toml_data, tmp_path, monkeypatch
    ):
        from config import Config
        from lucyd import LucydDaemon

        monkeypatch.setenv("TEST_KEY_A", "a")
        monkeypatch.setenv("TEST_KEY_B", "b")
        monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
        data = minimal_toml_data
        data["paths"] = {"data_dir": str(tmp_path / "data")}
        data["models"]["primary"]["api_key_env"] = "TEST_KEY_A"
        data["models"]["primary"]["pool_key_envs"] = ["TEST_KEY_B"]
        daemon = LucydDaemon(Config(data))
        daemon._init_provider()
        assert isinstance(daemon.provider, KeyPool)
        assert daemon.provider.key_envs == ["TEST_KEY_A", "TEST_KEY_B"]

    def test_a_pool_on_a_provider_that_reads_no_money_denial_is_refused(self):
        from providers import create_provider

        with pytest.raises(ValueError, match="pool_key_envs"):
            create_provider(
                {
                    "provider": "openai",
                    "api": "responses",
                    "model": "m",
                    "pool_key_envs": ["B"],
                },
                "k",
            )
