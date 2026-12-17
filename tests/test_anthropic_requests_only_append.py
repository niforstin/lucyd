"""On the Anthropic wire a session's requests only append: the turn's note is a turn-scoped system message.

Anthropic's mid-conversation system page and prefix-checks page: a turn's note
(recall, the held lines, helper reports, files changed since the agent saw them)
and its cues riding as bracketed text on the turn's opening row and leaving it
when the turn ends would force every earlier turn's thinking to be left out and
cache each turn's rows twice. So the row keeps the note as sent
(``turn_note``) and the wire sends it, with the cues, as a turn-scoped system
message (``clear_at: next_user_message``) before each call of the turn; every
later request carries those copies byte for byte, so an earlier turn's agent
rows go back as returned, their thinking included, under the same tools.

The replay class runs synthetic sessions call by call as the loop builds them
(tool loops, the loop's notices after tool results, a re-ask after an empty
answer, a turn that ends on its tool result, an image turn, a turn under other
tools, a compaction) and checks what the API checks: each thinking block sent
back has in front of it exactly what it was returned under (cache markers
aside), no user message follows a system one, a system message follows a
user turn. This is the test-suite form of an offline replay over recorded
sessions.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import random
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest

from messages import Message, mark_turn_opener, tools_fingerprint
from providers import LLMResponse, OutOfCredit, ToolCall, Usage
from providers.anthropic import AnthropicProvider
from providers.key_pool import KeyPool, KeyState

MODEL = "claude-fable-5-2"
BETA = "mid-conversation-system-clear-at-2026-08-21"


def _p() -> AnthropicProvider:
    return AnthropicProvider(
        api_key="k", model=MODEL, cache_control=True, cache_ttl="1h"
    )


def _bare(item: Any) -> Any:
    if isinstance(item, dict):
        return {k: _bare(v) for k, v in item.items() if k != "cache_control"}
    if isinstance(item, list):
        return [_bare(v) for v in item]
    return item


def _key(item: Any) -> str:
    return json.dumps(_bare(item), sort_keys=True)


def _opener(text: str, note: str, tools: str = "T", **extra: Any) -> Message:
    return {
        "role": "user",
        "content": text,
        "turn_note": note,
        "turn_tools": tools,
        **extra,
    }  # type: ignore[typeddict-item, return-value]  # a row as the pipeline keeps it


def _agent(
    n: int, *, text: str = "", calls: tuple[str, ...] = (), second: str = ""
) -> Message:
    """A response as kept; *second* a second text block after the first (Fable writes them)."""
    blocks: list[dict[str, Any]] = [
        {"type": "thinking", "thinking": f"step {n}", "signature": f"sig-{n}"}
    ]
    if text:
        blocks.append({"type": "text", "text": text})
    if second:
        blocks.append({"type": "text", "text": second})
    blocks += [
        {"type": "tool_use", "id": c, "name": "read", "input": {"p": c}} for c in calls
    ]
    row: dict[str, Any] = {"role": "agent", "model": MODEL, "content_blocks": blocks}
    if text:
        row["text"] = "\n".join(t for t in (text, second) if t)
    if calls:
        row["tool_calls"] = [
            {"id": c, "name": "read", "arguments": {"p": c}} for c in calls
        ]
    return row  # type: ignore[return-value]  # an agent row


def _results(*ids: str) -> Message:
    return {
        "role": "tool_result",
        "results": [
            {"tool_call_id": i, "tool_name": "read", "content": "ok"} for i in ids
        ],
    }


def _turn_scoped(m: dict[str, Any]) -> bool:
    return m["role"] == "system" and m.get("clear_at") == "next_user_message"


class TestTheNoteIsATurnScopedSystemMessage:
    def test_the_first_call_ends_on_it_and_the_users_row_carries_only_their_words(self):
        rows: list[Message] = [
            _opener("[ts]\nhello", "recall: a fact", system_cue="[system: voice]")
        ]
        mark_turn_opener(rows)
        request = _p().format_messages(rows, cache_scope="conversation")
        assert request[0]["content"] == [
            {
                "type": "text",
                "text": "[ts]\nhello",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ]
        assert _turn_scoped(request[-1])
        assert "recall: a fact" in request[-1]["content"]
        assert "[system: voice]" in request[-1]["content"]
        assert "cache_control" not in json.dumps(request[-1])

    def test_a_copy_goes_before_each_call_and_earlier_copies_stay_as_sent(self):
        rows: list[Message] = [_opener("[ts]\ncheck two files", "recall: x")]
        mark_turn_opener(rows)
        first = _p().format_messages(rows, cache_scope="conversation")
        rows += [
            _agent(1, calls=("a",)),
            _results("a"),
            {"role": "user", "content": "[system: hint]", "synthetic": True},
        ]
        second = _p().format_messages(rows, cache_scope="conversation")
        assert [_key(m) for m in second[: len(first)]] == [_key(m) for m in first]
        assert [m["role"] for m in second] == [
            "user",
            "system",
            "assistant",
            "user",
            "user",
            "system",
        ]
        assert sum(_turn_scoped(m) for m in second) == 2
        assert _key(second[1]) == _key(second[-1])

    def test_the_cache_mark_sits_on_the_last_message_before_it_at_the_long_ttl(self):
        rows: list[Message] = [_opener("[ts]\ngo", "recall: x")]
        mark_turn_opener(rows)
        rows += [_agent(1, calls=("a",)), _results("a")]
        request = _p().format_messages(rows, cache_scope="conversation")
        assert request[-2]["content"][-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }
        assert json.dumps(request).count("cache_control") == 1

    def test_a_turn_without_note_or_cue_says_so(self):
        """Every pipeline turn carries one: the deploy's smoke proves the beta."""
        rows: list[Message] = [_opener("[ts]\ngo", "")]
        mark_turn_opener(rows)
        request = _p().format_messages(rows)
        assert _turn_scoped(request[-1])
        assert request[-1]["content"].endswith("none.")


class TestEarlierTurnsGoBackAsReturned:
    def _two_turns(self, tools: str = "T", **first: Any) -> list[Message]:
        rows: list[Message] = [
            _opener("[ts]\none", "n1", **first),
            _agent(1, calls=("a",)),
            _results("a"),
            _agent(2, text="done"),
            _opener("[ts]\ntwo", "n2", tools),
        ]
        mark_turn_opener(rows)
        return rows

    def test_an_earlier_turns_thinking_is_sent(self):
        request = _p().format_messages(self._two_turns(), cache_scope="conversation")
        assert "sig-1" in json.dumps(request) and "sig-2" in json.dumps(request)

    def test_not_under_other_tools(self):
        request = _p().format_messages(self._two_turns("D"), cache_scope="conversation")
        assert "sig-1" not in json.dumps(request)

    def test_not_after_an_image_turn(self):
        request = _p().format_messages(
            self._two_turns(turn_images=True), cache_scope="conversation"
        )
        assert "sig-1" not in json.dumps(request)

    def test_not_across_a_compaction_that_kept_the_turn_fields(self):
        """A compaction by an image before this form (a rollback) keeps the turn's
        fields on the rows it keeps, behind its summary: those rows' thinking had
        another history in front of it, so it stays out after the deploy back."""
        rows: list[Message] = [
            {
                "role": "user",
                "content": "[summary]",
                "synthetic": True,
                "compaction": True,
            },
            {
                "role": "user",
                "content": "[compacted]",
                "synthetic": True,
                "compaction": True,
            },
            _opener("[ts]\none", "n1", turn_compaction=0),
            _agent(1, text="done"),
            _opener("[ts]\ntwo", "n2", turn_compaction=1),
        ]
        mark_turn_opener(rows)
        request = _p().format_messages(rows, cache_scope="conversation")
        assert "sig-1" not in json.dumps(request)
        rows[-1]["turn_compaction"] = 0  # type: ignore[typeddict-unknown-key]
        assert "sig-1" in json.dumps(_p().format_messages(rows))

    def test_a_turn_before_this_form_is_rebuilt_with_its_cues_in_the_users_row(self):
        rows: list[Message] = [
            {"role": "user", "content": "[ts]\nold", "system_cue": "[system: cue]"},
            _agent(1, text="hi"),
            _opener("[ts]\nnew", "n"),
        ]
        mark_turn_opener(rows)
        request = _p().format_messages(rows)
        assert request[0]["content"][0]["text"] == "[ts]\nold\n[system: cue]"
        assert "sig-1" not in json.dumps(request)


def _session(seed: int) -> list[list[tuple[str, Any]]]:
    """A synthetic session: per turn, the steps the loop takes."""
    rnd = random.Random(seed)
    turns: list[list[tuple[str, Any]]] = []
    for t in range(14):
        steps: list[tuple[str, Any]] = []
        kind = rnd.choice(
            [
                "plain",
                "loop",
                "loop",
                "hint",
                "nudge",
                "ends",
                "image",
                "tools",
                "compact",
            ]
        )
        steps.append(
            (
                "open",
                {
                    "note": f"note {t} " + "x" * rnd.randint(0, 3),
                    "cue": rnd.random() < 0.3,
                    "images": kind == "image",
                    "tools": "D" if kind == "tools" else "T",
                    "changes": rnd.random() < 0.2,
                },
            )
        )
        if kind == "compact":
            steps.insert(0, ("compact", None))
        calls = rnd.randint(0, 3) if kind != "plain" else 0
        for c in range(calls):
            steps.append(("call", ("tools", c)))
            if kind == "hint" or (kind == "nudge" and c == calls - 1):
                steps.append(("hint", "notice"))
        if kind == "nudge":
            steps.append(("empty", None))
            steps.append(("hint", "re-ask"))
        if kind != "ends" or calls == 0:
            steps.append(("call", ("final", 0)))
        turns.append(steps)
    return turns


class _Member(AnthropicProvider):
    """A key pool's member in the replay: it answers what the replay hands it, or is denied for money at the call it is told."""

    def __init__(
        self, env: str, answer: list[LLMResponse], received: list[list[dict[str, Any]]]
    ) -> None:
        super().__init__(
            api_key="k", model=MODEL, cache_control=True, cache_ttl="1h", key_env=env
        )
        self.answer = answer
        self.received = received
        self.deny = False
        self.denied = 0

    async def complete(
        self, system: Any, messages: Any, tools: Any, **kw: Any
    ) -> LLMResponse:
        self.received.append(json.loads(json.dumps(messages)))
        if self.deny:
            self.deny = False
            self.denied += 1
            raise OutOfCredit("402 billing_error", None)
        return self.answer.pop()


def _response(row: Message) -> LLMResponse:
    """The response an agent row of the replay stands for."""
    return LLMResponse(
        text=row.get("text"),  # type: ignore[union-attr]
        tool_calls=[
            ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
            for c in row.get("tool_calls", [])  # type: ignore[union-attr]
        ],
        stop_reason="end_turn",
        usage=Usage(),
        model=MODEL,
        _content_blocks=row["content_blocks"],  # type: ignore[typeddict-item]
    )


class TestARecordedShapeReplaysWithoutAChangedPrefix:
    """The offline replay's checks, call by call, on synthetic sessions."""

    @pytest.mark.parametrize("pooled", [False, True])
    @pytest.mark.parametrize("seed", range(12))
    def test_every_block_sent_back_keeps_its_prefix(
        self, seed: int, pooled: bool, tmp_path: Path
    ):
        """*pooled*: the calls go through a pool of keys A and B, its order by the
        turn: A answers; A is out and B answers the turn; A is back, is denied at
        the turn's first call and B answers it; A is back and is denied at the
        turn's second call. Every request a key receives is checked."""
        p = _p()
        answer: list[LLMResponse] = []
        received: list[list[dict[str, Any]]] = []
        state = KeyState(tmp_path / "key-pool.json")
        for env in ("A", "B"):
            state.load_signed(env, env)
        a = _Member("A", answer, received)
        pool = KeyPool(
            "primary", [("A", a), ("B", _Member("B", answer, received))], state
        )
        now = _dt.datetime.now(_dt.timezone.utc)
        rows: list[Message] = []
        made: dict[str, str] = {}
        n = 0
        sent = 0
        turn = 0
        deny_at: int | None = None
        call_of_turn = 0
        compactions = 0
        for steps in _session(seed):
            for step, arg in steps:
                if step == "compact":
                    kept = rows[len(rows) // 2 :]
                    while kept and kept[0]["role"] != "user":
                        kept = kept[1:]
                    for r in kept:
                        for k in (
                            "turn_note",
                            "turn_tools",
                            "turn_images",
                            "turn_changes",
                            "turn_compaction",
                        ):
                            r.pop(k, None)  # type: ignore[misc]  # as compact_session does
                    compactions += 1
                    rows[:] = [
                        {
                            "role": "user",
                            "content": "[summary]",
                            "synthetic": True,
                            "compaction": True,
                        },
                        {
                            "role": "user",
                            "content": "[compacted]",
                            "synthetic": True,
                            "compaction": True,
                        },
                        *kept,
                    ]
                    continue
                if step == "open":
                    for r in rows:
                        r.pop("_image_blocks", None)  # type: ignore[misc]  # images leave the row
                    extra: dict[str, Any] = {"turn_compaction": compactions}
                    if arg["cue"]:
                        extra["system_cue"] = "[system: a cue]"
                    if arg["images"]:
                        extra["turn_images"] = True
                        extra["_image_blocks"] = [
                            {"type": "image", "media_type": "image/png", "data": "AA"}
                        ]
                    if arg["changes"]:
                        extra["turn_changes"] = "Changed: MEMORY.md:\n+ a line"
                    rows.append(
                        _opener(f"[ts]\nturn {n}", arg["note"], arg["tools"], **extra)
                    )
                    mark_turn_opener(rows)
                    turn += 1
                    call_of_turn = 0
                    mode = (turn + seed) % 4
                    if mode == 1:
                        state.mark_out("A", now + _dt.timedelta(days=1), now)
                    else:
                        state.mark_in("A")
                    deny_at = {2: 0, 3: 1}.get(mode)
                    continue
                if step == "hint":
                    # Behind tool results the loop's hint is a notice; the
                    # re-ask after an empty answer is a plain row.
                    hint: dict[str, Any] = {
                        "role": "user",
                        "content": f"[system: a {arg}]",
                        "synthetic": True,
                    }
                    if arg == "notice":
                        hint["notice"] = True
                    rows.append(hint)  # type: ignore[arg-type]  # a row as the loop writes it
                    continue
                kind, _ = arg if step == "call" else ("empty", 0)
                if kind != "empty":
                    n += 1
                    call = f"c{n}"
                    row = (
                        _agent(n, calls=(call,), text="looking" if n % 3 == 0 else "")
                        if kind == "tools"
                        else _agent(n, text="reply", second="and more" if n % 2 else "")
                    )
                else:
                    row = {"role": "agent", "model": MODEL, "content_blocks": []}  # type: ignore[assignment]
                first = len(received)
                if pooled:
                    request = pool.format_messages(rows, cache_scope="conversation")
                    a.deny = deny_at == call_of_turn
                    answer.append(_response(row))
                    response = asyncio.run(pool.complete([], request, []))
                    row = response.to_internal_message(MODEL)
                else:
                    request = p.format_messages(rows, cache_scope="conversation")
                    received.append(request)
                call_of_turn += 1
                for got in received[first:]:
                    self._check(got)
                    for i, m in enumerate(got):
                        for j, b in enumerate(
                            m["content"] if isinstance(m["content"], list) else []
                        ):
                            if b.get("type") == "thinking":
                                sent += 1
                                prefix = "|".join(
                                    [_key(x) for x in got[:i]]
                                    + [_key(x) for x in m["content"][:j]]
                                )
                                assert made[b["signature"]] == prefix, (
                                    f"seed {seed}: {b['signature']} moved"
                                )
                if kind == "empty":
                    continue  # an empty answer is never appended
                answered = received[-1]
                for j, b in enumerate(row["content_blocks"]):  # type: ignore[typeddict-item]
                    if b.get("type") == "thinking":
                        made[b["signature"]] = "|".join(
                            [_key(x) for x in answered]
                            + [_key(x) for x in row["content_blocks"][:j]]
                        )  # type: ignore[typeddict-item]
                rows.append(row)
                if kind == "tools":
                    rows.append(_results(call))
        assert sent > 0
        assert not pooled or a.denied > 0

    @staticmethod
    def _check(request: list[dict[str, Any]]) -> None:
        assert request[0]["role"] != "system"
        for prev, m in zip(request, request[1:]):
            if prev["role"] == "system":
                assert m["role"] != "user", "a user message right after a system one"
            if m["role"] == "system" and prev["role"] == "assistant":
                raise AssertionError("a system message right after an assistant turn")


def _client(
    answers: list[httpx.Response], seen: list[httpx.Request]
) -> anthropic.Anthropic:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answers.pop(0)

    return anthropic.Anthropic(
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )


_OK = {
    "id": "m",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _ok() -> httpx.Response:
    return httpx.Response(200, json=_OK)


_REFUSED = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "messages.3.clear_at: Extra inputs are not permitted",
    },
}


class TestTheBetaFailsLoudly:
    def _rows(self) -> list[Message]:
        rows: list[Message] = [
            _opener("[ts]\none", "n1"),
            _agent(1, text="done"),
            _opener("[ts]\ntwo", "n2"),
        ]
        mark_turn_opener(rows)
        return rows

    def test_a_request_with_a_turn_scoped_message_asks_for_its_beta(self):
        p = _p()
        seen: list[httpx.Request] = []
        p.client = _client([httpx.Response(200, json=_OK)], seen)
        asyncio.run(p.complete([], p.format_messages(self._rows()), [], max_tokens=0))
        assert BETA in seen[0].headers["anthropic-beta"].split(",")

    def test_a_request_without_one_asks_for_none(self):
        p = _p()
        seen: list[httpx.Request] = []
        p.client = _client([httpx.Response(200, json=_OK)], seen)
        asyncio.run(
            p.complete([], [{"role": "user", "content": "hi"}], [], max_tokens=0)
        )
        assert BETA not in seen[0].headers.get("anthropic-beta", "")

    @staticmethod
    def _refusal(message: str) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
            },
        )

    def _send(
        self, answers: list[httpx.Response]
    ) -> tuple[AnthropicProvider, list[dict[str, Any]], BaseException | None]:
        """Send one call through *answers*: each request's betas and whether it carried clear_at, and what the call raised."""
        p = _p()
        seen: list[httpx.Request] = []
        p.client = _client(answers, seen)
        raised: BaseException | None = None
        try:
            asyncio.run(
                p.complete([], p.format_messages(self._rows()), [], max_tokens=0)
            )
        except anthropic.BadRequestError as e:
            raised = e
        return (
            p,
            [
                {
                    "betas": r.headers.get("anthropic-beta", "").split(","),
                    "clear_at": '"clear_at"' in r.content.decode(),
                }
                for r in seen
            ],
            raised,
        )

    @pytest.mark.parametrize(
        "message",
        [
            "messages.3.clear_at: Extra inputs are not permitted",
            f"unknown beta {BETA}",
        ],
    )
    def test_a_refused_clear_at_is_raised_at_once_with_one_error_line(
        self, message: str, caplog: pytest.LogCaptureFixture
    ):
        p, sent, raised = self._send([self._refusal(message), _ok()])
        assert isinstance(raised, anthropic.BadRequestError)
        assert len(sent) == 1
        lines = [r for r in caplog.records if "turn-scoped" in r.getMessage()]
        assert [r.levelname for r in lines] == ["ERROR"]
        assert BETA in lines[0].getMessage()
        assert p._betas == [
            "cache-diagnosis-2026-04-07",
            "thinking-binding-controls-2026-08-01",
        ]

    def test_a_refused_diagnostic_beta_alone_keeps_the_turn_scoped_message(self):
        p, sent, raised = self._send(
            [self._refusal("unknown beta cache-diagnosis-2026-04-07"), _ok()]
        )
        assert raised is None and len(sent) == 2
        assert sent[1]["clear_at"] and BETA in sent[1]["betas"]
        assert "cache-diagnosis-2026-04-07" not in sent[1]["betas"]

    def test_a_refused_clear_at_after_the_diagnostics_retry_is_raised(self):
        p, sent, raised = self._send(
            [
                self._refusal("bad"),
                self._refusal("messages.3.clear_at: Extra inputs are not permitted"),
                _ok(),
            ]
        )
        assert isinstance(raised, anthropic.BadRequestError)
        assert len(sent) == 2 and all(s["clear_at"] for s in sent)
        assert "cache-diagnosis-2026-04-07" in p._betas  # never switched off by it

    def test_a_diagnostic_refused_by_name_stays_off_with_its_warning_whatever_follows(
        self, caplog: pytest.LogCaptureFixture
    ):
        p, sent, raised = self._send(
            [
                self._refusal("unknown beta cache-diagnosis-2026-04-07"),
                self._refusal("messages.3.clear_at: Extra inputs are not permitted"),
            ]
        )
        assert isinstance(raised, anthropic.BadRequestError) and len(sent) == 2
        assert "cache-diagnosis-2026-04-07" not in p._betas
        assert [
            r.levelname for r in caplog.records if "refused the beta" in r.getMessage()
        ] == ["WARNING"]

    def test_any_other_400_is_the_apis_after_one_try_without_the_diagnostics(self):
        p, sent, raised = self._send([self._refusal("bad")] * 3)
        assert isinstance(raised, anthropic.BadRequestError)
        assert len(sent) == 2 and all(s["clear_at"] for s in sent)
        assert "cache-diagnosis-2026-04-07" in p._betas


def test_the_tools_fingerprint_moves_with_any_schema_change():
    a = [{"name": "read", "description": "Read a file.", "input_schema": {}}]
    b = [{"name": "read", "description": "Read one file.", "input_schema": {}}]
    assert tools_fingerprint(a) == tools_fingerprint([dict(a[0])])
    assert tools_fingerprint(a) != tools_fingerprint(b)


class TestAKeySwitchInATurn:
    """A pool's key B answered an earlier turn; in this turn key A is denied after a call and B goes on."""

    @staticmethod
    def _pk(env: str) -> AnthropicProvider:
        return AnthropicProvider(
            api_key="k", model=MODEL, cache_control=True, cache_ttl="1h", key_env=env
        )

    def test_the_next_keys_blocks_keep_their_prefix(self):
        from providers.key_pool import _signed_by

        made: dict[str, str] = {}
        own_b: dict[str, None] = {}

        def sign(request: list[dict[str, Any]], row: Message) -> None:
            blocks = row["content_blocks"]  # type: ignore[typeddict-item]
            for j, b in enumerate(blocks):
                if b.get("type") == "thinking":
                    made[b["signature"]] = "|".join(
                        [_key(x) for x in request] + [_key(x) for x in blocks[:j]]
                    )

        def check(request: list[dict[str, Any]]) -> None:
            for i, m in enumerate(request):
                for j, b in enumerate(
                    m["content"] if isinstance(m["content"], list) else []
                ):
                    if b.get("type") == "thinking":
                        prefix = "|".join(
                            [_key(x) for x in request[:i]]
                            + [_key(x) for x in m["content"][:j]]
                        )
                        assert made[b["signature"]] == prefix, f"{b['signature']} moved"

        rows: list[Message] = [_opener("[ts]\none", "n1")]
        mark_turn_opener(rows)
        req = self._pk("B").format_messages(rows)
        b1 = {**_agent(1, text="done"), "key_env": "B"}
        sign(req, b1)  # type: ignore[arg-type]
        own_b["sig-1"] = None
        rows.append(b1)  # type: ignore[arg-type]
        rows.append(_opener("[ts]\ntwo", "n2"))
        mark_turn_opener(rows)
        req = self._pk("A").format_messages(rows)
        check(req)
        a2 = {**_agent(2, calls=("a",)), "key_env": "A"}
        sign(req, a2)  # type: ignore[arg-type]
        rows += [a2, _results("a")]  # type: ignore[list-item]
        # A is denied on its next call: the pool sends A's request to B with only B's blocks
        req = _signed_by(self._pk("A").format_messages(rows), own_b)
        check(req)
        b3 = {**_agent(3, calls=("b",)), "key_env": "B"}
        sign(req, b3)  # type: ignore[arg-type]
        own_b["sig-3"] = None
        rows += [b3, _results("b")]  # type: ignore[list-item]
        # A is out: B formats the rest of the turn and the next turn
        check(self._pk("B").format_messages(rows))
        rows += [
            {**_agent(4, text="done"), "key_env": "B"},
            _opener("[ts]\nthree", "n3"),
        ]  # type: ignore[list-item]
        mark_turn_opener(rows)
        sign(self._pk("B").format_messages(rows[:-2]), rows[-2])
        check(self._pk("B").format_messages(rows))
