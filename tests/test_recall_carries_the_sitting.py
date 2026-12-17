"""Per-turn recall ranks facts by the user's message and the one before it in the same conversation.

In a sitting on one subject the facts on it would come and go with each
message's wording: an answer that names no word of the subject leaves the facts
holding it under the relevance floor, and the agent loses the subject mid
conversation. Ranking by the message before as well keeps the subject's facts
in view while the conversation lasts.
"""

import datetime as _dt
from types import SimpleNamespace
from typing import Any, cast

import pytest

from memory import recall
from pipeline import _SITTING_GAP, MessagePipeline, _MessageState
from session import Session
from tests.test_structured_recall import FakeConfig, FakeEmbedder, _seed_fact

SUBJECT = [1.0, 0.0, 0.0]
WORDING = [0.0, 0.0, 1.0]
# The user's answer: cosine 0.3 to the subject (under the 0.35 floor), 0.954 to
# whatever its wording resembles.
DRIFTED = [0.3, 0.0, 0.954]

_EARLIER = "the subject the user talked about"
_NOW = "the user's answer to the advice, in other words"
_AT = _dt.datetime(2026, 3, 6, 21, 52, 51, tzinfo=_dt.timezone.utc)


def _user_says(text: str, at: _dt.datetime) -> dict[str, Any]:
    return {
        "role": "user",
        "content": f"[Fri, 6. Mar 2026 - 22:50 CET]\n[voice message, saved: /tmp/x.oga]: {text}",
        "_created_at": at,
    }


def _agent_replies(at: _dt.datetime) -> dict[str, Any]:
    return {"role": "agent", "content": "the agent's reply", "_created_at": at}


def _pipeline(pool: Any, embedder: FakeEmbedder) -> MessagePipeline:
    config = SimpleNamespace(
        consolidation_enabled=True,
        recall_max_dynamic_tokens=0,
        recall_max_facts=FakeConfig.recall_max_facts,
        recall_max_episodes=FakeConfig.recall_max_episodes,
        workspace=FakeConfig.workspace,
    )
    return cast(
        MessagePipeline,
        SimpleNamespace(_config=config, _memory_interface=embedder, _pool=pool),
    )


def _ctx(messages: list[dict[str, Any]], *, diary: bool = False) -> _MessageState:
    ctx = _MessageState(
        text=messages[-1]["content"],
        sender="nicolas",
        talker="user",
        trace_id="tracetrace",
        session_key="user:nicolas",
        force_compact=diary,
    )
    ctx.session = cast(Session, SimpleNamespace(id="s", messages=messages))
    return ctx


class TestTheSittingCarriesItsSubject:
    @pytest.mark.asyncio
    async def test_a_fact_the_users_last_message_was_about_is_recalled_when_the_next_words_drift(
        self, pool: Any
    ) -> None:
        subject = await _seed_fact(
            pool, "nicolas", "the_subject", "what the user said", SUBJECT
        )
        wording = await _seed_fact(pool, "nicolas", "unrelated", "an old fact", WORDING)
        embedder = FakeEmbedder({_EARLIER: SUBJECT, _NOW: DRIFTED})
        messages = [
            _user_says(_EARLIER, _AT - _dt.timedelta(minutes=2, seconds=41)),
            _agent_replies(_AT - _dt.timedelta(minutes=2)),
            _user_says(_NOW, _AT),
        ]

        text = await MessagePipeline._build_recall(
            _pipeline(pool, embedder), _ctx(messages)
        )

        assert f"[#{subject}, " in text
        assert f"[#{wording}, " in text

    @pytest.mark.asyncio
    async def test_a_message_after_the_conversation_went_quiet_is_recalled_on_its_own(
        self, pool: Any
    ) -> None:
        subject = await _seed_fact(
            pool, "nicolas", "the_subject", "what the user said", SUBJECT
        )
        wording = await _seed_fact(pool, "nicolas", "unrelated", "an old fact", WORDING)
        embedder = FakeEmbedder({_EARLIER: SUBJECT, _NOW: DRIFTED})
        messages = [
            _user_says(_EARLIER, _AT - _SITTING_GAP - _dt.timedelta(seconds=1)),
            _agent_replies(_AT - _SITTING_GAP),
            _user_says(_NOW, _AT),
        ]

        text = await MessagePipeline._build_recall(
            _pipeline(pool, embedder), _ctx(messages)
        )

        assert f"[#{subject}, " not in text
        assert f"[#{wording}, " in text

    @pytest.mark.asyncio
    async def test_the_diary_turn_is_recalled_on_its_own_prompt(
        self, pool: Any
    ) -> None:
        subject = await _seed_fact(
            pool, "nicolas", "the_subject", "what the user said", SUBJECT
        )
        wording = await _seed_fact(pool, "nicolas", "unrelated", "an old fact", WORDING)
        embedder = FakeEmbedder({_EARLIER: SUBJECT, _NOW: DRIFTED})
        diary = {**_user_says(_NOW, _AT), "synthetic": True}
        messages = [
            _user_says(_EARLIER, _AT - _dt.timedelta(minutes=5)),
            _agent_replies(_AT - _dt.timedelta(minutes=4)),
            diary,
        ]

        text = await MessagePipeline._build_recall(
            _pipeline(pool, embedder), _ctx(messages, diary=True)
        )

        assert f"[#{subject}, " not in text
        assert f"[#{wording}, " in text

    @pytest.mark.asyncio
    async def test_framework_rows_between_are_not_the_users_message_before(
        self, pool: Any
    ) -> None:
        """A loop hint or compaction row is synthetic: the message before is the user's own."""
        subject = await _seed_fact(
            pool, "nicolas", "the_subject", "what the user said", SUBJECT
        )
        embedder = FakeEmbedder(
            {_EARLIER: SUBJECT, _NOW: DRIFTED, "[system: a hint]": WORDING}
        )
        messages = [
            _user_says(_EARLIER, _AT - _dt.timedelta(minutes=5)),
            _agent_replies(_AT - _dt.timedelta(minutes=4)),
            {
                "role": "user",
                "content": "[system: a hint]",
                "synthetic": True,
                "notice": True,
            },
            _agent_replies(_AT - _dt.timedelta(minutes=3)),
            _user_says(_NOW, _AT),
        ]

        text = await MessagePipeline._build_recall(
            _pipeline(pool, embedder), _ctx(messages)
        )

        assert f"[#{subject}, " in text


class TestBothMessagesWeighEqually:
    @pytest.mark.asyncio
    async def test_a_longer_vector_does_not_outweigh_the_other_message(
        self, pool: Any
    ) -> None:
        """Embedders need not return unit vectors: each message counts once whatever its length."""
        both = await _seed_fact(pool, "a", "both", "on both", [0.7071, 0.0, 0.7071])
        now_only = await _seed_fact(pool, "a", "now", "on the new message", WORDING)
        before_only = await _seed_fact(
            pool, "a", "before", "on the one before", SUBJECT
        )
        embedder = FakeEmbedder({"before": [2.0, 0.0, 0.0], "now": WORDING})

        blocks = await recall("now", pool, embedder, FakeConfig(), before="before")  # type: ignore[arg-type]  # stub

        facts = next(b for b in blocks if b.section == "[Known facts]")
        order = [int(e.split("[#")[1].split(",")[0]) for e in facts.entries]
        assert order == [both, now_only, before_only]
