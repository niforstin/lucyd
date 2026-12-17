"""The compaction summarizer reads the kept tail as read-only context.

The rows a compaction keeps verbatim follow its summary in every later
turn. A summarizer that saw only the rows it folds could not let a correction
in the kept tail reach the summary: it could state readings of the user's that
the very next kept rows correct.
"""

import pytest

from session import SessionManager
from tests.test_session import (
    _TEST_COMPACTION,
    _TEST_COST,
    MockCompactionProvider,
    _create_session,
)

_END = "--- END OF CONVERSATION ---"
_KEPT = "--- KEPT VERBATIM AFTER YOUR SUMMARY ---"
_KEPT_END = "--- END OF KEPT MESSAGES ---"


def _rows() -> list[dict[str, object]]:
    """Six folded turns, then a kept tail with a correction and a tool exchange."""
    rows: list[dict[str, object]] = []
    for i in range(6):
        rows.append({"role": "user", "content": f"old question {i}"})
        rows.append(
            {
                "role": "agent",
                "text": f"old answer {i}",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        )
    rows += [
        {"role": "user", "content": "that reading is inverted, look again"},
        {
            "role": "agent",
            "text": "",
            "tool_calls": [
                {"id": "t1", "name": "read", "arguments": {"path": "kept-tool-arg"}}
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
        {
            "role": "tool_result",
            "results": [{"tool_call_id": "t1", "content": "kept-tool-output"}],
        },
        {"role": "user", "content": "[system: a framework hint]", "synthetic": True},
        {
            "role": "agent",
            "text": "you're right, the corrected reading",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
        {"role": "user", "content": "thanks"},
        {
            "role": "agent",
            "text": "kept closing reply",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    ]
    return rows


async def _sent_text(
    pool, session_id: str, rows: list[dict[str, object]], keep: float
) -> tuple[str, list]:
    session = await _create_session(pool, session_id)
    session.messages = rows
    provider = MockCompactionProvider(summary_text="Summary.")
    captured: list[dict[str, str]] = []
    original = provider.complete

    async def complete(system, messages, tools, **kwargs):
        captured.extend(messages)
        return await original(system, messages, tools, **kwargs)

    provider.complete = complete
    await SessionManager(pool).compact_session(
        session,
        provider,
        "Summarize.",
        cost=_TEST_COST,
        **{**_TEST_COMPACTION, "keep_recent_pct": keep},
    )
    assert len(captured) == 1
    return captured[0]["content"], session.messages


class TestCompactionSeesTheKeptTail:
    @pytest.mark.asyncio
    async def test_kept_tail_conversation_reaches_the_summarizer_after_the_transcript(
        self, pool
    ):
        sent, kept = await _sent_text(pool, "kept-tail-1", _rows(), keep=0.35)

        # split = int(19 * 0.65) = 12: the correction's user row opens the tail
        assert kept[2]["content"] == "that reading is inverted, look again"
        transcript, _, after = sent.partition(_END)
        assert "old answer 5" in transcript
        assert "inverted" not in transcript and "corrected reading" not in transcript

        assert _KEPT in after and _KEPT_END in after
        section = after.split(_KEPT, 1)[1].split(_KEPT_END, 1)[0]
        assert "user: that reading is inverted, look again" in section
        assert "assistant: you're right, the corrected reading" in section
        assert "user: thanks" in section
        assert "assistant: kept closing reply" in section
        assert (
            section.index("inverted")
            < section.index("corrected reading")
            < section.index("thanks")
        )

    @pytest.mark.asyncio
    async def test_kept_tail_section_leaves_out_tool_traffic_and_framework_rows(
        self, pool
    ):
        sent, _ = await _sent_text(pool, "kept-tail-2", _rows(), keep=0.35)

        section = sent.split(_KEPT, 1)[1].split(_KEPT_END, 1)[0]
        assert "kept-tool-arg" not in sent
        assert "kept-tool-output" not in sent
        assert "[tool_call]" not in section and "tool_result:" not in section
        assert "framework hint" not in sent

    @pytest.mark.asyncio
    async def test_kept_tail_is_marked_read_only_and_the_closing_rule_follows_it(
        self, pool
    ):
        sent, _ = await _sent_text(pool, "kept-tail-3", _rows(), keep=0.35)

        header = sent.split(_KEPT, 1)[1].split("user:", 1)[0]
        assert "not summarize" in header.lower() or "do not summarize" in header.lower()
        assert "correct" in header.lower()
        closing = sent.split(_KEPT_END, 1)[1]
        assert "Write ONLY the summary" in closing

    @pytest.mark.asyncio
    async def test_no_kept_conversation_adds_no_section(self, pool):
        """A tail with no user or reply text (the in-flight rows of a tool
        turn only, or nothing kept) adds no empty section."""
        rows = _rows()[:12] + [
            {
                "role": "user",
                "content": "[system: a framework hint]",
                "synthetic": True,
            },
        ]
        sent, _ = await _sent_text(pool, "kept-tail-4", rows, keep=0.1)

        assert _KEPT not in sent and _KEPT_END not in sent
        assert sent.rstrip().endswith("beyond what appears above.")

    @pytest.mark.asyncio
    async def test_folded_transcript_is_unchanged_by_the_kept_section(self, pool):
        """Everything up to the end marker renders as before: tool calls and
        results of the folded rows stay in the transcript."""
        rows = _rows()
        rows[1:1] = [
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {"id": "t0", "name": "exec", "arguments": {"cmd": "folded-arg"}}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {
                "role": "tool_result",
                "results": [{"tool_call_id": "t0", "content": "folded-output"}],
            },
        ]
        sent, _ = await _sent_text(pool, "kept-tail-5", rows, keep=0.35)

        transcript = sent.split(_END, 1)[0]
        assert "assistant [tool_call]: exec({'cmd': 'folded-arg'})" in transcript
        assert "tool_result: folded-output" in transcript

    @pytest.mark.asyncio
    async def test_a_voice_reply_in_the_kept_tail_reaches_the_summarizer_as_said(
        self, pool
    ):
        """A voice reply's words live in its tts call; the turn's own text is
        NO_REPLY. The kept section carries the words, labelled as spoken, and
        a send_message that failed (its result an Error:) said nothing."""
        rows = _rows()[:12] + [
            {"role": "user", "content": "that reading is inverted, look again"},
            {
                "role": "agent",
                "text": "",
                "tool_calls": [
                    {
                        "id": "v1",
                        "name": "tts",
                        "arguments": {
                            "text": "the corrected reading, spoken\nsecond line"
                        },
                    },
                    {
                        "id": "s1",
                        "name": "send_message",
                        "arguments": {"text": "a failed note"},
                    },
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            {
                "role": "tool_result",
                "results": [
                    {"tool_call_id": "v1", "content": "rendered"},
                    {"tool_call_id": "s1", "content": "Error: bridge down"},
                ],
            },
            {
                "role": "agent",
                "text": "NO_REPLY",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        ]
        sent, _ = await _sent_text(pool, "kept-tail-6", rows, keep=0.25)

        section = sent.split(_KEPT, 1)[1].split(_KEPT_END, 1)[0]
        assert "user: that reading is inverted, look again" in section
        assert (
            "assistant [voice]: the corrected reading, spoken\nsecond line" in section
        )
        assert "a failed note" not in sent
        assert "rendered" not in section
