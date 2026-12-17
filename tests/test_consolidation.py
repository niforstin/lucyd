"""Tests for consolidation.py — state tracking, serializer, fact upsert, episode storage."""

import datetime as _dt
import json
from pathlib import Path

import pytest

from memory import _normalize_entity
from memory import resolve_entity as _resolve_entity
from context import _estimate_tokens, truncate_to_tokens
from consolidation import (
    episodes_on_record_since,
    get_unprocessed_range,
    serialize_messages,
    span_has_user_message,
    span_last_user_at,
    span_start_date,
    store_episode,
    update_consolidation_state,
    upsert_fact,
)
from session import _render_transcript
from tools import VOICE_NOTE_REPLACES

# The agent's workspace as its container mounts it: the paths its tool calls
# name sit under it.
_WS = Path("/data/workspace")


# ─── State Tracking ──────────────────────────────────────────────


class TestGetUnprocessedRange:
    @pytest.mark.asyncio
    async def test_first_run_processes_everything(self, pool):
        messages = [{"role": "user"}, {"role": "agent"}] * 3
        start, end = await get_unprocessed_range("sess1", messages, 0, pool)
        assert start == 0
        assert end == 6

    @pytest.mark.asyncio
    async def test_returns_last_to_n_after_previous(self, pool):
        messages = [{"role": "user"}] * 10
        await update_consolidation_state("sess1", 0, 6, pool)

        start, end = await get_unprocessed_range("sess1", messages, 0, pool)
        assert start == 6
        assert end == 10

    @pytest.mark.asyncio
    async def test_after_compaction_skips_summary(self, pool):
        # compaction_count=0 was processed, now compaction_count=1
        await update_consolidation_state("sess1", 0, 10, pool)
        messages = [{"role": "agent"}] * 5  # index 0 = summary

        start, end = await get_unprocessed_range("sess1", messages, 1, pool)
        assert start == 1
        assert end == 5

    @pytest.mark.asyncio
    async def test_no_new_messages(self, pool):
        messages = [{"role": "user"}] * 5
        await update_consolidation_state("sess1", 0, 5, pool)

        start, end = await get_unprocessed_range("sess1", messages, 0, pool)
        assert start == 0
        assert end == 0

    @pytest.mark.asyncio
    async def test_retained_verbatim_tail_not_reharvested(self, pool):
        """Compaction keeps an already-consolidated tail — don't re-present it.

        compact_session rewrites the list to [summary, notice] + a verbatim
        recent tail, and the pre-destructive harvest consolidated every one of
        those tail rows before the rewrite. Once the watermark is re-pointed at
        the rewritten list (advance_consolidation_after_compaction), the next
        harvest must see nothing. Without that re-point the post-compaction
        branch returns (1, len) and writes the same conversation to durable
        memory a second time.
        """
        # Harvest consolidated all 31 pre-compaction messages at compaction 7.
        await update_consolidation_state("sess-compacted", 7, 31, pool)

        # Compaction rewrites: [summary, notice] + the 12 retained tail rows.
        post_compaction = [{"role": "user"}, {"role": "user"}] + [
            {"role": "agent"}
        ] * 12
        await update_consolidation_state(
            "sess-compacted", 8, len(post_compaction), pool
        )

        start, end = await get_unprocessed_range(
            "sess-compacted", post_compaction, 8, pool
        )
        assert (start, end) == (0, 0)

    @pytest.mark.asyncio
    async def test_unharvested_compaction_still_reharvests(self, pool):
        """The emergency context-budget path compacts with no harvest.

        Its retained tail may be unconsolidated, so the post-compaction branch
        must still re-present it — losing those facts is worse than the
        duplication the re-point above removes.
        """
        await update_consolidation_state("sess-emergency", 7, 31, pool)
        post_compaction = [{"role": "user"}] * 14

        start, end = await get_unprocessed_range(
            "sess-emergency", post_compaction, 8, pool
        )
        assert (start, end) == (1, 14)

    @pytest.mark.asyncio
    async def test_advance_to_harvested_end_leaves_appended_tail(self, pool):
        """The harvest advances the watermark to end_idx, not a re-read len.

        A harvester reads [0, 4) and advances to 4; if a user turn appended two
        messages meanwhile (len now 6), the tail [4, 6) must remain unprocessed
        for the next harvest — advancing to len would skip it. Guards the
        double-harvest-race fix (operations.harvest_conversation / handle_maintain).
        """
        await update_consolidation_state("sess1", 0, 4, pool)  # harvested [0,4)
        grown = [{"role": "user"}] * 6  # two appended after the harvest read
        start, end = await get_unprocessed_range("sess1", grown, 0, pool)
        assert (start, end) == (4, 6)


class TestUpdateConsolidationState:
    @pytest.mark.asyncio
    async def test_insert_new_state(self, pool):
        await update_consolidation_state("sess1", 0, 10, pool)
        row = await pool.fetchrow(
            "SELECT * FROM knowledge.consolidation_state WHERE session_id = $1",
            "sess1",
        )
        assert row["last_message_count"] == 10
        assert row["last_compaction_count"] == 0

    @pytest.mark.asyncio
    async def test_replace_existing_state(self, pool):
        await update_consolidation_state("sess1", 0, 5, pool)
        await update_consolidation_state("sess1", 0, 10, pool)
        rows = await pool.fetch(
            "SELECT * FROM knowledge.consolidation_state WHERE session_id = $1",
            "sess1",
        )
        assert len(rows) == 1
        assert rows[0]["last_message_count"] == 10

    @pytest.mark.asyncio
    async def test_new_compaction_replaces_state(self, pool):
        """Single PK on session_id — new compaction replaces the row."""
        await update_consolidation_state("sess1", 0, 10, pool)
        await update_consolidation_state("sess1", 1, 5, pool)
        row = await pool.fetchrow(
            "SELECT * FROM knowledge.consolidation_state WHERE session_id = $1",
            "sess1",
        )
        assert row["last_compaction_count"] == 1
        assert row["last_message_count"] == 5


# ─── Serializer ──────────────────────────────────────────────────


class TestSerializeMessages:
    def test_framework_cues_never_reach_the_harvest_transcript(self):
        """A harvest writes durable facts from what the user said.

        A framework cue (here the AGENTS.md identity cue) rides its own field
        (``UserMessage.system_cue``), never the row's ``content``, and this
        serializer does not read it, so the brief never carries a cue as if
        the user had said it.
        """
        messages = [
            {
                "role": "user",
                "content": "can you write that up",
                "system_cue": "[system: AGENTS.md (Sat, 05. Sep 2026 - 14:05 CEST) "
                "changed after your last turn.]",
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert result == "user: can you write that up"

    # Every framework-authored ``role='user'`` row a user session can hold
    # (``UserMessage.synthetic``), shaped the way its writer shapes it.
    _FRAMEWORK_ROWS = {
        "loop_guard_nudge": {
            "role": "user",
            "synthetic": True,
            "content": "[system: You have called read with identical arguments 3 "
            "times with the same result. This is not making progress.]",
        },
        "outbound_anchor": {
            "role": "user",
            "synthetic": True,
            "content": "[external trigger: agent acted on a scheduled task and "
            "sent you the following message]",
        },
        "diary_prompt": {
            "role": "user",
            "synthetic": True,
            "content": "[AUTOMATED DAILY MAINTENANCE]\n\nPART 1 — Write today's diary log",
        },
        "compaction_summary": {
            "role": "user",
            "synthetic": True,
            "compaction": True,
            "content": "[Previous conversation summary]\nwe sorted out the mic situation",
        },
        "compaction_marker": {
            "role": "user",
            "synthetic": True,
            "compaction": True,
            "content": "[system: This conversation was compacted. The summary above "
            "covers earlier messages.]",
        },
    }

    @pytest.mark.parametrize("kind", sorted(_FRAMEWORK_ROWS))
    def test_a_framework_row_is_not_rendered_as_the_user(self, kind):
        """The harvest transcript carries what the user said, never framework prose.

        ``span_has_user_message`` and ``span_last_user_at`` read a synthetic
        row as not-the-user; the serializer must too, or a harvest instructed
        to write durable facts from the user's words is handed the
        framework's. The agent's answer to the row stays: it is its output.
        """
        messages = [
            {"role": "user", "content": "the user's real question"},
            {"role": "agent", "text": "answer"},
            self._FRAMEWORK_ROWS[kind],
            {"role": "agent", "text": "NO_REPLY"},
        ]
        text, stop = serialize_messages(messages, 0, 4, max_tokens=0, workspace=_WS)
        assert text == "user: the user's real question\nagent: answer\nagent: NO_REPLY"
        assert stop == 4

    def test_a_framework_row_spends_none_of_the_budget(self):
        """A skipped row is consumed like a tool result, and costs no tokens.

        The diary prompt alone is larger than a small budget; rendered, it would
        be carried cut as the slice's only row and the user's message would wait
        a slice.
        """
        messages = [
            {
                "role": "user",
                "synthetic": True,
                "content": "[AUTOMATED DAILY MAINTENANCE] " + "x" * 300,
            },
            {"role": "user", "content": "B" * 100},
        ]
        assert serialize_messages(messages, 0, 2, max_tokens=30, workspace=_WS) == (
            f"user: {'B' * 100}",
            2,
        )

    def test_basic_serialization(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "agent", "text": "world"},
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "user: hello" in result
        assert "agent: world" in result

    def test_respects_max_tokens_truncates_at_budget(self):
        messages = [
            {"role": "user", "content": "A" * 100},
            {"role": "user", "content": "B" * 100},
            {"role": "user", "content": "C" * 100},
        ]
        result, _ = serialize_messages(messages, 0, 3, max_tokens=20, workspace=_WS)
        # Serializer processes front-to-back and stops at budget;
        # first message fits ("user: " + "A"*100 = 16 cl100k tokens), third is never reached
        assert "A" * 100 in result
        assert "C" * 100 not in result
        assert _estimate_tokens(result) <= 20

    def test_reports_the_row_it_stopped_before_and_never_cuts_a_row(self):
        """The caller advances the consolidation watermark to the returned
        index, so the index must name exactly what the text carries: the rows
        before it whole, nothing of the rows from it on."""
        messages = [{"role": "user", "content": c * 100} for c in "ABC"]
        budget = sum(_estimate_tokens(f"user: {c * 100}") for c in "AB")
        text, stop = serialize_messages(
            messages, 0, 3, max_tokens=budget, workspace=_WS
        )
        assert stop == 2
        assert text == f"user: {'A' * 100}\nuser: {'B' * 100}"
        # The next slice picks up exactly there.
        rest, stop = serialize_messages(
            messages, 2, 3, max_tokens=budget, workspace=_WS
        )
        assert (rest, stop) == (f"user: {'C' * 100}", 3)

    def test_whole_range_within_the_budget_reports_its_end(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "agent", "text": "world"},
            {"role": "tool_result", "results": [{"content": "ignored"}]},
        ]
        assert serialize_messages(messages, 0, 3, max_tokens=0, workspace=_WS)[1] == 3

    def test_a_row_larger_than_the_whole_budget_is_cut_and_consumed(self):
        """A slice always makes progress: a single row past the cap is carried
        cut to the cap and counted consumed, never re-presented forever."""
        messages = [
            {"role": "user", "content": "A" * 300},
            {"role": "user", "content": "B"},
        ]
        text, stop = serialize_messages(messages, 0, 2, max_tokens=20, workspace=_WS)
        assert stop == 1
        assert text == truncate_to_tokens("user: " + "A" * 300, 20)

    def test_skips_tool_results(self):
        messages = [
            {"role": "tool_result", "results": [{"content": "X" * 5000}]},
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert result == ""  # tool_result messages are excluded from serialization

    def test_empty_range_returns_empty(self):
        messages = [{"role": "user", "content": "test"}]
        assert serialize_messages(messages, 0, 0, max_tokens=0, workspace=_WS)[0] == ""
        assert serialize_messages(messages, 5, 3, max_tokens=0, workspace=_WS)[0] == ""

    def test_handles_user_content_list(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "image", "source": "base64"},
                    {"type": "text", "text": "second"},
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert "first" in result
        assert "second" in result
        assert "base64" not in result

    def test_serializes_assistant_text_field(self):
        messages = [
            {
                "role": "agent",
                "text": "thinking about tools",
                "tool_calls": [{"name": "web_search", "arguments": {"query": "test"}}],
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        # Serializer uses the "text" field for assistant messages, not tool_calls
        assert "thinking about tools" in result

    def test_recovers_voice_reply_script(self):
        # A tts voice reply: the script lives in the tool call's "text" arg,
        # the agent message has no "text" key, and the turn ends in NO_REPLY.
        messages = [
            {"role": "user", "content": "how was the hike?"},
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "name": "tts",
                        "arguments": {
                            "text": "go rest your knees and drink some water",
                            "output_file": "/tmp/x.mp3",
                        },
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "1",
                        "tool_name": "tts",
                        "content": "Voice message delivered",
                    }
                ],
            },
            {"role": "agent", "text": "NO_REPLY"},
        ]
        result, _ = serialize_messages(messages, 0, 4, max_tokens=0, workspace=_WS)
        # The agent's spoken words are recovered instead of being dropped
        assert "[voice]: go rest your knees and drink some water" in result

    def test_voice_reply_with_text_keeps_both(self):
        messages = [
            {
                "role": "agent",
                "text": "here's the list:",
                "tool_calls": [{"name": "tts", "arguments": {"text": "spoken part"}}],
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert "here's the list:" in result
        assert "[voice]: spoken part" in result

    def test_a_text_interim_is_remembered_as_sent_not_spoken(self):
        # A live-turn send_message whose result reports no voice note: the
        # text went out on the user's screen, not in the agent's voice.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "on it"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "send_message",
                        "content": "Delivered to Nicolas (text 5 chars). Your turn continues.",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[sent]: on it" in result
        assert "[voice]:" not in result

    def test_an_interim_whose_result_reports_a_voice_note_is_remembered_as_spoken(self):
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "on it"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "send_message",
                        "content": "Delivered to Nicolas (text 0 chars, 1 voice note). Your turn continues.",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[voice]: on it" in result
        assert "[sent]:" not in result

    def test_a_send_message_result_is_paired_by_tool_call_id_not_by_position(self):
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "first"},
                    },
                    {
                        "id": "tc-2",
                        "name": "send_message",
                        "arguments": {"text": "second"},
                    },
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-2",
                        "tool_name": "send_message",
                        "content": "Delivered to Nicolas (text 0 chars, 1 voice note).",
                    },
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "send_message",
                        "content": "Delivered to Nicolas (text 5 chars).",
                    },
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[sent]: first" in result
        assert "[voice]: second" in result

    def test_a_send_message_without_a_result_row_reads_as_sent(self):
        # The proactive path's result carries no voice marker either.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "the result"},
                    }
                ],
            },
            {"role": "agent", "text": "NO_REPLY"},
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[sent]: the result" in result

    def test_a_refused_voice_script_is_not_remembered_as_spoken(self):
        # The plugin refuses a script over its word cap and the agent sends a
        # shorter one: only the one that rendered was heard.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "tts",
                        "arguments": {
                            "text": "the long version, with the part about the deadline"
                        },
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "tts",
                        "content": "Error: Not rendered: this script is 211 words, and a voice "
                        "note here stops at 180.",
                    }
                ],
            },
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-2",
                        "name": "tts",
                        "arguments": {"text": "the short version"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-2",
                        "tool_name": "tts",
                        "content": "Voice file written to /tmp/x.mp3 (5 bytes).",
                    }
                ],
            },
            {"role": "agent", "text": "NO_REPLY"},
        ]
        result, _ = serialize_messages(messages, 0, 5, max_tokens=0, workspace=_WS)
        assert "[voice]: the short version" in result
        assert "the long version" not in result
        assert "deadline" not in result

    def test_a_voice_tool_that_was_unavailable_spoke_nothing(self):
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {"id": "tc-1", "name": "tts", "arguments": {"text": "hello there"}}
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "tts",
                        "content": "Error: Tool 'tts' is unavailable right now.",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert result == ""

    def test_the_compactions_kept_tail_leaves_a_refused_voice_script_out(self):
        rows = [
            {"role": "user", "content": "tell me"},
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "tts",
                        "arguments": {"text": "the refused script"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "tts",
                        "content": "Error: Not rendered: this script is 186 words.",
                    }
                ],
            },
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-2",
                        "name": "tts",
                        "arguments": {"text": "the rendered script"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-2",
                        "tool_name": "tts",
                        "content": "Voice file written to /tmp/x.mp3 (5 bytes).",
                    }
                ],
            },
        ]
        kept = _render_transcript(rows, 500, tool_traffic=False)
        assert "the rendered script" in kept
        assert "the refused script" not in kept

    @staticmethod
    def _rerecorded_note() -> list[dict]:
        """A note rendered, then rendered again with one line replaced: the
        later result names the earlier file it replaced."""
        return [
            {"role": "user", "content": "tell me"},
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "tts",
                        "arguments": {"text": "the first take, with the wrong line"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "tts",
                        "content": "Voice file written to /tmp/lucyd-tts-a.mp3 (5 bytes).",
                    }
                ],
            },
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-2",
                        "name": "tts",
                        "arguments": {"text": "the second take, line fixed"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-2",
                        "tool_name": "tts",
                        "content": "Voice file written to /tmp/lucyd-tts-b.mp3 (5 bytes). "
                        f"{VOICE_NOTE_REPLACES} /tmp/lucyd-tts-a.mp3 of this turn: "
                        "that file is removed and only this one goes out.",
                    }
                ],
            },
            {"role": "agent", "text": "NO_REPLY"},
        ]

    def test_a_replaced_voice_note_is_not_remembered_as_spoken(self):
        result, _ = serialize_messages(
            self._rerecorded_note(), 0, 6, max_tokens=0, workspace=_WS
        )
        assert "[voice]: the second take, line fixed" in result
        assert "wrong line" not in result

    def test_the_compactions_kept_tail_leaves_a_replaced_voice_note_out(self):
        kept = _render_transcript(self._rerecorded_note(), 500, tool_traffic=False)
        assert "the second take, line fixed" in kept
        assert "wrong line" not in kept

    def test_a_tts_call_without_a_result_row_reads_as_spoken(self):
        # A kept-tail row can be cut from its result row.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {"id": "tc-1", "name": "tts", "arguments": {"text": "hello there"}}
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert "[voice]: hello there" in result

    def test_a_rendered_tts_call_is_spoken_whatever_words_its_result_uses(self):
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {"id": "tc-1", "name": "tts", "arguments": {"text": "hello there"}}
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "tts",
                        "content": "Voice file written to /tmp/x.mp3 (5 bytes).",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[voice]: hello there" in result

    def test_a_cap_refused_send_message_is_not_recovered(self):
        # The fourth call of a turn is refused and sends nothing: remembering
        # its text as [sent]: would write a delivery that never happened into
        # the agent's memory.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-4",
                        "name": "send_message",
                        "arguments": {"text": "the summary"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-4",
                        "tool_name": "send_message",
                        "content": "Error: not sent — 3 send_message calls is the most a turn "
                        "gets, and this turn's are used. Put the rest in your final reply.",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert result == ""

    def test_a_loop_refused_send_message_is_not_recovered(self):
        # The loop's refusal of a tool it did not offer (a sub-agent, a
        # sinkless user turn) is the registry's Error: contract too.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "the summary"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "send_message",
                        "content": "Error: send_message is not available here",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert result == ""

    def test_an_unconfirmed_send_message_still_reads_as_sent(self):
        # A bridge timeout is not a refusal: the message most likely arrived.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "send_message",
                        "arguments": {"text": "on it"},
                    }
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "send_message",
                        "content": "Unconfirmed: it may still arrive. Don't resend it.",
                    }
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert "[sent]: on it" in result

    def test_a_tool_the_framework_does_not_know_is_not_recovered(self):
        # Only tts and send_message carry the agent's words to the user; the
        # framework cannot say what another tool did with a "text" argument.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {"id": "tc-1", "name": "post_note", "arguments": {"text": "draft"}}
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 1, max_tokens=0, workspace=_WS)
        assert result == ""

    def test_a_write_or_edit_is_named_but_its_text_is_not_carried(self):
        # What the agent wrote is in the file and its facts; the harvest needs that
        # the call happened, not the text a second time.
        messages = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-1",
                        "name": "edit",
                        "arguments": {
                            "file_path": "/data/workspace/CONTEXT.md",
                            "old_string": "old wording",
                            "new_string": "new wording",
                        },
                    },
                    {
                        "id": "tc-2",
                        "name": "write",
                        "arguments": {
                            "file_path": "/data/workspace/notes/input/n.md",
                            "content": "the note body",
                        },
                    },
                ],
            },
            {
                "role": "tool_result",
                "results": [
                    {
                        "tool_call_id": "tc-1",
                        "tool_name": "edit",
                        "content": "Edited /data/workspace/CONTEXT.md",
                    },
                    {
                        "tool_call_id": "tc-2",
                        "tool_name": "write",
                        "content": "Written 13 chars to /data/workspace/notes/input/n.md",
                    },
                ],
            },
        ]
        result, _ = serialize_messages(messages, 0, 2, max_tokens=0, workspace=_WS)
        assert result == (
            "agent: [did]: edit → Edited CONTEXT.md\n"
            "[did]: write → Written 13 chars to notes/input/n.md"
        )


class TestDidLines:
    """A harvest sees what the agent did through its tools, not only what it said.

    A pass handed only the agent's "i saved the checklist to the notes too"
    cannot tell a true claim from a false one: when the saved file is gone by
    the time the pass runs, it may rule a real write a false claim and carry
    that into a fact, the diary, MEMORY.md, CONTEXT.md and an episode. The
    ``[did]:`` line puts the call and its result beside the claim.
    """

    _NOTE = "/data/workspace/notes/input/2026-01-15-trip-checklist-draft.md"

    def _call(
        self, name: str, arguments: dict[str, object], result: str | None
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = [
            {
                "role": "agent",
                "tool_calls": [{"id": "tc-1", "name": name, "arguments": arguments}],
            }
        ]
        if result is not None:
            rows.append(
                {
                    "role": "tool_result",
                    "results": [
                        {"tool_call_id": "tc-1", "tool_name": name, "content": result}
                    ],
                }
            )
        return rows

    def _serialized(self, rows: list[dict[str, object]]) -> str:
        text, _ = serialize_messages(rows, 0, len(rows), max_tokens=0, workspace=_WS)
        return text

    def test_a_write_reaches_the_harvest_beside_the_agents_claim(self):
        rows = [
            {"role": "user", "content": "draft the trip checklist"},
            *self._call(
                "write",
                {"file_path": self._NOTE, "content": "x" * 1234},
                f"Written 1234 chars to {self._NOTE}",
            ),
            {"role": "agent", "text": "i saved the checklist to the notes too"},
        ]
        assert self._serialized(rows) == (
            "user: draft the trip checklist\n"
            "agent: [did]: write → Written 1234 chars to "
            "notes/input/2026-01-15-trip-checklist-draft.md\n"
            "agent: i saved the checklist to the notes too"
        )

    def test_a_claim_with_no_call_behind_it_gets_no_line(self):
        rows = [{"role": "agent", "text": "saved it to the vault"}]
        assert "[did]:" not in self._serialized(rows)

    def test_a_failed_edit_shows_its_error(self):
        rows = self._call(
            "edit",
            {
                "file_path": "/data/workspace/notes/x.md",
                "old_string": "a",
                "new_string": "b",
            },
            "Error: File not found: /data/workspace/notes/x.md",
        )
        assert (
            self._serialized(rows)
            == "agent: [did]: edit → Error: File not found: notes/x.md"
        )

    def test_a_refusal_that_does_not_name_the_file_is_given_it(self):
        rows = self._call(
            "write",
            {"file_path": self._NOTE, "content": "x"},
            "Error: Not written — a note goes into input/ only on the user's yes.\nMore advice.",
        )
        assert self._serialized(rows) == (
            "agent: [did]: write notes/input/2026-01-15-trip-checklist-draft.md"
            " → Error: Not written — a note goes into input/ only on the user's yes."
        )

    def test_a_memory_write_shows_the_first_line_of_its_result(self):
        rows = self._call(
            "memory_write",
            {"entity": "lucy", "attribute": "foo", "value": "bar"},
            "Stored: lucy.foo = bar\nNearest live facts — retire any this replaces:\n[#12, 2026-10-01] lucy.x = y",
        )
        assert (
            self._serialized(rows)
            == "agent: [did]: memory_write → Stored: lucy.foo = bar"
        )

    def test_a_forget_by_ids_names_them(self):
        rows = self._call(
            "memory_forget",
            {"ids": [101, 102]},
            "Forgotten: #101 lucy.draft = false claim\nForgotten: #102 lucy.y = z",
        )
        assert self._serialized(rows) == (
            "agent: [did]: memory_forget #101 #102 → Forgotten: #101 lucy.draft = false claim"
        )

    def test_an_episode_and_a_schedule_are_named(self):
        episode = self._serialized(
            self._call(
                "record_episode",
                {"summary": "we planned the trip"},
                "Episode #17 recorded.",
            )
        )
        scheduled = self._serialized(
            self._call(
                "schedule_self_task",
                {"instruction": "check", "when": "2026-10-09T08:00"},
                "Scheduled: self-task for Fri, 09. Oct 2026 - 10:00 CEST",
            )
        )
        assert episode == "agent: [did]: record_episode → Episode #17 recorded."
        assert scheduled == (
            "agent: [did]: schedule_self_task 2026-10-09T08:00 → "
            "Scheduled: self-task for Fri, 09. Oct 2026 - 10:00 CEST"
        )

    def test_an_exec_names_its_command_and_its_exit_code(self):
        command = (
            "cd /data/workspace && python3 - <<'EOF'\np='LEDGER.md'\n"
            "s=open(p).read()\nopen(p,'w').write(s.replace('a','b'))\nEOF"
        )
        failed = self._serialized(
            self._call(
                "exec",
                {"command": command},
                "STDERR:\nTraceback (most recent call last):\n  ...\n[exit code: 1]",
            )
        )
        quiet = self._serialized(
            self._call(
                "exec",
                {"command": "wc -w /data/workspace/USER.md"},
                "1500 /data/workspace/USER.md\n",
            )
        )
        assert failed == (
            "agent: [did]: exec (cd /data/workspace && python3 - <<'EOF' p='LEDGER.md' "
            "s=ope…) → STDERR: … [exit code: 1]"
        )
        assert quiet == "agent: [did]: exec (wc -w USER.md) → 1500 USER.md"

    def test_a_call_with_no_result_row_says_so(self):
        rows = self._call("write", {"file_path": self._NOTE, "content": "x"}, None)
        assert self._serialized(rows).endswith("→ no result recorded")

    def test_a_long_result_line_is_cut(self):
        rows = self._call(
            "memory_write",
            {"entity": "nicolas", "attribute": "plan", "value": "v" * 500},
            "Stored: nicolas.plan = " + "v" * 500,
        )
        line = self._serialized(rows).removeprefix("agent: ")
        assert line.endswith("…")
        assert len(line) < 140

    @pytest.mark.parametrize(
        "name, arguments",
        [
            ("read", {"file_path": "/data/workspace/MEMORY.md"}),
            ("memory_search", {"query": "payments"}),
            ("memory_get", {"file_path": "/data/workspace/MEMORY.md"}),
            ("web_search", {"query": "payment links promotion codes"}),
            ("load_skill", {"name": "notes"}),
        ],
    )
    def test_a_call_that_changes_nothing_adds_nothing(self, name, arguments):
        rows = self._call(name, arguments, "some result")
        assert self._serialized(rows) == ""

    def test_the_lines_count_against_the_budget_and_the_stop_index_holds(self):
        rows = [
            {"role": "user", "content": "A" * 100},
            *self._call(
                "write",
                {"file_path": self._NOTE, "content": "x"},
                f"Written 1 chars to {self._NOTE}",
            ),
        ]
        # The agent row is empty without its [did] line; with it the row no
        # longer fits beside the first, so the slice stops before it.
        text, stop = serialize_messages(rows, 0, 3, max_tokens=40, workspace=_WS)
        assert (text, stop) == (f"user: {'A' * 100}", 1)
        rest, stop = serialize_messages(rows, 1, 3, max_tokens=40, workspace=_WS)
        assert rest.startswith("agent: [did]: write")
        assert stop == 3


class TestBackRoomLines:
    """A harvest sees what a sub-agent the agent sent reported, not only what it relayed.

    A report can answer two questions while the agent's reply keeps only one
    half; unless the harvest sees the report, nothing holds the other half's
    caveat, and a later compaction deletes the only copy.
    """

    _TASK = (
        "Quick factual check, current as of October 2026, answer in max 120 words with "
        "source URLs. A small bakery sells a weekend pastry box (€18) through an online "
        "booking tool."
    )
    _REPORT = (
        "**1) Booking tool:** Yes, it does this natively now (launched Sept 2025). Go to the "
        'product, open Payment and click "+ Create coupon code".\n'
        "https://booking.example.com/help/coupon-codes\n\n"
        "**2) Payment links:** No. A payment link takes a promotion code, but it cannot "
        "restrict the code to first-time customers; that exists only on checkout sessions "
        "created through the API.\nhttps://payments.example.com/docs/payment-links/promotions"
    )

    def _spawn(
        self, result: str | None, prompt: str = _TASK
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = [
            {
                "role": "agent",
                "tool_calls": [
                    {
                        "id": "tc-9",
                        "name": "sessions_spawn",
                        "arguments": {"prompt": prompt},
                    }
                ],
            }
        ]
        if result is not None:
            rows.append(
                {
                    "role": "tool_result",
                    "results": [
                        {
                            "tool_call_id": "tc-9",
                            "tool_name": "sessions_spawn",
                            "content": result,
                        }
                    ],
                }
            )
        return rows

    def _serialized(self, rows: list[dict[str, object]]) -> str:
        return serialize_messages(rows, 0, len(rows), max_tokens=0, workspace=_WS)[0]

    def test_a_reports_caveat_reaches_the_harvest(self):
        rows = [
            *self._spawn(self._REPORT),
            {
                "role": "agent",
                "text": "the booking tool does first-time codes natively now",
            },
        ]
        text = self._serialized(rows)
        assert text.startswith(
            "agent: [back room]: Quick factual check, current as of October 2026, answer in max "
            "120 words with source URLs. A small bakery sells a weeke… → its report:\n"
            "**1) Booking tool:**"
        )
        assert "it cannot restrict the code to first-time customers" in text
        assert text.endswith(
            "agent: the booking tool does first-time codes natively now"
        )

    def test_a_long_report_is_cut_and_says_how_much(self):
        report = "a" * 5_000 + "\n" + "b" * 4_000
        text = self._serialized(self._spawn(report))
        assert "b" * 999 in text
        assert "b" * 1_001 not in text
        assert text.endswith("[… the last 3,001 chars of the report are not shown]")

    def test_a_failed_spawn_shows_its_error(self):
        text = self._serialized(self._spawn("Error: Sub-agent timed out after 600s"))
        assert text == (
            "agent: [back room]: Quick factual check, current as of October 2026, "
            "answer in max 120 words with source URLs. A small bakery sells a "
            "weeke… → Error: Sub-agent timed out after 600s"
        )

    def test_a_spawn_with_no_result_row_says_so(self):
        text = self._serialized(self._spawn(None, prompt="find the form"))
        assert text == "agent: [back room]: find the form → no report recorded"

    def test_the_spawn_tool_takes_the_prompt_argument_read(self):
        from tools import agents

        spec = next(s for s in agents.TOOLS if s.name == "sessions_spawn")
        assert "prompt" in spec.input_schema["properties"]


class TestDidTargetsMatchTheTools:
    """Every tool ``_did_target`` names is registered, with the arguments it reads.

    A renamed tool or argument would silently drop its line from every harvest.
    """

    _READ = {
        "write": {"file_path"},
        "edit": {"file_path"},
        "memory_write": {"entity", "attribute"},
        "memory_forget": {"ids", "entity", "attribute"},
        "record_episode": set(),
        "remind_user": {"when"},
        "schedule_self_task": {"when"},
        "cancel_scheduled": {"job_id"},
        "exec": {"command"},
    }

    def test_each_named_tool_exists_with_the_arguments_read(self):
        from consolidation import _did_target
        from tools import filesystem, memory_write, reminder, shell

        specs = {
            s.name: s
            for module in (filesystem, memory_write, reminder, shell)
            for s in module.TOOLS
        }
        for name, arguments in self._READ.items():
            assert name in specs, name
            assert arguments <= set(specs[name].input_schema["properties"]), name
            assert _did_target(name, {}) is not None, name


class TestSpanStartDate:
    _UTC = _dt.timezone.utc
    _FALLBACK = _dt.date(2030, 1, 1)

    def test_earliest_stamp_in_range_wins(self):
        messages = [
            {
                "role": "user",
                "_created_at": _dt.datetime(2026, 8, 20, 9, tzinfo=self._UTC),
            },
            {
                "role": "user",
                "_created_at": _dt.datetime(2026, 8, 27, 10, tzinfo=self._UTC),
            },
            {
                "role": "agent",
                "_created_at": _dt.datetime(2026, 8, 27, 12, tzinfo=self._UTC),
            },
        ]
        assert span_start_date(messages, 1, 3, self._FALLBACK) == _dt.date(2026, 8, 27)

    def test_stamps_outside_the_range_are_ignored(self):
        messages = [
            {
                "role": "user",
                "_created_at": _dt.datetime(2026, 8, 20, 9, tzinfo=self._UTC),
            },
            {"role": "user"},
        ]
        assert span_start_date(messages, 1, 2, self._FALLBACK) == self._FALLBACK

    def test_unpersisted_span_falls_back(self):
        assert (
            span_start_date([{"role": "user"}, {"role": "agent"}], 0, 2, self._FALLBACK)
            == self._FALLBACK
        )

    def test_date_is_taken_in_utc(self):
        """01:30 CEST on the 27th is 23:30Z on the 26th — the store dates rows in UTC."""
        cest = _dt.timezone(_dt.timedelta(hours=2))
        messages = [
            {
                "role": "user",
                "_created_at": _dt.datetime(2026, 8, 27, 1, 30, tzinfo=cest),
            }
        ]
        assert span_start_date(messages, 0, 1, self._FALLBACK) == _dt.date(2026, 8, 26)


class TestEpisodesOnRecordSince:
    async def _seed(self, pool, day: str, summary: str) -> int:
        eid: int = await pool.fetchval(
            "INSERT INTO knowledge.episodes (session_id, date, topics, summary) "
            "VALUES ('user:nicolas', $1, '[\"t\"]'::jsonb, $2) RETURNING id",
            _dt.date.fromisoformat(day),
            summary,
        )
        return eid

    @pytest.mark.asyncio
    async def test_filters_by_date_newest_first(self, pool):
        old = await self._seed(pool, "2026-08-26", "old")
        a = await self._seed(pool, "2026-08-27", "inline")
        b = await self._seed(pool, "2026-08-27", "harvest")
        rows = await episodes_on_record_since(_dt.date(2026, 8, 27), pool, limit=10)
        assert [r["id"] for r in rows] == [b, a]
        assert old not in [r["id"] for r in rows]
        assert rows[0]["date"] == _dt.date(2026, 8, 27)
        assert (
            rows[0]["topics"] == '["t"]'
        )  # jsonb arrives as text: no codec is registered

    @pytest.mark.asyncio
    async def test_limit_keeps_the_newest(self, pool):
        ids = [await self._seed(pool, "2026-08-27", f"e{i}") for i in range(4)]
        rows = await episodes_on_record_since(_dt.date(2026, 8, 27), pool, limit=2)
        assert [r["id"] for r in rows] == ids[-1:-3:-1]

    @pytest.mark.asyncio
    async def test_empty_when_nothing_on_record(self, pool):
        assert (
            await episodes_on_record_since(_dt.date(2026, 8, 27), pool, limit=10) == []
        )


class TestSpanHasUserMessage:
    def test_real_user_row_counts(self):
        messages = [{"role": "user", "content": "hey lucy"}]
        assert span_has_user_message(messages, 0, 1) is True

    def test_synthetic_user_row_does_not_count(self):
        messages = [
            {
                "role": "user",
                "synthetic": True,
                "content": "[external trigger: agent acted on a scheduled task]",
            },
            {"role": "agent", "text": "reaching out"},
        ]
        assert span_has_user_message(messages, 0, 2) is False

    def test_agent_only_span_does_not_count(self):
        messages = [{"role": "agent", "text": "proactive send_message"}]
        assert span_has_user_message(messages, 0, 1) is False

    def test_unmarked_row_counts_as_user(self):
        # Rows persisted before the synthetic marker existed carry no key —
        # they keep counting as the user (the conservative direction).
        messages = [{"role": "user", "content": "[Previous conversation summary]"}]
        assert span_has_user_message(messages, 0, 1) is True

    def test_respects_range(self):
        messages = [
            {"role": "user", "content": "already consolidated"},
            {"role": "agent", "text": "reply"},
            {"role": "agent", "text": "later reach-out"},
        ]
        assert span_has_user_message(messages, 1, 3) is False
        assert span_has_user_message(messages, 0, 0) is False


class TestSpanLastUserAt:
    _T1 = _dt.datetime(2026, 9, 3, 16, 0, tzinfo=_dt.timezone.utc)
    _T2 = _dt.datetime(2026, 9, 3, 17, 3, tzinfo=_dt.timezone.utc)

    def test_newest_real_user_row_wins(self):
        messages = [
            {"role": "user", "content": "first", "_created_at": self._T1},
            {"role": "agent", "text": "reply"},
            {"role": "user", "content": "second", "_created_at": self._T2},
            {"role": "agent", "text": "reply"},
        ]
        assert span_last_user_at(messages, 0, 4) == self._T2

    def test_synthetic_user_rows_do_not_count(self):
        messages = [
            {"role": "user", "content": "the user's", "_created_at": self._T1},
            {
                "role": "user",
                "synthetic": True,
                "_created_at": self._T2,
                "content": "[AUTOMATED DAILY MAINTENANCE]",
            },
        ]
        assert span_last_user_at(messages, 0, 2) == self._T1

    def test_unstamped_rows_are_not_evidence(self):
        messages = [{"role": "user", "content": "appended, not yet persisted"}]
        assert span_last_user_at(messages, 0, 1) is None

    def test_no_user_row_is_none_and_range_is_respected(self):
        messages = [
            {"role": "user", "content": "consolidated", "_created_at": self._T1},
            {"role": "agent", "text": "reply"},
        ]
        assert span_last_user_at(messages, 1, 2) is None
        assert span_last_user_at(messages, 0, 0) is None


# ─── Helpers ─────────────────────────────────────────────────────


class TestHelpers:
    def test_normalize_entity(self):
        assert _normalize_entity("Uncle Charles") == "uncle_charles"
        assert _normalize_entity("  Lucy  ") == "lucy"
        assert _normalize_entity("NICOLAS") == "nicolas"

    @pytest.mark.asyncio
    async def test_resolve_entity_with_alias(self, pool):
        await pool.execute(
            "INSERT INTO knowledge.entity_aliases (alias, canonical) VALUES ($1, $2)",
            "alex_johnson",
            "alex",
        )
        assert await _resolve_entity("alex_johnson", pool) == "alex"

    @pytest.mark.asyncio
    async def test_resolve_entity_no_alias(self, pool):
        assert await _resolve_entity("unknown_entity", pool) == "unknown_entity"


# ─── Fact Upsert ─────────────────────────────────────────────────


class TestUpsertFact:
    @pytest.mark.asyncio
    async def test_new_fact_inserted(self, pool):
        result = await upsert_fact("alex", "role", "engineer", pool)
        assert result == "new"
        row = await pool.fetchrow(
            "SELECT value FROM knowledge.facts "
            "WHERE entity = 'alex' AND attribute = 'role' AND invalidated_at IS NULL",
        )
        assert row["value"] == "engineer"

    @pytest.mark.asyncio
    async def test_same_value_unchanged(self, pool):
        await upsert_fact("alex", "role", "engineer", pool)
        result = await upsert_fact("alex", "role", "engineer", pool)
        assert result == "unchanged"

    @pytest.mark.asyncio
    async def test_same_value_new_confidence_regrades_in_place(self, pool):
        await upsert_fact("alex", "role", "engineer", pool)
        result = await upsert_fact("alex", "role", "engineer", pool, confidence=0.7)
        assert result == "regraded"
        row = await pool.fetchrow(
            "SELECT confidence FROM knowledge.facts "
            "WHERE entity = 'alex' AND attribute = 'role' AND invalidated_at IS NULL",
        )
        assert row["confidence"] == pytest.approx(0.7)

    @pytest.mark.asyncio
    async def test_same_value_same_confidence_not_regraded(self, pool):
        # confidence is REAL: the float4 round-trip of 0.7 must not read as a regrade
        await upsert_fact("alex", "role", "engineer", pool, confidence=0.7)
        result = await upsert_fact("alex", "role", "engineer", pool, confidence=0.7)
        assert result == "unchanged"

    @pytest.mark.asyncio
    async def test_changed_value_invalidates_old(self, pool):
        await upsert_fact("alex", "role", "engineer", pool)
        result = await upsert_fact("alex", "role", "manager", pool)
        assert result == "updated"
        live = await pool.fetch(
            "SELECT value FROM knowledge.facts "
            "WHERE entity = 'alex' AND attribute = 'role' AND invalidated_at IS NULL",
        )
        assert len(live) == 1
        assert live[0]["value"] == "manager"

    @staticmethod
    async def _two_live_rows(pool) -> None:
        """The shape a merge can leave: two live rows for one pair."""
        for value in ("Community hall annex", "Town library room"):
            await pool.execute(
                "INSERT INTO knowledge.facts (entity, attribute, value, confidence, source_session) "
                "VALUES ($1, $2, $3, $4, $5)",
                "garden_club",
                "meeting_place",
                value,
                1.0,
                "test",
            )

    @staticmethod
    async def _live(pool) -> list[str]:
        rows = await pool.fetch(
            "SELECT value FROM knowledge.facts WHERE entity = 'garden_club' "
            "AND attribute = 'meeting_place' AND invalidated_at IS NULL ORDER BY id",
        )
        return [r["value"] for r in rows]

    @pytest.mark.asyncio
    async def test_two_live_rows_writing_the_older_value_folds_to_one(self, pool):
        await self._two_live_rows(pool)
        result = await upsert_fact(
            "garden_club",
            "meeting_place",
            "Community hall annex",
            pool,
        )
        assert result == "updated"
        assert await self._live(pool) == ["Community hall annex"]

    @pytest.mark.asyncio
    async def test_two_live_rows_writing_the_newer_value_folds_to_one(self, pool):
        await self._two_live_rows(pool)
        result = await upsert_fact(
            "garden_club",
            "meeting_place",
            "Town library room",
            pool,
        )
        assert result == "updated"
        assert await self._live(pool) == ["Town library room"]

    @pytest.mark.asyncio
    async def test_two_live_rows_writing_a_third_value_leaves_exactly_one(self, pool):
        await self._two_live_rows(pool)
        result = await upsert_fact(
            "garden_club", "meeting_place", "third wording", pool
        )
        assert result == "updated"
        assert await self._live(pool) == ["third wording"]

    @pytest.mark.asyncio
    async def test_fold_keeps_the_matching_row_and_regrades_it_in_place(self, pool):
        await self._two_live_rows(pool)
        kept = await pool.fetchval(
            "SELECT id FROM knowledge.facts WHERE value = 'Community hall annex'",
        )
        result = await upsert_fact(
            "garden_club",
            "meeting_place",
            "Community hall annex",
            pool,
            confidence=0.8,
        )
        assert result == "updated"
        row = await pool.fetchrow(
            "SELECT id, confidence FROM knowledge.facts WHERE entity = 'garden_club' "
            "AND attribute = 'meeting_place' AND invalidated_at IS NULL",
        )
        assert row["id"] == kept  # created_at (recall's recency key) did not move
        assert row["confidence"] == pytest.approx(0.8)


# ─── Episode Storage ─────────────────────────────────────────────


def _episode(**kw):
    base = {"topics": [], "decisions": [], "summary": "", "emotional_tone": "neutral"}
    base.update(kw)
    return {"episode": base}


class TestStoreEpisode:
    @pytest.mark.asyncio
    async def test_valid_episode_stored(self, pool):
        eid = await store_episode(
            _episode(
                topics=["work"],
                summary="Talked about the launch.",
                emotional_tone="focused",
            ),
            "user:nicolas",
            pool,
            day=_dt.date(2026, 10, 8),
        )
        assert eid is not None
        row = await pool.fetchrow(
            "SELECT summary, emotional_tone FROM knowledge.episodes WHERE id = $1",
            eid,
        )
        assert row["summary"] == "Talked about the launch."
        assert row["emotional_tone"] == "focused"

    @pytest.mark.asyncio
    async def test_trivial_episode_returns_none(self, pool):
        eid = await store_episode(
            _episode(summary="Brief mechanical exchange."),
            "user:nicolas",
            pool,
            day=_dt.date(2026, 10, 8),
        )
        assert eid is None


# ─── record_episode tool ─────────────────────────────────────────


class TestRecordEpisodeTool:
    @pytest.mark.asyncio
    async def test_records_episode(self, pool):
        import tools.memory_write as mw

        mw.configure(pool=pool)
        out = await mw.handle_record_episode(
            summary="Worked through the memory rework.",
            topics=["memory"],
            emotional_tone="focused",
        )
        assert "recorded" in out
        row = await pool.fetchrow(
            "SELECT summary FROM knowledge.episodes ORDER BY id DESC LIMIT 1",
        )
        assert row["summary"] == "Worked through the memory rework."

    @pytest.mark.asyncio
    async def test_empty_episode_reports_not_recorded(self, pool):
        import tools.memory_write as mw

        mw.configure(pool=pool)
        out = await mw.handle_record_episode(summary="x", emotional_tone="neutral")
        assert "not recorded" in out

    @pytest.mark.asyncio
    async def test_recovers_topics_swallowed_by_scaffolding(self, pool):
        # A model can close summary with markup and write topics into the
        # string, so topics arrive empty and the markup would be stored.
        import tools.memory_write as mw

        mw.configure(pool=pool)
        out = await mw.handle_record_episode(
            summary=(
                "Ran the automated daily maintenance pass — wrote the diary file, "
                "corrected yesterday's index entry where needed, compressed the "
                "30/60-day boundary entries and deleted the 90-day one, confirmed no "
                "Life Event threshold was met, and rewrote CONTEXT.md around the new "
                "garden plan, the settled moving date, and the still-owed "
                "bike-repair story as the open thread.</summary>\n"
                '<parameter name="topics">["maintenance", "memory-upkeep", '
                '"context-refresh", "garden-plan", "moving-date", "bike-repair"]'
            ),
            emotional_tone="routine, quietly attentive",
        )
        assert "recorded" in out
        row = await pool.fetchrow(
            "SELECT summary, topics FROM knowledge.episodes ORDER BY id DESC LIMIT 1",
        )
        assert row["summary"].endswith("story as the open thread.")
        assert "<parameter" not in row["summary"]
        assert "</summary>" not in row["summary"]
        assert json.loads(row["topics"]) == [
            "maintenance",
            "memory-upkeep",
            "context-refresh",
            "garden-plan",
            "moving-date",
            "bike-repair",
        ]

    @pytest.mark.asyncio
    async def test_recovery_never_overwrites_supplied_arguments(self, pool):
        import tools.memory_write as mw

        mw.configure(pool=pool)
        await mw.handle_record_episode(
            summary=(
                'Talked through the gear order.</summary>\n<parameter name="topics">'
                '["swallowed"]'
            ),
            decisions=["buy the poles first"],
        )
        row = await pool.fetchrow(
            "SELECT topics, decisions FROM knowledge.episodes ORDER BY id DESC LIMIT 1",
        )
        assert json.loads(row["topics"]) == ["swallowed"]
        assert json.loads(row["decisions"]) == ["buy the poles first"]

    def test_clean_summary_is_untouched(self):
        import tools.memory_write as mw

        text = "They asked about the </summary> tag in their own note. No markup here."
        assert mw._split_scaffolding(text) == (text, {})

    @pytest.mark.asyncio
    async def test_string_topics_never_reach_the_store(self, pool):
        # Topics arriving as a string would be json.dumps'ed a second time in
        # store_episode. Dispatch reads only a JSON array string and refuses
        # every other string shape (a comma list, a Python list repr), so
        # jsonb_typeof(topics) = 'string' can no longer be stored.
        import tools.memory_write as mw
        from tools import ToolRegistry

        mw.configure(pool=pool)
        reg = ToolRegistry()
        reg.register(
            next(t for t in mw.TOOLS if t.name == "record_episode"), source="test"
        )

        out = await reg.execute(
            "record_episode",
            {
                "summary": "Planned the hiking routes.",
                "topics": '["trail map", "route planning"]',
            },
        )
        assert "recorded" in out["text"]
        row = await pool.fetchrow(
            "SELECT jsonb_typeof(topics) AS shape, topics FROM knowledge.episodes "
            "ORDER BY id DESC LIMIT 1",
        )
        assert row["shape"] == "array"
        assert json.loads(row["topics"]) == ["trail map", "route planning"]

        before = await pool.fetchval("SELECT COUNT(*) FROM knowledge.episodes")
        out = await reg.execute(
            "record_episode",
            {
                "summary": "Reviewed the content plan.",
                "topics": "recipes, groceries, meal-plan",  # a comma list
            },
        )
        assert "Error: Invalid arguments for 'record_episode'" in out["text"]
        assert "topics must be a JSON array" in out["text"]
        assert await pool.fetchval("SELECT COUNT(*) FROM knowledge.episodes") == before

        for shape in ("['trail map', 'route planning']",):  # a Python list repr
            out = await reg.execute(
                "record_episode",
                {"summary": "Planned the hiking routes.", "topics": shape},
            )
            assert "topics must be a JSON array" in out["text"]
        assert await pool.fetchval("SELECT COUNT(*) FROM knowledge.episodes") == before
