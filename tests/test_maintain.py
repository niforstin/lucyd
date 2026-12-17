"""Tests for the self-maintenance heartbeat.

Covers operations.handle_maintain (enablement gate, harvest, dispatch, brief
assembly, marker advance) and maintain_state (state round-trip, workspace diff, fact
diff, idle query). Boundaries mocked: process_message (the LLM turn), the
asyncpg pool (facts + idle queries), and memory.run_maintenance (mechanical
maintenance, exercised in its own suite). The filesystem is real (tmp_path).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import maintain_state
import memory
import operations as ops
from config import Config, Pronouns
from tests.test_deployment_layout import SAMPLE_DERIVED_PATHS, SAMPLE_DIARY_DIR
from tests.test_orchestrator import _make_daemon, _make_response, _provider_error
from tools.filesystem import tool_edit, tool_write


# ─── Fixtures ────────────────────────────────────────────────────


# The sample user's [user] pronouns and organization: the brief wording these tests pin uses them.
_HE = Pronouns("he", "him", "his")
_ORG = "Acme"


def _config(
    workspace: Path,
    data_dir: Path,
    *,
    enabled: bool = True,
    idle_minutes: int = 360,
    quiet_hours: int = 24,
    derived_paths: list[str] = SAMPLE_DERIVED_PATHS,
    embedding_model: str = "",
    window: int = 0,
) -> Config:
    """Minimal Config with the [maintain] section, tmp paths and a sample deployment's vault layout.

    No ``[models.embeddings]`` unless *embedding_model* names one, so the
    near-twin walk stays off in every test that does not ask for it. *window*
    is primary's ``max_context_tokens`` (0: none declared), which sizes the
    brief's conversation (``operations._conversation_budget``).
    """
    models: dict[str, Any] = {
        "primary": {
            "provider": "anthropic",
            "model": "m",
            "cost_per_mtok": [1.0, 1.0, 1.0, 1.0],
            **({"max_context_tokens": window} if window else {}),
        }
    }
    if embedding_model:
        models["embeddings"] = {
            "provider": "openai",
            "model": embedding_model,
            "base_url": "http://embed.test/v1",
        }
    return Config(
        {
            "agent": {"name": "Lucy", "workspace": str(workspace)},
            "user": {
                "name": "Nicolas",
                "timezone": "Europe/Vienna",
                "pronouns": "he/him/his",
                "organization": "Acme",
            },
            "models": models,
            "paths": {"data_dir": str(data_dir)},
            "maintain": {
                "enabled": enabled,
                "idle_minutes": idle_minutes,
                "quiet_hours": quiet_hours,
                "derived_paths": derived_paths,
            },
            "behavior": {"compaction": {"diary_dir": SAMPLE_DIARY_DIR}},
        }
    )


def _quiesce(workspace: Path, data_dir: Path, *, age_hours: float) -> None:
    """Age every workspace file past the marker, and set the marker *age_hours* old.

    Leaves the pass with genuinely nothing new: no file is newer than
    ``last_pass_at``, so ``changed_workspace_files`` comes back empty.
    """
    now = _dt.datetime.now(_dt.timezone.utc)
    marker = now - _dt.timedelta(hours=age_hours)
    stamp = (marker - _dt.timedelta(hours=1)).timestamp()
    for path in workspace.rglob("*.md"):
        os.utime(path, (stamp, stamp))
    maintain_state.save_last_pass(
        maintain_state.state_path(data_dir),
        started=marker,
        completed=marker,
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "workspace"
    (ws / "notes").mkdir(parents=True)
    (ws / "memory").mkdir(parents=True)
    (ws / "MAINTAIN.md").write_text("# protocol body\nRun your pass.")
    (ws / "MEMORY.md").write_text("memory")
    return ws


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


def _lock_factory() -> Any:
    """get_session_lock stand-in: returns a real asyncio.Lock per key."""
    locks: dict[str, asyncio.Lock] = {}

    def factory(key: str) -> asyncio.Lock:
        return locks.setdefault(key, asyncio.Lock())

    return factory


# Stamp for fact rows a test supplies without one — long before any span.
_OLD_FACT_STAMP = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)


def _routed_fetch(facts: list[dict[str, Any]], episodes: list[dict[str, Any]]) -> Any:
    """``pool.fetch`` stand-in that answers each of the brief's two queries.

    Fact rows carry ``created_at`` and ``stored_by`` like the real query's; a
    row given without them is stamped old and names no writer.
    """

    async def fetch(query: str, *_args: Any) -> list[dict[str, Any]]:
        if "knowledge.episodes" in query:
            return episodes
        return [
            {"created_at": _OLD_FACT_STAMP, "stored_by": None, **row} for row in facts
        ]

    return fetch


def _pool(
    *,
    facts: list[dict[str, str]] | None = None,
    episodes: list[dict[str, Any]] | None = None,
    last_user_epoch: float | None = None,
) -> AsyncMock:
    """Pool stub: fetch → facts / episodes rows by query, fetchval → last-user epoch."""
    pool = AsyncMock()
    pool.fetch = AsyncMock(
        side_effect=_routed_fetch(list(facts or []), list(episodes or []))
    )
    pool.fetchval = AsyncMock(return_value=last_user_epoch)
    return pool


def _fact_clock_pool(last_user_epoch: float | None = None) -> AsyncMock:
    """Pool stub whose fact query honours the ``since`` cutoff it is given.

    ``_pool`` returns a fixed row list regardless of the cutoff, which is fine
    for shape assertions but cannot exercise the watermark. This one stamps each
    fact as it is added and filters on the cutoff the way the real query does,
    so a test can write a fact *during* a pass and assert the next fire doesn't
    see it.
    """
    created: list[tuple[_dt.datetime, dict[str, str]]] = []

    async def fetch(query: str, since: Any, *_args: Any) -> list[dict[str, Any]]:
        if "knowledge.episodes" in query:
            return []
        return [
            {"stored_by": None, **row, "created_at": stamp}
            for stamp, row in created
            if stamp > since
        ]

    pool = AsyncMock()
    pool.fetch = AsyncMock(side_effect=fetch)
    pool.fetchval = AsyncMock(return_value=last_user_epoch)
    pool.created_facts = created
    return pool


def _writes_fact(pool: AsyncMock, entity: str, attribute: str, value: str) -> Any:
    """process_message side effect: the pass writes a fact during its own run."""

    async def side_effect(**_kwargs: Any) -> bool:
        pool.created_facts.append(
            (
                _dt.datetime.now(_dt.timezone.utc),
                {"entity": entity, "attribute": attribute, "value": value},
            )
        )
        return True  # the turn completed

    return side_effect


def _writes_vault_notes(workspace: Path) -> Any:
    """process_message side effect: the pass develops the vault during its run."""

    async def side_effect(**_kwargs: Any) -> bool:
        (workspace / "notes" / "alpine-hiking.md").write_text("§12 gear")
        (workspace / "notes" / "index.md").write_text("- [[alpine-hiking]]")
        return True  # the turn completed

    return side_effect


def _touch_after_pass(path: Path) -> None:
    """Stamp *path* one second past now — past any completion instant just written.

    Linux stamps file mtimes off the coarse tick clock, so a write microseconds
    after a pass can carry an mtime microseconds *before* its completion
    instant; explicit is what keeps these tests off the tick.
    """
    when = _dt.datetime.now(_dt.timezone.utc).timestamp() + 1.0
    os.utime(path, (when, when))


def _session_mgr(contacts: list[str] | None = None) -> AsyncMock:
    """SessionManager stub: list_contacts → given contacts (none by default, so
    the harvest finds no user session and the pass runs without harvesting)."""
    mgr = AsyncMock()
    mgr.list_contacts = AsyncMock(return_value=contacts or [])
    return mgr


# ─── Pass dispatch (enablement) ──────────────────────────────────


class TestPassEnablement:
    @pytest.mark.asyncio
    async def test_first_pass_dispatches(self, workspace, data_dir):
        """No prior marker → the pass dispatches (treated as first pass)."""
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        # Every workspace file is unharvested when there is no marker to diff
        # against, so this dispatches on substance — not on the absent marker.
        assert result["trigger"] == "substance"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disabled_runs_mechanical_only(self, workspace, data_dir):
        """maintain_enabled=False → mechanical maintenance only, no dispatch."""
        pm = AsyncMock()
        with patch(
            "operations.run_maintenance", AsyncMock(return_value=({"facts": 3}, []))
        ) as rm:
            result = await ops.handle_maintain(
                _config(workspace, data_dir, enabled=False),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "disabled"
        assert result["maintenance"]["facts"] == 3
        rm.assert_awaited_once()
        pm.assert_not_awaited()


# ─── Dispatch shape ──────────────────────────────────────────────


class TestDispatch:
    @pytest.mark.asyncio
    async def test_dispatch_envelope(self, workspace, data_dir):
        """The pass is a silent system:maintenance turn in its own session."""
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        kwargs = pm.await_args.kwargs
        assert kwargs["sender"] == "maintenance"
        assert kwargs["talker"] == "system"
        assert kwargs["reply_to"] == "silent"
        assert kwargs["session_key"] == "system:maintenance"
        assert kwargs["trace_id"]

    @pytest.mark.asyncio
    async def test_brief_includes_protocol_body(self, workspace, data_dir):
        """MAINTAIN.md contents are carried in the brief text."""
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        text = pm.await_args.kwargs["text"]
        assert "# protocol body" in text
        assert "Run your pass." in text

    @pytest.mark.asyncio
    async def test_brief_header_fields(self, workspace, data_dir):
        """Header carries last-pass marker, ledger path, and idle line."""
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        text = pm.await_args.kwargs["text"]
        assert "Last pass: never (first pass)" in text
        assert "LEDGER.md" in text
        assert "Nicolas has no messages on record yet." in text

    @pytest.mark.asyncio
    async def test_idle_line_minutes_and_hours(self, workspace, data_dir):
        """Idle line renders minutes under an hour, hours above."""
        import time as _t

        now = _t.time()
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir, idle_minutes=10),
                _pool(last_user_epoch=now - 1800),
                None,  # 30 min ago (>= 10m gate)
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert "minutes ago" in pm.await_args.kwargs["text"]

    @pytest.mark.asyncio
    async def test_idle_line_reports_the_user_not_the_diary_cron(
        self, workspace, data_dir
    ):
        """The gate reads the inclusive measure; the brief renders the honest one.

        The shape: the diary cron's role='user' row is 2.2 h old, the
        user's real last message is 8 days old. The 30-min gate must still pass
        (assessed semantics), but the rendered line must say 8 days — with one
        measure for both, the brief could never report more than ~20 h of
        silence however long the user was actually gone.
        """
        import time as _t

        now = _t.time()

        async def fetchval(query: str, *args: Any) -> float:
            if "synthetic" in query:  # the honest measure excludes marked rows
                return now - 8 * 24 * 3600.0  # the user's real last message: 8 days ago
            return now - 7800.0  # newest role='user' row: the nightly cron

        pool = AsyncMock()
        pool.fetch = AsyncMock(return_value=[])
        pool.fetchval = AsyncMock(side_effect=fetchval)
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, idle_minutes=10),
                pool,
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        text = pm.await_args.kwargs["text"]
        assert "Nicolas last messaged 192.0 hours ago." in text
        assert "2.2 hours ago" not in text

    @pytest.mark.asyncio
    async def test_missing_protocol_skips_pass(self, workspace, data_dir):
        """MAINTAIN.md absent → skip LLM pass, mechanical still ran."""
        (workspace / "MAINTAIN.md").unlink()
        pm = AsyncMock()
        with patch(
            "operations.run_maintenance", AsyncMock(return_value=({"facts": 0}, []))
        ) as rm:
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped"
        assert result["reason"] == "MAINTAIN.md missing"
        rm.assert_awaited_once()
        pm.assert_not_awaited()


# ─── Idle gate (no reach-out mid-conversation) ───────────────────


class TestIdleGate:
    @pytest.mark.asyncio
    async def test_skips_when_user_active(self, workspace, data_dir):
        """User messaged within idle_minutes → LLM pass skipped (so no proactive
        message can interrupt an active exchange); mechanical maintenance ran."""
        import time as _t

        pm = AsyncMock()
        with patch(
            "operations.run_maintenance", AsyncMock(return_value=({"facts": 0}, []))
        ) as rm:
            result = await ops.handle_maintain(
                _config(workspace, data_dir),  # idle_minutes=360
                _pool(last_user_epoch=_t.time() - 90),
                None,  # 1.5 min ago
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_user_active"
        assert result["idle_minutes"] < 360
        rm.assert_awaited_once()  # mechanical maintenance still ran
        pm.assert_not_awaited()  # no LLM pass, no reach-out

    @pytest.mark.asyncio
    async def test_runs_once_idle_exceeds_threshold(self, workspace, data_dir):
        """Idle past the threshold → the pass dispatches normally."""
        import time as _t

        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, idle_minutes=10),
                _pool(last_user_epoch=_t.time() - 1800),
                None,  # 30 min >= 10m
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_runs_when_no_user_messages(self, workspace, data_dir):
        """idle None (no user messages on record) → nothing to interrupt, so the
        pass still runs to tend memory."""
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()


# ─── Substance gate (quiet fires cost real tokens) ───────────────


class TestSubstanceGate:
    """A fire with nothing new runs at most once per ``quiet_hours``.

    Anything real — unharvested conversation, new facts, fact conflicts, or a
    workspace edit the agent did not write itself — bypasses the gate.
    """

    @pytest.mark.asyncio
    async def test_skips_when_nothing_new_inside_window(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=6)
        pm = AsyncMock()
        with patch(
            "operations.run_maintenance", AsyncMock(return_value=({"facts": 0}, []))
        ) as rm:
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_nothing_new"
        assert result["hours_since_last_pass"] == pytest.approx(6, abs=0.2)
        rm.assert_awaited_once()  # mechanical maintenance still ran
        pm.assert_not_awaited()  # no LLM pass — this is the saving

    @pytest.mark.asyncio
    async def test_runs_once_quiet_window_elapsed(self, workspace, data_dir):
        """Past the window the empty fire runs anyway — the gate bounds how long
        a quiet stretch waits for a pass, it never drops the pass."""
        _quiesce(workspace, data_dir, age_hours=25)
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_quiet_allowance_pass_is_labelled_as_such(self, workspace, data_dir):
        """The once-per-window empty pass and a real one both close `ran` with
        self-authored `changed_files`; only `trigger` separates them."""
        _quiesce(workspace, data_dir, age_hours=25)
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "quiet_allowance"

    @pytest.mark.asyncio
    async def test_substantive_pass_is_labelled_substance(self, workspace, data_dir):
        """A fact conflict is real work, so the pass ran on substance — not on
        the elapsed window, even though the window had also elapsed."""
        _quiesce(workspace, data_dir, age_hours=25)
        with patch(
            "operations.run_maintenance",
            AsyncMock(
                return_value=(
                    {},
                    [
                        {
                            "entity": "nicolas",
                            "attribute": "city",
                            "id1": 1,
                            "val1": "Porto",
                            "id2": 2,
                            "val2": "Wels",
                        }
                    ],
                )
            ),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"

    @pytest.mark.asyncio
    async def test_partial_marker_is_labelled_no_prior_pass(self, workspace, data_dir):
        """`last_pass_at` and `last_pass_completed_at` are read independently, so a
        half-written marker leaves a real diff with no cadence instant behind it."""
        _quiesce(workspace, data_dir, age_hours=25)
        path = maintain_state.state_path(data_dir)
        payload = json.loads(path.read_text(encoding="utf-8"))
        del payload["last_pass_at"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "no_prior_pass"

    @pytest.mark.asyncio
    async def test_marker_and_watermark_untouched_when_skipped(
        self, workspace, data_dir
    ):
        """A skipped fire consumes nothing: the marker must not advance, or the
        quiet window would restart on every fire and never elapse."""
        _quiesce(workspace, data_dir, age_hours=6)
        path = maintain_state.state_path(data_dir)
        before = path.read_text(encoding="utf-8")
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert path.read_text(encoding="utf-8") == before

    @pytest.mark.asyncio
    async def test_self_authored_writes_do_not_count_as_new(self, workspace, data_dir):
        """The agent's own ledger and the nightly diary's rewrites say only that a pass
        ran — they must not re-arm the gate into a full pass every fire."""
        _quiesce(workspace, data_dir, age_hours=6)
        (workspace / "LEDGER.md").write_text("## Pass N\nquiet")
        (workspace / "MEMORY.md").write_text("rolling index, rewritten by /compact")
        (workspace / "notes" / "diaries").mkdir(parents=True, exist_ok=True)
        (workspace / "notes" / "diaries" / "2026-08-02.md").write_text("today's diary")
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_nothing_new"
        pm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_vault_edit_wakes_a_deployment_that_lists_no_derived_paths(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        """Without [maintain] derived_paths nothing is derived output: an edit to
        another deployment's ``notes/sales.md`` is new material and dispatches."""
        _quiesce(workspace, data_dir, age_hours=6)
        (workspace / "notes" / "sales.md").write_text("new lead from the fair")
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, derived_paths=[]),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_skip_record_names_the_files_the_gate_dropped(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        """A skip carries the changed list, so the narrowing stays auditable.

        The gate drops the keeper's derived vault output, which is what makes
        the skip correct here — but "nothing new" alone reads identically to a
        gate that swallowed a drop of the user's. The record has to name what it saw.
        """
        _quiesce(workspace, data_dir, age_hours=6)
        (workspace / "notes" / "artifacts").mkdir(parents=True, exist_ok=True)
        (workspace / "notes" / "offer.md").write_text("keeper rewrote this")
        (workspace / "notes" / "artifacts" / "newsletter-de.md").write_text("built")
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_nothing_new"
        assert sorted(result["changed_files"]) == [
            "notes/artifacts/newsletter-de.md",
            "notes/offer.md",
        ]
        pm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_vault_note_bypasses_gate(self, workspace, data_dir):
        """A note the user dropped into the vault over the NFS/SMB share is real
        new input and must wake a full pass immediately."""
        _quiesce(workspace, data_dir, age_hours=1)
        (workspace / "notes" / "idea-from-nicolas.md").write_text("thought i had")
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_new_facts_bypass_gate(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=1)
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(
                    facts=[{"entity": "nicolas", "attribute": "a", "value": "v"}],
                    last_user_epoch=None,
                ),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fact_conflicts_bypass_gate(self, workspace, data_dir):
        """Mechanical maintenance found contradicting facts — that is exactly the
        material step 4 exists to tend, so it must not be gated away."""
        _quiesce(workspace, data_dir, age_hours=1)
        pm = AsyncMock()
        with patch(
            "operations.run_maintenance",
            AsyncMock(
                return_value=(
                    {},
                    [
                        {
                            "entity": "nicolas",
                            "attribute": "city",
                            "id1": 1,
                            "val1": "Porto",
                            "id2": 2,
                            "val2": "Wels",
                        }
                    ],
                )
            ),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_quiet_hours_zero_disables_gate(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=1)
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, quiet_hours=0),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "gate_disabled"
        pm.assert_awaited_once()


class TestSubstanceGateAgentOnlySpan:
    """A span holding only the agent's own outbound is context, not conversation.

    A scheduled reach-out lands in the user session as a synthetic anchor row
    plus the agent's row (``SessionManager.append_outbound_to_user``), and
    ``serialize_messages`` keeps agent rows on purpose — so the span is
    non-empty text, and a gate that counted it would dispatch a paid full pass
    that harvests the agent's own message back. Such a span must not count as
    conversation, and must stay unconsolidated so a later reply is harvested
    together with the reach-out that prompted it.
    """

    _REACHOUT_SPAN: list[dict[str, Any]] = [
        {
            "role": "user",
            "synthetic": True,
            "content": "[external trigger: agent acted on a scheduled task and "
            "sent you the following message]",
        },
        {"role": "agent", "text": "hey — how did the meeting with Miller go?"},
    ]

    @staticmethod
    def _mgr_with_session(messages: list[dict[str, Any]]) -> AsyncMock:
        session = AsyncMock()
        session.id = "sess-user"
        session.compaction_count = 0
        session.messages = messages
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        return mgr

    @staticmethod
    def _unharvested_pool() -> AsyncMock:
        """Pool with no consolidation_state row — the whole span is unprocessed."""
        pool = _pool(last_user_epoch=None)
        pool.fetchrow = AsyncMock(return_value=None)
        return pool

    @pytest.mark.asyncio
    async def test_reachout_only_span_does_not_dispatch(self, workspace, data_dir):
        """Inside the quiet window an agent-only span is not substance, and the
        watermark stays put — a later reply must be harvested together with
        the reach-out that prompted it."""
        _quiesce(workspace, data_dir, age_hours=6)
        pm = AsyncMock()
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                self._unharvested_pool(),
                None,
                self._mgr_with_session(list(self._REACHOUT_SPAN)),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_nothing_new"
        pm.assert_not_awaited()
        mock_update.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reply_alongside_reachout_is_substance(self, workspace, data_dir):
        """The next real reply dispatches, and the harvest brief still carries
        the agent's reach-out as context — the whole span, not just the user's row."""
        _quiesce(workspace, data_dir, age_hours=6)
        pool = self._unharvested_pool()
        pm = AsyncMock()
        span = list(self._REACHOUT_SPAN) + [
            {"role": "user", "content": "went well! tell you tonight"},
        ]
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                self._mgr_with_session(span),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"
        brief = pm.await_args.kwargs["text"]
        assert "how did the meeting with Miller go?" in brief
        assert "went well! tell you tonight" in brief
        mock_update.assert_awaited_once_with("sess-user", 0, 3, pool)

    @pytest.mark.asyncio
    async def test_quiet_allowance_still_reachable_and_consumes_span(
        self, workspace, data_dir
    ):
        """Past the window the empty pass still runs (MAINTAIN.md step 7's
        check-in), carries the reach-out as context, and consumes the span."""
        _quiesce(workspace, data_dir, age_hours=25)
        pool = self._unharvested_pool()
        pm = AsyncMock()
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                self._mgr_with_session(list(self._REACHOUT_SPAN)),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "quiet_allowance"
        brief = pm.await_args.kwargs["text"]
        assert "how did the meeting with Miller go?" in brief
        mock_update.assert_awaited_once_with("sess-user", 0, 2, pool)

    @pytest.mark.asyncio
    async def test_unmarked_user_row_still_counts_as_conversation(
        self, workspace, data_dir
    ):
        """Rows persisted before the synthetic marker existed carry no key and
        keep counting as the user — a false positive costs one pass, a false
        negative would sit on a real reply."""
        _quiesce(workspace, data_dir, age_hours=6)
        pm = AsyncMock()
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch("consolidation.update_consolidation_state", new_callable=AsyncMock),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                self._unharvested_pool(),
                None,
                self._mgr_with_session(
                    [{"role": "user", "content": "old row without the marker"}]
                ),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"


class TestPassOwnOutputDoesNotWakeTheNext:
    """A pass's own writes land *during* its run, so they must not re-arm the gate.

    The marker is stamped at completion for exactly this reason: facts the pass
    writes, and vault notes it develops per MAINTAIN.md step 6, are both stamped
    before it finishes. Diffing the next fire against the *start* instant would
    show them back to it as new material and buy a full reasoning pass with
    nothing in it.
    """

    @pytest.mark.asyncio
    async def test_fact_written_by_the_pass_does_not_wake_the_next(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        """Pass writes a fact mid-run → next fire inside the window stays gated."""
        _quiesce(workspace, data_dir, age_hours=25)
        pool = _fact_clock_pool()
        pm = AsyncMock(side_effect=_writes_fact(pool, "nicolas", "hobby", "camping"))

        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            first = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert first["outcome"] == "ran"
        assert first["new_facts"] == 0  # the fact did not exist yet

        pm_next = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            second = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm_next,
                _lock_factory(),
            )
        assert second["outcome"] == "skipped_nothing_new"
        pm_next.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_vault_notes_written_by_the_pass_do_not_wake_the_next(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        """Pass develops the vault (MAINTAIN.md step 6) → next fire stays gated.

        ``notes/<topic>.md`` and ``notes/index.md`` are deliberately outside
        ``_SELF_AUTHORED`` — that deny-list must keep letting the user's own
        vault drops through — so only the completion watermark can tell the
        pass's own development work from new input.
        """
        _quiesce(workspace, data_dir, age_hours=25)
        pool = _fact_clock_pool()
        pm = AsyncMock(side_effect=_writes_vault_notes(workspace))

        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            first = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert first["outcome"] == "ran"

        pm_next = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            second = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm_next,
                _lock_factory(),
            )
        assert second["outcome"] == "skipped_nothing_new"
        pm_next.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_user_vault_drop_after_a_pass_still_wakes_the_next(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        """The case the deny-list exists to protect must survive the fix.

        A note the user drops over the NFS/SMB share lands *after* the previous
        pass finished, so it is past the watermark and still bypasses the gate.
        """
        _quiesce(workspace, data_dir, age_hours=25)
        pool = _fact_clock_pool()

        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            first = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert first["outcome"] == "ran"

        # Drop the note a second past the pass, set explicitly. Linux stamps
        # file mtimes off the coarse tick clock (CONFIG_HZ=250 here → up to 4 ms
        # behind `datetime.now`), so a note written microseconds after the pass
        # can carry an mtime microseconds *before* the completion instant. That
        # skew is immaterial against a pass that runs for tens of seconds, but
        # it would make this test race the tick.
        note = workspace / "notes" / "idea-from-nicolas.md"
        note.write_text("thought i had")
        dropped_at = _dt.datetime.now(_dt.timezone.utc).timestamp() + 1.0
        os.utime(note, (dropped_at, dropped_at))

        pm_next = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            second = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm_next,
                _lock_factory(),
            )
        assert second["outcome"] == "ran"
        assert "notes/idea-from-nicolas.md" in second["changed_files"]
        pm_next.assert_awaited_once()


class TestExternallyChanged:
    def test_drops_self_authored_and_keeps_the_rest(self):
        assert maintain_state.externally_changed(
            [
                "MEMORY.md",
                "CONTEXT.md",
                "LEDGER.md",
                "notes/diaries/2026-08-02.md",
                "notes/idea-from-nicolas.md",
                "USER.md",
            ],
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
        ) == ["notes/idea-from-nicolas.md", "USER.md"]

    def test_empty_when_only_self_authored(self):
        assert (
            maintain_state.externally_changed(
                ["MEMORY.md", "notes/diaries/2026-08-01.md"],
                frozenset(),
                diary_dir=SAMPLE_DIARY_DIR,
            )
            == []
        )

    def test_the_configured_diary_dir_is_the_agents(self):
        """[behavior.compaction] diary_dir names the agent's diary files, whatever the layout."""
        assert maintain_state.externally_changed(
            [
                "journal/2026-09-19.md",
                "journal/2026/09-19.md",
                "notes/diaries/2026-09-19.md",
                "journal.md",
            ],
            frozenset(),
            diary_dir="journal",
        ) == ["notes/diaries/2026-09-19.md", "journal.md"]

    def test_keeper_output_still_counts_as_written_by_someone_else(self):
        """The brief names it; only the gate (below) drops it."""
        assert maintain_state.externally_changed(
            ["notes/offer.md", "notes/artifacts/newsletter-de.md"],
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
        ) == ["notes/offer.md", "notes/artifacts/newsletter-de.md"]


class TestSubstantiveChanges:
    """What the substance gate reads: written by someone else AND workable.

    A deployment can hand its vault to a keeper that rewrites department
    notes and artifacts every half hour from material the agent has already
    seen, and a pass dispatched on that churn buys nothing. The user's own
    drops still wake the agent immediately.
    """

    def test_drops_the_keepers_derived_vault_output(self):
        assert (
            maintain_state.substantive_changes(
                [
                    "notes/offer.md",
                    "notes/finance.md",
                    "notes/nicolas.md",
                    "notes/artifacts/newsletter-de.md",
                    "notes/nicolas/hiking.md",
                ],
                frozenset(),
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=SAMPLE_DERIVED_PATHS,
            )
            == []
        )

    def test_keeps_the_users_drop_zone(self):
        assert maintain_state.substantive_changes(
            [
                "notes/input/newsletter-brief.md",
                "notes/offer.md",
            ],
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            derived_paths=SAMPLE_DERIVED_PATHS,
        ) == ["notes/input/newsletter-brief.md"]

    def test_the_keepers_index_rebuild_alone_is_not_new_material(self):
        """A changed list of a keeper run that rebuilt its index.

        The keeper rebuilds index.md on every working run, and the user's
        answers on it are filed by the keeper into the department notes, so its
        only substantive entry is one "Built recently" line: a paid pass would
        write only its ledger line.
        """
        index_rebuild = [
            "CONTEXT.md",
            "MEMORY.md",
            "notes/artifacts/report-draft-de.md",
            "notes/artifacts/newsletter-de.md",
            "notes/index.md",
            "notes/diaries/2026-09-30.md",
            "notes/sales.md",
        ]
        assert (
            maintain_state.substantive_changes(
                index_rebuild,
                frozenset(),
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=SAMPLE_DERIVED_PATHS,
            )
            == []
        )

    def test_keeps_a_stray_top_level_note(self):
        """RULES.md: a top-level file outside the Layout table IS input."""
        assert maintain_state.substantive_changes(
            ["notes/dump-from-the-phone.md"],
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            derived_paths=SAMPLE_DERIVED_PATHS,
        ) == ["notes/dump-from-the-phone.md"]

    def test_still_drops_the_agents_own_files(self):
        assert maintain_state.substantive_changes(
            [
                "MEMORY.md",
                "CONTEXT.md",
                "LEDGER.md",
                "notes/diaries/2026-09-16.md",
                "USER.md",
            ],
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            derived_paths=SAMPLE_DERIVED_PATHS,
        ) == ["USER.md"]

    def test_a_vault_half_collapses_but_the_pass_still_runs(self):
        """A changed list that mixes keeper churn with instruction files.

        A pass like this is not woken by keeper churn alone: the same list
        carries AGENTS.md, MAINTAIN.md and TOOLS.md, rewritten by the operator,
        and a MAINTAIN.md can say "an instruction file changed → read what
        moved". This pass has to run. What the gate removes is the vault paths
        it also drags in — the half that could dispatch a pass on its own on a
        day when nothing else moved.
        """
        mixed = [
            "AGENTS.md",
            "CONTEXT.md",
            "LEDGER.md",
            "MAINTAIN.md",
            "MEMORY.md",
            "TOOLS.md",
            "notes/admin.md",
            "notes/artifacts/supplier-email-de.md",
            "notes/artifacts/talk-scripts-de.md",
            "notes/assets/how-to/agent-prompts.md",
            "notes/company.md",
            "notes/finance.md",
            "notes/index.md",
            "notes/diaries/2026-09-16.md",
            "notes/marketing.md",
            "notes/nicolas.md",
            "notes/nicolas/gear-reference.md",
            "notes/offer.md",
            "notes/sales.md",
            "notes/tech.md",
            "notes/workshops.md",
        ]
        assert maintain_state.substantive_changes(
            mixed,
            frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            derived_paths=SAMPLE_DERIVED_PATHS,
        ) == ["AGENTS.md", "MAINTAIN.md", "TOOLS.md"]

    def test_configured_derived_paths_decide_what_is_derived(self):
        """[maintain] derived_paths: a file by exact path, a directory by its trailing /."""
        assert maintain_state.substantive_changes(
            [
                "vault/sales.md",
                "vault/built/deck.md",
                "vault/built/2026/q3.md",
                "vault/sales/old.md",
                "vault/built.md",
                "notes/offer.md",
                "notes/artifacts/newsletter-de.md",
                "journal/2026-09-19.md",
            ],
            frozenset(),
            diary_dir="journal",
            derived_paths=["vault/sales.md", "vault/built/"],
        ) == [
            "vault/sales/old.md",
            "vault/built.md",
            "notes/offer.md",
            "notes/artifacts/newsletter-de.md",
        ]

    def test_no_derived_paths_leaves_every_external_change_material(self):
        changed = [
            "notes/offer.md",
            "notes/artifacts/newsletter-de.md",
            "notes/nicolas/x.md",
        ]
        assert (
            maintain_state.substantive_changes(
                changed,
                frozenset(),
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=[],
            )
            == changed
        )

    def test_a_keeper_only_run_dispatches_nothing(self):
        """The shape the change is actually for: a half-hourly keeper run."""
        assert (
            maintain_state.substantive_changes(
                [
                    "notes/offer.md",
                    "notes/finance.md",
                    "notes/artifacts/newsletter-de.md",
                    "LEDGER.md",
                    "notes/diaries/2026-09-17.md",
                ],
                frozenset(),
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=SAMPLE_DERIVED_PATHS,
            )
            == []
        )


class TestUserSilentSince:
    """Nothing from the user after *since*: no newer message, no file they wrote."""

    @staticmethod
    def _setup(tmp_path: Path) -> tuple[Path, Path, Path, _dt.datetime]:
        ws = tmp_path / "ws"
        (ws / "notes" / "personal-daily").mkdir(parents=True)
        (ws / "memory").mkdir()
        (ws / "notes" / "diaries").mkdir(parents=True, exist_ok=True)
        watermark = maintain_state.user_watermark_path(tmp_path)
        record = maintain_state.self_writes_path(tmp_path)
        since = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=24)
        return ws, watermark, record, since

    @staticmethod
    def _write_at(path: Path, when: _dt.datetime) -> None:
        path.write_text("x")
        os.utime(path, (when.timestamp(), when.timestamp()))

    def test_silent_when_only_the_agents_own_files_moved(self, tmp_path):
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since - _dt.timedelta(days=3))
        # The previous diary turn wrote its three files seconds before its own
        # discard event; the noon maintenance pass wrote its ledger. Nothing
        # else moved, so the user is silent.
        self._write_at(ws / "MEMORY.md", since - _dt.timedelta(seconds=46))
        self._write_at(
            ws / "notes" / "diaries" / "2026-09-08.md",
            since - _dt.timedelta(seconds=46),
        )
        self._write_at(ws / "CONTEXT.md", since - _dt.timedelta(seconds=6))
        self._write_at(ws / "LEDGER.md", since + _dt.timedelta(hours=8))
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is True
        )

    def test_not_silent_when_the_user_messaged_after(self, tmp_path):
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since + _dt.timedelta(hours=10))
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )

    def test_not_silent_when_the_users_daily_note_is_newer(self, tmp_path):
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since - _dt.timedelta(days=3))
        self._write_at(
            ws / "notes" / "personal-daily" / "2026-09-09.md",
            since + _dt.timedelta(hours=12),
        )
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )

    def test_not_silent_when_an_identity_file_changed(self, tmp_path):
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since - _dt.timedelta(days=3))
        self._write_at(ws / "AGENTS.md", since + _dt.timedelta(hours=2))
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )

    @pytest.mark.parametrize("name", ["MAINTAIN.md", "TOOLS.md"])
    def test_silent_when_only_the_pass_protocol_or_the_tool_catalog_moved(
        self, tmp_path, name
    ):
        # A changelog line in MAINTAIN.md at every noon and nothing from the
        # user would otherwise read as news every quiet night.
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since - _dt.timedelta(days=3))
        self._write_at(ws / name, since + _dt.timedelta(hours=8))
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is True
        )

    def test_not_silent_when_a_department_note_moved(self, tmp_path):
        # The user's input note is trashed once filed; the department note it was
        # filed into is the only trace it leaves.
        ws, wm, record, since = self._setup(tmp_path)
        maintain_state.record_user_message(wm, since - _dt.timedelta(days=3))
        self._write_at(ws / "notes" / "company.md", since + _dt.timedelta(hours=8))
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )

    def test_missing_watermark_is_not_silence(self, tmp_path):
        ws, wm, record, since = self._setup(tmp_path)
        assert (
            maintain_state.user_silent_since(
                ws, wm, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )


class TestOwnWrites:
    """A file exactly as the agent's own write/edit left it is the agent's own.

    The name rules (``_SELF_AUTHORED``) cover what its scheduled passes write;
    USER.md and its ``notes/input/`` drops are its own only when it wrote them,
    so those are read off the own-write record its ``write``/``edit`` keep.
    """

    @staticmethod
    def _agent(tmp_path: Path, agent_fs: Any) -> tuple[Path, Path]:
        ws = tmp_path / "ws"
        (ws / "notes" / "input").mkdir(parents=True)
        (ws / "USER.md").write_text("# User\n")
        agent_fs(ws, tmp_path / "data")
        return ws, maintain_state.self_writes_path(tmp_path / "data")

    @staticmethod
    def _edited_later_by_someone_else(path: Path) -> None:
        path.write_text("the user's version")
        later = _dt.datetime.now(_dt.timezone.utc).timestamp() + 5.0
        os.utime(path, (later, later))

    @staticmethod
    def _agent_writes(ws: Path) -> None:
        assert tool_write(
            str(ws / "notes" / "input" / "idea.md"), "an idea"
        ).startswith("Written")
        assert tool_edit(
            str(ws / "USER.md"), "# User", "# User\n- moved to Porto"
        ).startswith("Edited")

    def test_the_agents_own_writes_are_neither_external_nor_substantive(
        self,
        tmp_path: Path,
        agent_fs: Any,
    ) -> None:
        ws, record = self._agent(tmp_path, agent_fs)
        since = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=1)
        self._agent_writes(ws)
        changed = maintain_state.changed_workspace_files(ws, since)
        assert changed == ["USER.md", "notes/input/idea.md"]
        own = maintain_state.own_writes(ws, record, changed)
        assert own == {"USER.md", "notes/input/idea.md"}
        assert (
            maintain_state.externally_changed(changed, own, diary_dir=SAMPLE_DIARY_DIR)
            == []
        )
        assert (
            maintain_state.substantive_changes(
                changed,
                own,
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=SAMPLE_DERIVED_PATHS,
            )
            == []
        )

    def test_an_edit_after_the_agents_is_someone_elses_again(
        self,
        tmp_path: Path,
        agent_fs: Any,
    ) -> None:
        ws, record = self._agent(tmp_path, agent_fs)
        since = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=1)
        self._agent_writes(ws)
        self._edited_later_by_someone_else(ws / "USER.md")
        self._edited_later_by_someone_else(ws / "notes" / "input" / "idea.md")
        changed = maintain_state.changed_workspace_files(ws, since)
        own = maintain_state.own_writes(ws, record, changed)
        assert own == frozenset()
        assert (
            maintain_state.externally_changed(changed, own, diary_dir=SAMPLE_DIARY_DIR)
            == changed
        )
        assert (
            maintain_state.substantive_changes(
                changed,
                own,
                diary_dir=SAMPLE_DIARY_DIR,
                derived_paths=SAMPLE_DERIVED_PATHS,
            )
            == changed
        )

    def test_user_silent_since_holds_after_only_the_agents_own_write(
        self,
        tmp_path: Path,
        agent_fs: Any,
    ) -> None:
        ws, record = self._agent(tmp_path, agent_fs)
        watermark = maintain_state.user_watermark_path(tmp_path / "data")
        since = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=24)
        maintain_state.record_user_message(watermark, since - _dt.timedelta(days=3))
        self._agent_writes(ws)
        assert (
            maintain_state.user_silent_since(
                ws, watermark, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is True
        )
        self._edited_later_by_someone_else(ws / "notes" / "input" / "idea.md")
        assert (
            maintain_state.user_silent_since(
                ws, watermark, record, since, diary_dir=SAMPLE_DIARY_DIR
            )
            is False
        )

    def test_the_record_survives_a_new_process(
        self, tmp_path: Path, agent_fs: Any
    ) -> None:
        """The nightly diary turn writes; the user's next message may land after a deploy."""
        ws, record = self._agent(tmp_path, agent_fs)
        self._agent_writes(ws)
        probe = (
            "import sys; from pathlib import Path; import maintain_state; "
            "print(sorted(maintain_state.own_writes("
            "Path(sys.argv[1]), Path(sys.argv[2]), ['USER.md', 'notes/input/idea.md'])))"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe, str(ws), str(record)],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == "['USER.md', 'notes/input/idea.md']"


class TestTheAgentsOwnEditDoesNotWakeAPass:
    """The substance gate, end to end.

    The nightly diary turn appends a Life Event to USER.md; measured on mtime
    alone, the next fire would read that as someone else's edit and dispatch a
    paid pass past ``quiet_hours`` on it.
    """

    @staticmethod
    async def _fire(
        workspace: Path, data_dir: Path
    ) -> tuple[dict[str, Any], AsyncMock]:
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        return result, pm

    @staticmethod
    def _agent_life_event(
        workspace: Path, data_dir: Path, agent_fs: Any, *, age_hours: float
    ) -> None:
        (workspace / "USER.md").write_text("# User\n")
        _quiesce(workspace, data_dir, age_hours=age_hours)
        agent_fs(workspace, data_dir)
        assert tool_edit(
            str(workspace / "USER.md"),
            "# User",
            "# User\n## Life Events\n- moved to Porto",
        ).startswith("Edited")

    @pytest.mark.asyncio
    async def test_the_agents_own_edit_leaves_a_quiet_fire_quiet(
        self,
        workspace: Path,
        data_dir: Path,
        agent_fs: Any,
    ) -> None:
        self._agent_life_event(workspace, data_dir, agent_fs, age_hours=2)
        result, pm = await self._fire(workspace, data_dir)
        assert result["outcome"] == "skipped_nothing_new"
        assert result["changed_files"] == ["USER.md"]
        pm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_edit_after_the_agents_dispatches_the_pass(
        self,
        workspace: Path,
        data_dir: Path,
        agent_fs: Any,
    ) -> None:
        self._agent_life_event(workspace, data_dir, agent_fs, age_hours=2)
        (workspace / "USER.md").write_text("# User\n## Life Events\n- moved to Vienna")
        _touch_after_pass(workspace / "USER.md")
        result, pm = await self._fire(workspace, data_dir)
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"
        pm.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_the_brief_lists_the_agents_own_edit_as_its_own(
        self,
        workspace: Path,
        data_dir: Path,
        agent_fs: Any,
    ) -> None:
        self._agent_life_event(workspace, data_dir, agent_fs, age_hours=30)
        result, pm = await self._fire(workspace, data_dir)
        assert result["outcome"] == "ran"
        assert result["trigger"] == "quiet_allowance"
        text = pm.await_args.kwargs["text"]
        external = text.index("changed by someone else")
        own = text.index("yours (the diary/compaction cron")
        assert "USER.md" not in text[external:own]
        assert "    - USER.md" in text[own : text.index("Structured facts created")]


# ─── Record timestamp ────────────────────────────────────────────


class TestRecordTimestamp:
    """Every record carries the instant its outcome was settled.

    The returned dict is appended verbatim to ``lucyd-maintain.log``, so a
    record without a time of its own forces every reader to reconstruct one
    from cron-grid position and append order. Each outcome is covered
    separately because the stamp is applied per exit, and a skip path is
    exactly where an omission would go unnoticed.
    """

    @staticmethod
    def _instant(result: dict[str, Any]) -> _dt.datetime:
        """Parse the stamp, asserting it is the fixed-width UTC form."""
        raw = result["recorded_at"]
        assert raw.endswith("Z")
        return _dt.datetime.strptime(raw, maintain_state._ISO_FORMAT).replace(
            tzinfo=_dt.timezone.utc
        )

    @pytest.mark.asyncio
    async def test_ran_record_is_stamped(self, workspace, data_dir):
        before = _dt.datetime.now(_dt.timezone.utc)
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        # Settled on the way out, so the stamp cannot predate the call.
        assert before <= self._instant(result) <= _dt.datetime.now(_dt.timezone.utc)

    @pytest.mark.asyncio
    async def test_disabled_record_is_stamped(self, workspace, data_dir):
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, enabled=False),
                _pool(),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "disabled"
        self._instant(result)

    @pytest.mark.asyncio
    async def test_missing_protocol_record_is_stamped(self, workspace, data_dir):
        (workspace / "MAINTAIN.md").unlink()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "skipped"
        self._instant(result)

    @pytest.mark.asyncio
    async def test_user_active_record_is_stamped(self, workspace, data_dir):
        import time as _t

        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=_t.time() - 90),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_user_active"
        self._instant(result)

    @pytest.mark.asyncio
    async def test_nothing_new_record_is_stamped(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=6)
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert result["outcome"] == "skipped_nothing_new"
        self._instant(result)

    def test_stamp_sorts_lexicographically(self):
        """Zero-padded fixed width, so a reader can string-compare by time."""
        earlier = maintain_state.format_iso_utc(
            _dt.datetime(2026, 8, 19, 9, 7, 5, 40, tzinfo=_dt.timezone.utc)
        )
        later = maintain_state.format_iso_utc(
            _dt.datetime(2026, 8, 19, 10, 7, 5, 40, tzinfo=_dt.timezone.utc)
        )
        assert earlier < later
        assert len(earlier) == len(later)


# ─── Marker advance ──────────────────────────────────────────────


class TestMarkerAdvance:
    @pytest.mark.asyncio
    async def test_marker_written_after_dispatch(self, workspace, data_dir):
        path = maintain_state.state_path(data_dir)
        assert not path.exists()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(),
                None,
                _session_mgr(),
                AsyncMock(),
                _lock_factory(),
            )
        assert path.exists()
        state = maintain_state.load_state(path)
        assert state.last_pass_at is not None
        # Completion is stamped after the dispatch returns, so it is never
        # earlier than the start instant — the property the diff relies on.
        assert state.last_pass_completed_at is not None
        assert state.last_pass_completed_at >= state.last_pass_at


class TestFailedPass:
    """A pass whose model call fails did none of its work, so it consumes nothing.

    Dispatched through the real pipeline; only the agentic loop is stubbed,
    and it raises the provider's own error — what the pipeline catches and
    rolls back without raising.
    """

    _SPAN: list[dict[str, Any]] = [
        {"role": "user", "content": "the offsite moved to Lisbon"},
        {"role": "agent", "text": "Lisbon it is"},
    ]

    @staticmethod
    def _mgr_with_session() -> AsyncMock:
        session = AsyncMock()
        session.id = "sess-user"
        session.compaction_count = 0
        session.messages = [dict(m) for m in TestFailedPass._SPAN]
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        return mgr

    @staticmethod
    def _pipeline_turn(tmp_path: Path) -> Any:
        """``process_message`` of a real pipeline, for the maintenance turn."""
        rig = tmp_path / "daemon"
        rig.mkdir()
        daemon, _provider, _session = _make_daemon(rig)
        # A maintenance turn reads the live facts naming a gone workspace path.
        daemon.pool = AsyncMock(fetch=AsyncMock(return_value=[]))
        return AsyncMock(side_effect=daemon._process_message)

    @staticmethod
    def _unharvested_pool() -> AsyncMock:
        pool = _pool(last_user_epoch=None)
        pool.fetchrow = AsyncMock(return_value=None)
        return pool

    @pytest.mark.asyncio
    async def test_failed_pass_leaves_marker_and_watermark(
        self, workspace: Path, data_dir: Path, tmp_path: Path
    ) -> None:
        _quiesce(workspace, data_dir, age_hours=6)
        path = maintain_state.state_path(data_dir)
        before = maintain_state.load_state(path)

        async def fake_loop(**_kwargs: Any) -> Any:
            raise _provider_error()

        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
            patch("pipeline.run_agentic_loop", side_effect=fake_loop),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                self._unharvested_pool(),
                None,
                self._mgr_with_session(),
                self._pipeline_turn(tmp_path),
                _lock_factory(),
            )

        assert result["outcome"] == "failed"
        mock_update.assert_not_awaited()
        after = maintain_state.load_state(path)
        assert after.last_pass_at == before.last_pass_at
        assert after.last_pass_completed_at == before.last_pass_completed_at
        snapshots = maintain_state.snapshot_dir(data_dir)
        assert not snapshots.exists() or not any(snapshots.iterdir())

    @pytest.mark.asyncio
    async def test_next_fire_retries_the_span_a_failed_pass_left(
        self, workspace: Path, data_dir: Path, tmp_path: Path
    ) -> None:
        _quiesce(workspace, data_dir, age_hours=6)
        pool = self._unharvested_pool()
        mgr = self._mgr_with_session()
        turn = self._pipeline_turn(tmp_path)
        loop_calls: list[dict[str, Any]] = []

        async def fails_then_completes(**kwargs: Any) -> Any:
            loop_calls.append(kwargs)
            if len(loop_calls) == 1:
                raise _provider_error()
            return _make_response()

        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
            patch("pipeline.run_agentic_loop", side_effect=fails_then_completes),
        ):
            first = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                mgr,
                turn,
                _lock_factory(),
            )
            second = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                mgr,
                turn,
                _lock_factory(),
            )

        assert first["outcome"] == "failed"
        assert second["outcome"] == "ran"
        assert second["trigger"] == "substance"
        # The retry carries the same span, and only it claims the watermark.
        assert "the offsite moved to Lisbon" in turn.await_args_list[1].kwargs["text"]
        mock_update.assert_awaited_once_with("sess-user", 0, 2, pool)


# ─── State round-trip ────────────────────────────────────────────


class TestState:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "maintain" / "state.json"
        started = _dt.datetime(2026, 5, 24, 12, 30, 0, tzinfo=_dt.timezone.utc)
        completed = started + _dt.timedelta(seconds=53, microseconds=418000)
        maintain_state.save_last_pass(path, started=started, completed=completed)
        loaded = maintain_state.load_state(path)
        assert loaded.last_pass_at == started
        assert loaded.last_pass_completed_at == completed
        assert loaded.diff_since == completed

    def test_missing_file_is_first_run(self, tmp_path):
        loaded = maintain_state.load_state(tmp_path / "absent.json")
        assert loaded.last_pass_at is None
        assert loaded.last_pass_completed_at is None
        assert loaded.diff_since is None

    def test_marker_without_completion_diffs_from_the_start_instant(
        self,
        tmp_path: Path,
    ) -> None:
        """Partial marker: the start instant is still a proven-seen cutoff.

        Falling back to ``None`` would read as "first pass" and hand the agent
        every workspace file at once.
        """
        path = tmp_path / "state.json"
        started = _dt.datetime(2026, 8, 11, 6, 0, 1, tzinfo=_dt.timezone.utc)
        path.write_text(json.dumps({"last_pass_at": "2026-08-11T06:00:01Z"}))
        loaded = maintain_state.load_state(path)
        assert loaded.last_pass_completed_at is None
        assert loaded.diff_since == started

    def test_invalid_json_is_first_run(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{ not json")
        assert maintain_state.load_state(path).last_pass_at is None

    def test_missing_key_is_first_run(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text(json.dumps({"other": "x"}))
        assert maintain_state.load_state(path).last_pass_at is None

    def test_unparseable_timestamp_is_first_run(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text(json.dumps({"last_pass_at": "not-a-date"}))
        assert maintain_state.load_state(path).last_pass_at is None

    def test_state_path_under_data_dir(self):
        assert maintain_state.state_path(Path("/data")) == Path(
            "/data/maintain/state.json"
        )


class TestTwinWalkState:
    def test_round_trip(self, tmp_path: Path) -> None:
        path = maintain_state.twin_walk_path(tmp_path)
        maintain_state.save_twin_walk(path, 8948)
        assert maintain_state.load_twin_walk(path) == 8948

    def test_missing_file_is_a_walk_not_started(self, tmp_path: Path) -> None:
        assert (
            maintain_state.load_twin_walk(maintain_state.twin_walk_path(tmp_path))
            is None
        )

    @pytest.mark.parametrize("payload", ["{ not json", '{"below": "8948"}', "[8948]"])
    def test_an_unreadable_walk_restarts_from_the_newest_loudly(
        self, tmp_path: Path, payload: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = maintain_state.twin_walk_path(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text(payload)
        with caplog.at_level("WARNING", logger="lucyd"):
            assert maintain_state.load_twin_walk(path) is None
        assert "restarting from the newest fact" in caplog.text

    def test_walk_lives_under_the_maintain_dir(self) -> None:
        assert maintain_state.twin_walk_path(Path("/data")) == Path(
            "/data/maintain/twin-walk.json"
        )


# ─── Near-twin walk in the pass ──────────────────────────────────


def _price_twins() -> memory.FactTwins:
    """One walk group as the agent's store holds it: a June per-seat price written twice."""
    return memory.FactTwins(
        newer={
            "id": 4794,
            "entity": "nicolas",
            "attribute": "half_day_price_per_seat",
            "value": "€110–130",
            "confidence": 1.0,
            "created_at": _dt.datetime(2026, 6, 6, tzinfo=_dt.timezone.utc),
        },
        older=[
            {
                "id": 4108,
                "entity": "nicolas",
                "attribute": "half_day_price",
                "value": "€110–130 per seat",
                "confidence": 1.0,
                "created_at": _dt.datetime(2026, 6, 5, tzinfo=_dt.timezone.utc),
                "similarity": 0.9812,
            }
        ],
    )


class TestTwinsBlock:
    def test_each_group_names_ids_dates_and_how_close(self) -> None:
        block = ops._twins_block([_price_twins()])
        assert (
            "  - nicolas — half day price per seat: €110–130 [#4794, 2026-06-06]"
            in block
        )
        assert (
            "      0.98 \u21c4 nicolas — half day price: €110–130 per seat "
            "[#4108, 2026-06-05]"
        ) in block
        assert "memory_forget(ids=[…])" in block
        assert "each is shown to you once" in block

    def test_no_groups_no_block(self) -> None:
        assert ops._twins_block([]) == ""


class TestTwinWalkInThePass:
    """The walk's groups ride the maintenance pass; its place moves only past what the pass saw."""

    @staticmethod
    async def _maintain(
        workspace: Path,
        data_dir: Path,
        turn: AsyncMock,
        walk: AsyncMock,
        *,
        embedding_model: str = "test-embed",
    ) -> Any:
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch("operations.fact_twins", walk),
        ):
            return await ops.handle_maintain(
                _config(workspace, data_dir, embedding_model=embedding_model),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                turn,
                _lock_factory(),
            )

    @pytest.mark.asyncio
    async def test_twin_groups_bypass_the_substance_gate(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=1)
        turn = AsyncMock(return_value=True)
        result = await self._maintain(
            workspace, data_dir, turn, AsyncMock(return_value=([_price_twins()], 4794))
        )
        assert result["outcome"] == "ran"
        assert result["trigger"] == "substance"
        assert result["fact_twins"] == 1
        assert "[#4108, 2026-06-05]" in turn.await_args.kwargs["text"]

    @pytest.mark.asyncio
    async def test_the_walk_moves_past_the_groups_once_the_pass_completes(
        self, workspace, data_dir
    ):
        _quiesce(workspace, data_dir, age_hours=1)
        await self._maintain(
            workspace,
            data_dir,
            AsyncMock(return_value=True),
            AsyncMock(return_value=([_price_twins()], 4794)),
        )
        assert (
            maintain_state.load_twin_walk(maintain_state.twin_walk_path(data_dir))
            == 4794
        )

    @pytest.mark.asyncio
    async def test_a_failed_pass_leaves_the_walk_where_it_was(
        self, workspace, data_dir
    ):
        _quiesce(workspace, data_dir, age_hours=1)
        path = maintain_state.twin_walk_path(data_dir)
        maintain_state.save_twin_walk(path, 9000)
        walk = AsyncMock(return_value=([_price_twins()], 4794))
        result = await self._maintain(
            workspace, data_dir, AsyncMock(return_value=False), walk
        )
        assert result["outcome"] == "failed"
        assert maintain_state.load_twin_walk(path) == 9000
        assert walk.await_args.kwargs["below"] == 9000

    @pytest.mark.asyncio
    async def test_a_step_without_groups_moves_the_walk_without_a_pass(
        self, workspace, data_dir
    ):
        _quiesce(workspace, data_dir, age_hours=1)
        turn = AsyncMock(return_value=True)
        result = await self._maintain(
            workspace, data_dir, turn, AsyncMock(return_value=([], 8500))
        )
        assert result["outcome"] == "skipped_nothing_new"
        turn.assert_not_awaited()
        assert (
            maintain_state.load_twin_walk(maintain_state.twin_walk_path(data_dir))
            == 8500
        )

    @pytest.mark.asyncio
    async def test_the_end_of_the_walk_keeps_its_place(self, workspace, data_dir):
        _quiesce(workspace, data_dir, age_hours=1)
        path = maintain_state.twin_walk_path(data_dir)
        maintain_state.save_twin_walk(path, 3)
        result = await self._maintain(
            workspace,
            data_dir,
            AsyncMock(return_value=True),
            AsyncMock(return_value=([], None)),
        )
        assert result["outcome"] == "skipped_nothing_new"
        assert maintain_state.load_twin_walk(path) == 3

    @pytest.mark.asyncio
    async def test_without_an_embedding_model_there_is_no_walk(
        self, workspace, data_dir
    ):
        _quiesce(workspace, data_dir, age_hours=1)
        walk = AsyncMock(return_value=([_price_twins()], 4794))
        result = await self._maintain(
            workspace, data_dir, AsyncMock(return_value=True), walk, embedding_model=""
        )
        assert result["outcome"] == "skipped_nothing_new"
        walk.assert_not_awaited()


# ─── Workspace diff ──────────────────────────────────────────────


class TestWorkspaceDiff:
    def test_first_pass_returns_all_md(self, tmp_path):
        ws = tmp_path / "ws"
        (ws / "notes").mkdir(parents=True)
        (ws / "MEMORY.md").write_text("m")
        (ws / "USER.md").write_text("u")
        (ws / "notes" / "n1.md").write_text("n")
        (ws / "avatar.png").write_bytes(b"x")  # non-md, ignored
        changed = maintain_state.changed_workspace_files(ws, None)
        assert changed == ["MEMORY.md", "USER.md", "notes/n1.md"]

    def test_only_files_newer_than_marker(self, tmp_path):
        ws = tmp_path / "ws"
        (ws / "memory").mkdir(parents=True)
        (ws / "notes" / "diaries").mkdir(parents=True, exist_ok=True)
        old = ws / "MEMORY.md"
        old.write_text("old")
        marker_epoch = old.stat().st_mtime + 1
        marker = _dt.datetime.fromtimestamp(marker_epoch, _dt.timezone.utc)
        # New file written after the marker.
        new = ws / "notes" / "diaries" / "2026-05-24.md"
        new.write_text("new")
        import os

        os.utime(new, (marker_epoch + 10, marker_epoch + 10))
        changed = maintain_state.changed_workspace_files(ws, marker)
        assert changed == ["notes/diaries/2026-05-24.md"]

    def test_missing_workspace_empty(self, tmp_path):
        assert maintain_state.changed_workspace_files(tmp_path / "nope", None) == []

    def test_nested_notes_are_seen(self, tmp_path):
        # The vault has subfolders — the user's daily notes live in
        # notes/personal-daily/ — and a walk that does not recurse never shows a
        # nested note in the diff.
        ws = tmp_path / "ws"
        (ws / "notes" / "personal-daily").mkdir(parents=True)
        (ws / "notes" / "personal-daily" / "2026-09-09.md").write_text("a day")
        (ws / "notes" / "decisions").mkdir()
        (ws / "notes" / "decisions" / "2026-09-01-split.md").write_text("d")
        (ws / "notes" / "top.md").write_text("t")
        assert maintain_state.changed_workspace_files(ws, None) == [
            "notes/decisions/2026-09-01-split.md",
            "notes/personal-daily/2026-09-09.md",
            "notes/top.md",
        ]

    def test_hidden_directories_are_never_entered(self, tmp_path):
        # Obsidian's .trash and .obsidian hold Markdown that is not new
        # material; the vault's own .git is
        # pruned before it is walked.
        ws = tmp_path / "ws"
        for hidden in (".trash", ".obsidian", ".git"):
            (ws / "notes" / hidden / "deep").mkdir(parents=True)
            (ws / "notes" / hidden / "gone.md").write_text("x")
            (ws / "notes" / hidden / "deep" / "gone.md").write_text("x")
        (ws / "notes" / "kept.md").write_text("k")
        assert maintain_state.changed_workspace_files(ws, None) == ["notes/kept.md"]


# ─── Fact diff ───────────────────────────────────────────────────


class TestFactDiff:
    @pytest.mark.asyncio
    async def test_facts_since_returns_rows_with_their_stamps(self):
        pool = _pool(
            facts=[
                {"entity": "Nicolas", "attribute": "likes", "value": "tea"},
                {"entity": "Lucy", "attribute": "role", "value": "agent"},
            ]
        )
        when = _dt.datetime(2026, 5, 1, tzinfo=_dt.timezone.utc)
        out = await maintain_state.facts_created_since(pool, when)
        assert [(r["entity"], r["attribute"], r["value"]) for r in out] == [
            ("Nicolas", "likes", "tea"),
            ("Lucy", "role", "agent"),
        ]
        assert all(isinstance(r["created_at"], _dt.datetime) for r in out)
        pool.fetch.assert_awaited_once()
        assert pool.fetch.await_args.args[1] == when

    @pytest.mark.asyncio
    async def test_first_pass_skips_fact_query(self):
        pool = _pool()
        out = await maintain_state.facts_created_since(pool, None)
        assert out == []
        pool.fetch.assert_not_awaited()


# ─── Idle query ──────────────────────────────────────────────────


class TestIdle:
    @pytest.mark.asyncio
    async def test_none_when_no_messages(self):
        assert (
            await maintain_state.idle_minutes_since_user(
                _pool(last_user_epoch=None), "user:Nicolas"
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_minutes_since_last(self):
        import time as _t

        pool = _pool(last_user_epoch=_t.time() - 3600)  # 1 hour ago
        idle = await maintain_state.idle_minutes_since_user(pool, "user:Nicolas")
        assert idle is not None
        assert 59.0 <= idle <= 61.0


class TestIdleCountsOnlyUserMessages:
    """The idle gate measures the USER's silence, not the session's.

    The shape: the user last wrote at 03:51Z, the agent sent a proactive
    message at 11:31Z, and a 12:00Z fire that counted it would log
    ``idle=29.0 min < 30`` and skip the LLM pass though the user had been quiet
    eight hours: the agent's own outbound would reset the clock on the gate
    that decides whether it may speak. Both callers (the maintenance pass, the weekly session reset) gate
    on "is the user mid-conversation", so agent rows must not count.
    """

    @staticmethod
    async def _session(pool, sid: str, contact: str, rows: str) -> None:
        await pool.execute(
            "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
            sid,
            contact,
            "test-model",
        )
        await pool.execute(
            "INSERT INTO sessions.messages (session_id, role, content, ordinal, created_at) "
            + rows,
            sid,
        )

    @pytest.mark.asyncio
    async def test_idle_is_measured_from_the_users_last_message(self, pool):
        """Agent row 29 min ago, user row 489 min ago -> 489, not 29."""
        await self._session(
            pool,
            "idle-agent-tail",
            "user:Nicolas",
            """VALUES ($1, 'user',  '{"content": "morning"}', 0,
                       NOW() - INTERVAL '489 minutes'),
                      ($1, 'agent', '{"content": "thinking of you"}', 1,
                       NOW() - INTERVAL '29 minutes')""",
        )
        idle = await maintain_state.idle_minutes_since_user(pool, "user:Nicolas")
        assert idle is not None
        assert 488.0 <= idle <= 490.0, f"pre-fix this reads ~29.0; got {idle}"

    @pytest.mark.asyncio
    async def test_none_when_only_the_agent_has_written(self, pool):
        """No user row at all -> None ('nothing to interrupt'), not ~0."""
        await self._session(
            pool,
            "idle-agent-only",
            "user:Quiet",
            """VALUES ($1, 'agent', '{"content": "reaching out"}', 0,
                       NOW() - INTERVAL '2 minutes')""",
        )
        assert await maintain_state.idle_minutes_since_user(pool, "user:Quiet") is None


class TestIdleExcludesSyntheticRows:
    """The framework's own role='user' rows are not the user talking.

    The shape: the nightly diary cron's prompt is persisted as role='user'
    into the user session, so a measure counting it could never report more
    than ~20 h of silence, however many days the user was gone. Rows carrying ``synthetic: true`` (see
    ``UserMessage.synthetic``) are excluded by default; the dispatch gates
    opt back in with ``include_synthetic=True`` to keep the semantics they
    were assessed under.
    """

    _session = staticmethod(TestIdleCountsOnlyUserMessages._session)

    @pytest.mark.asyncio
    async def test_synthetic_rows_do_not_count_as_the_user(self, pool):
        """Real user row 8 days old, diary-cron row 10 min old -> 8 days."""
        await self._session(
            pool,
            "idle-synthetic",
            "user:Nicolas",
            """VALUES ($1, 'user',
                       '{"content": "heading up to the hut"}', 0,
                       NOW() - INTERVAL '8 days'),
                      ($1, 'agent', '{"content": "safe climb"}', 1,
                       NOW() - INTERVAL '8 days'),
                      ($1, 'user',
                       '{"content": "[AUTOMATED DAILY MAINTENANCE] …", "synthetic": true}', 2,
                       NOW() - INTERVAL '10 minutes')""",
        )
        idle = await maintain_state.idle_minutes_since_user(pool, "user:Nicolas")
        assert idle is not None
        expected = 8 * 24 * 60
        assert expected - 2 <= idle <= expected + 2, (
            f"pre-fix this reads ~10.0 (the cron, not the user); got {idle}"
        )

        inclusive = await maintain_state.idle_minutes_since_user(
            pool,
            "user:Nicolas",
            include_synthetic=True,
        )
        assert inclusive is not None
        assert 9.0 <= inclusive <= 11.0, "the gates keep the assessed semantics"

    @pytest.mark.asyncio
    async def test_none_when_only_synthetic_rows_exist(self, pool):
        """A session holding only framework rows -> 'no messages on record'."""
        await self._session(
            pool,
            "idle-synthetic-only",
            "user:Fresh",
            """VALUES ($1, 'user',
                       '{"content": "[AUTOMATED DAILY MAINTENANCE] …", "synthetic": true}', 0,
                       NOW() - INTERVAL '3 hours')""",
        )
        assert await maintain_state.idle_minutes_since_user(pool, "user:Fresh") is None


# ─── User watermark ──────────────────────────────────────────────


class TestUserWatermark:
    def test_round_trip(self, tmp_path):
        path = maintain_state.user_watermark_path(tmp_path)
        when = _dt.datetime(2026, 8, 27, 10, 19, 46, tzinfo=_dt.timezone.utc)
        maintain_state.record_user_message(path, when)
        assert maintain_state.load_user_watermark(path) == when

    def test_missing_file_is_none(self, tmp_path):
        assert maintain_state.load_user_watermark(tmp_path / "absent.json") is None

    def test_corrupt_file_is_none(self, tmp_path):
        path = tmp_path / "user-watermark.json"
        path.write_text("not json", encoding="utf-8")
        assert maintain_state.load_user_watermark(path) is None


class TestDisplayedIdleMinutes:
    """The rendered brief line must survive compaction deleting the user's rows.

    The shape: every real user row of the last conversation has been
    compaction-deleted, the surviving MAX reads weeks back, and a brief read
    off it would tell the model the user last messaged hundreds of hours ago
    against a true ~56 h — a false fact in the prompt exactly on the quiet
    stretches when silence duration drives reach-out timing.
    """

    _session = staticmethod(TestIdleCountsOnlyUserMessages._session)

    @pytest.mark.asyncio
    async def test_watermark_beats_compaction_stale_rows(self, pool, tmp_path):
        """Newest surviving row 27 days old, watermark 2 h old -> ~2 h."""
        await self._session(
            pool,
            "wm-stale-db",
            "user:WmStale",
            """VALUES ($1, 'user', '{"content": "before the deletes"}', 0,
                       NOW() - INTERVAL '27 days')""",
        )
        path = maintain_state.user_watermark_path(tmp_path)
        maintain_state.record_user_message(
            path,
            _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=2),
        )
        idle = await maintain_state.displayed_idle_minutes(pool, "user:WmStale", path)
        assert idle is not None
        assert 118.0 <= idle <= 122.0, f"pre-fix this reads ~38880 (27 d); got {idle}"

    @pytest.mark.asyncio
    async def test_newer_db_row_beats_older_watermark(self, pool, tmp_path):
        """Rows written before the watermark existed still count."""
        await self._session(
            pool,
            "wm-newer-db",
            "user:WmNewer",
            """VALUES ($1, 'user', '{"content": "just now"}', 0,
                       NOW() - INTERVAL '30 minutes')""",
        )
        path = maintain_state.user_watermark_path(tmp_path)
        maintain_state.record_user_message(
            path,
            _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=3),
        )
        idle = await maintain_state.displayed_idle_minutes(pool, "user:WmNewer", path)
        assert idle is not None
        assert 29.0 <= idle <= 31.0

    @pytest.mark.asyncio
    async def test_no_watermark_falls_back_to_db(self, pool, tmp_path):
        await self._session(
            pool,
            "wm-absent",
            "user:WmAbsent",
            """VALUES ($1, 'user', '{"content": "hi"}', 0,
                       NOW() - INTERVAL '90 minutes')""",
        )
        idle = await maintain_state.displayed_idle_minutes(
            pool,
            "user:WmAbsent",
            maintain_state.user_watermark_path(tmp_path),
        )
        assert idle is not None
        assert 89.0 <= idle <= 91.0

    @pytest.mark.asyncio
    async def test_watermark_only_when_all_rows_deleted(self, pool, tmp_path):
        """No surviving user rows at all -> the watermark alone answers."""
        path = maintain_state.user_watermark_path(tmp_path)
        maintain_state.record_user_message(
            path,
            _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=5),
        )
        idle = await maintain_state.displayed_idle_minutes(pool, "user:WmGone", path)
        assert idle is not None
        assert 298.0 <= idle <= 302.0


# ─── Brief assembly diff content ─────────────────────────────────


class TestBriefDiffContent:
    @pytest.mark.asyncio
    async def test_changed_files_and_facts_in_brief(self, workspace, data_dir):
        """A real diff (changed file + new fact) lands in the dispatched brief."""
        path = maintain_state.state_path(data_dir)
        old = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=12)
        maintain_state.save_last_pass(path, started=old, completed=old)
        # MEMORY.md mtime is "now" → newer than the 12h-old marker.
        pool = _pool(
            facts=[
                {"entity": "Nicolas", "attribute": "city", "value": "Vienna"},
            ]
        )
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        text = pm.await_args.kwargs["text"]
        assert "MEMORY.md" in text
        assert "Nicolas · city · Vienna" in text


class TestFactsBlockSupersession:
    """Facts written before the user kept talking are flagged as provisional.

    A pass handed facts an earlier pre-destructive harvest wrote from the
    first half of a conversation, plus the second half that refutes one of
    them, can close "everything consistent" when nothing in the brief says the
    conversation went on after the facts were recorded. The mechanical
    detector cannot help (same entity AND attribute only). The block informs;
    the agent judges.
    """

    _T1624 = _dt.datetime(2026, 9, 3, 16, 24, tzinfo=_dt.timezone.utc)
    _T1703 = _dt.datetime(2026, 9, 3, 17, 3, 11, tzinfo=_dt.timezone.utc)
    _T1730 = _dt.datetime(2026, 9, 3, 17, 30, tzinfo=_dt.timezone.utc)

    @staticmethod
    def _fact(attribute: str, created_at: _dt.datetime) -> dict[str, Any]:
        return {
            "entity": "acme_systems",
            "attribute": attribute,
            "value": "the 40% rebate…",
            "created_at": created_at,
        }

    def test_no_facts_renders_none(self) -> None:
        assert ops._facts_block([], self._T1703, _HE) == "  (none)"

    def test_no_user_message_in_span_renders_a_plain_list(self) -> None:
        block = ops._facts_block(
            [self._fact("funding_claim_correction", self._T1624)], None, _HE
        )
        assert block == "  - acme_systems · funding_claim_correction · the 40% rebate…"

    def test_facts_written_before_the_user_kept_talking_are_flagged(self) -> None:
        block = ops._facts_block(
            [self._fact("funding_claim_correction", self._T1624)], self._T1703, _HE
        )
        assert "recorded BEFORE the conversation below went on" in block
        assert "memory_forget" in block
        assert "provisional" in block
        assert "  - acme_systems · funding_claim_correction" in block
        assert "written after his last message" not in block

    def test_facts_written_after_the_users_last_message_are_not_flagged(self) -> None:
        block = ops._facts_block(
            [self._fact("core_thesis", self._T1730)], self._T1703, _HE
        )
        assert block == "  - acme_systems · core_thesis · the 40% rebate…"

    def test_split_lists_both_groups_in_order(self) -> None:
        block = ops._facts_block(
            [self._fact("early", self._T1624), self._fact("late", self._T1730)],
            self._T1703,
            _HE,
        )
        assert (
            block.index("recorded BEFORE")
            < block.index("· early ·")
            < block.index("written after his last message")
            < block.index("· late ·")
        )

    @staticmethod
    def _mgr_with_span(messages: list[dict[str, Any]]) -> AsyncMock:
        session = AsyncMock()
        session.id = "sess-user"
        session.compaction_count = 0
        session.messages = messages
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        return mgr

    async def _dispatch(
        self,
        workspace: Path,
        data_dir: Path,
        *,
        fact_at: _dt.datetime,
        user_at: _dt.datetime,
    ) -> str:
        """A fact from an earlier harvest + a span the user wrote in."""
        _quiesce(workspace, data_dir, age_hours=6)
        pool = _pool(facts=[self._fact("funding_claim_correction", fact_at)])
        pool.fetchrow = AsyncMock(return_value=None)  # whole span unprocessed
        span = [
            {
                "role": "user",
                "content": "is that 40% figure still right?",
                "_created_at": user_at,
            },
            {"role": "agent", "text": "checked live — those programs are closed"},
        ]
        pm = AsyncMock()
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch("consolidation.update_consolidation_state", new_callable=AsyncMock),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                self._mgr_with_span(span),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        return pm.await_args.kwargs["text"]

    @pytest.mark.asyncio
    async def test_brief_flags_a_fact_the_conversation_went_on_after(
        self, workspace, data_dir
    ):
        brief = await self._dispatch(
            workspace, data_dir, fact_at=self._T1624, user_at=self._T1703
        )
        flag = brief.index("recorded BEFORE the conversation below went on")
        assert brief.index("Structured facts created since last pass") < flag
        assert flag < brief.index("funding_claim_correction")
        assert flag < brief.index("Conversation since your last pass")

    @pytest.mark.asyncio
    async def test_brief_lists_plainly_when_the_user_wrote_before_the_fact(
        self, workspace, data_dir
    ):
        brief = await self._dispatch(
            workspace, data_dir, fact_at=self._T1703, user_at=self._T1624
        )
        assert "recorded BEFORE" not in brief
        assert "  - acme_systems · funding_claim_correction" in brief


class TestEpisodesOnRecordInBrief:
    """Both harvest briefs name the episodes already recorded for the span.

    An episode the agent records inline at the close of a conversation is
    invisible to the harvest that follows — the consolidation watermark only
    serializes harvests against each other, and both harvest contracts ask
    for an episode unconditionally — so the same morning would land twice
    (once inline, once from the harvest). The brief informs; it never
    suppresses.
    """

    # jsonb columns arrive as their JSON text — no codec is registered on the pool.
    _EPISODE: dict[str, Any] = {
        "id": 216,
        "date": _dt.date(2026, 8, 27),
        "topics": '["garden plan", "tool shed"]',
        "summary": "Started with the user sketching a plan for the garden.",
    }

    @staticmethod
    def _mgr_with_session(messages: list[dict[str, Any]]) -> AsyncMock:
        session = AsyncMock()
        session.id = "sess-user"
        session.compaction_count = 0
        session.messages = messages
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        return mgr

    @pytest.mark.asyncio
    async def test_maintain_brief_names_the_episode_before_the_span(
        self, workspace, data_dir
    ):
        _quiesce(workspace, data_dir, age_hours=6)
        pool = _pool(episodes=[self._EPISODE])
        pool.fetchrow = AsyncMock(return_value=None)  # whole span unprocessed
        stamp = _dt.datetime(2026, 8, 27, 10, 5, tzinfo=_dt.timezone.utc)
        span = [
            {
                "role": "user",
                "content": "the garden plan is drawn",
                "_created_at": stamp,
            },
            {"role": "agent", "text": "let it go — don't write back"},
        ]
        pm = AsyncMock()
        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch("consolidation.update_consolidation_state", new_callable=AsyncMock),
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                self._mgr_with_session(span),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        brief = pm.await_args.kwargs["text"]
        block = brief.index("Episodes already on record")
        assert (
            '#216 (2026-08-27) ["garden plan", "tool shed"]: Started with the user'
            in brief
        )
        assert block < brief.index("Conversation since your last pass")
        # The query asked from the span's own start date, not from today.
        episode_query = [
            c for c in pool.fetch.await_args_list if "knowledge.episodes" in c.args[0]
        ]
        assert len(episode_query) == 1
        assert episode_query[0].args[1] == _dt.date(2026, 8, 27)
        assert episode_query[0].args[2] == ops._MAX_EPISODES_ON_RECORD

    @pytest.mark.asyncio
    async def test_no_span_no_block(self, workspace, data_dir):
        """A pass with nothing to harvest cannot double-record; the block stays out."""
        _quiesce(workspace, data_dir, age_hours=25)
        pool = _pool(episodes=[self._EPISODE])
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                pool,
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        assert result["outcome"] == "ran"
        assert "Episodes already on record" not in pm.await_args.kwargs["text"]
        assert not [
            c for c in pool.fetch.await_args_list if "knowledge.episodes" in c.args[0]
        ]

    @pytest.mark.asyncio
    async def test_pre_destructive_harvest_brief_names_the_episode(self, tmp_path):
        session = AsyncMock()
        session.id = "sess-user"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = [
            {"role": "user", "content": "the garden plan is drawn"},
            {"role": "agent", "text": "let it go"},
        ]
        pool = _pool(episodes=[self._EPISODE])
        pool.fetchrow = AsyncMock(return_value=None)
        process_message = AsyncMock()
        with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
            result = await ops.harvest_conversation(
                session,
                _config(tmp_path, tmp_path),
                pool,
                process_message,
                _lock_factory(),
                mid_conversation=False,
            )
        assert result == {"ok_to_compact": True, "harvested": True}
        brief = process_message.await_args.kwargs["text"]
        assert "#216 (2026-08-27)" in brief
        assert "don't write it twice" in brief
        assert brief.index("Episodes already on record") < brief.index(
            "Conversation since your last consolidation"
        )
        # Rows appended this turn carry no _created_at → the span began today.
        episode_query = [
            c for c in pool.fetch.await_args_list if "knowledge.episodes" in c.args[0]
        ]
        assert episode_query[0].args[1] == _dt.datetime.now(_dt.timezone.utc).date()

    def test_block_is_empty_when_nothing_is_on_record(self):
        assert ops._episodes_block([]) == ""

    def test_block_renders_the_whole_summary(self):
        # An episode clipped at 200 chars can stop just before the belief a
        # changelog has just retired.
        long = {
            "id": 9,
            "date": _dt.date(2026, 9, 1),
            "topics": '["x"]',
            "summary": "s" * 500,
        }
        block = ops._episodes_block([long])
        assert '#9 (2026-09-01) ["x"]: ' + "s" * 500 + "\n" in block
        assert "…" not in block


class TestFactsOnRecordInHarvestBrief:
    """The pre-destructive harvest brief names the facts already written.

    Facts the agent writes inline before a threshold harvest are invisible to
    a harvest handed only the episode already on record, which then writes
    the same events again under new attribute names — pairs the
    same-attribute conflict detector can never surface. The block is the
    episodes block's sibling: same span predicate, whole values, a row cap;
    it informs, it never suppresses.
    """

    _EPISODE: dict[str, Any] = {
        "id": 232,
        "date": _dt.date(2026, 9, 10),
        "topics": '["jour fixe"]',
        "summary": "The Thursday jour fixe, mostly by voice.",
    }
    _STAMP = _dt.datetime(2026, 9, 10, 13, 20, 35, tzinfo=_dt.timezone.utc)

    @classmethod
    def _fact(
        cls, attribute: str, value: str = "away Mon–Tue, back on Wed"
    ) -> dict[str, Any]:
        return {
            "entity": "nicolas",
            "attribute": attribute,
            "value": value,
            "created_at": cls._STAMP,
        }

    def test_block_is_empty_when_nothing_is_on_record(self) -> None:
        assert ops._facts_on_record_block([], _HE) == ""

    def test_block_names_entity_attribute_and_the_whole_value(self) -> None:
        # Recent fact values run 300–1000 chars; a 200-char clip would cut
        # most of them, and a fact that reads as incomplete is what gets
        # "completed" under a new attribute.
        block = ops._facts_on_record_block(
            [self._fact("plans_2026-09-10", "v" * 500)], _HE
        )
        assert "  - nicolas · plans_2026-09-10 · " + "v" * 500 + "\n" in block
        assert "…" not in block
        assert "an inline memory_write of yours counts" in block
        assert "SAME entity and attribute" in block
        assert "total, showing" not in block

    def test_block_keeps_the_newest_rows_over_the_cap(self) -> None:
        facts = [self._fact(f"f{i:02d}") for i in range(ops._MAX_FACTS_ON_RECORD + 1)]
        block = ops._facts_on_record_block(facts, _HE)
        assert (
            f"({len(facts)} total, showing the {ops._MAX_FACTS_ON_RECORD} newest)"
            in block
        )
        assert "· f00 ·" not in block
        assert block.index("· f01 ·") < block.index(
            f"· f{ops._MAX_FACTS_ON_RECORD:02d} ·"
        )

    def test_brief_lists_facts_after_episodes_and_before_the_conversation(self) -> None:
        brief = ops._build_harvest_brief(
            "user: hi\nagent: hello",
            [self._EPISODE],
            [self._fact("plans_2026-09-10")],
            mid_conversation=True,
            pronouns=_HE,
            organization=_ORG,
        )
        assert (
            brief.index("Before writing anything durable")
            < brief.index("Episodes already on record")
            < brief.index("Facts already written for this stretch")
            < brief.index("Conversation since your last consolidation")
        )
        assert "  - nicolas · plans_2026-09-10 · away Mon–Tue, back on Wed" in brief

    @staticmethod
    def _session(messages: list[dict[str, Any]]) -> Any:
        session = AsyncMock()
        session.id = "sess-user"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = messages
        return session

    async def _dispatch(self, pool: AsyncMock, tmp_path: Path) -> str:
        pool.fetchrow = AsyncMock(return_value=None)  # whole span unprocessed
        process_message = AsyncMock()
        opened = _dt.datetime(2026, 9, 10, 7, 43, 12, tzinfo=_dt.timezone.utc)
        session = self._session(
            [
                {
                    "role": "user",
                    "content": "jour fixe: I was away Mon and Tue",
                    "_created_at": opened,
                },
                {"role": "agent", "text": "noted — how are you now?"},
            ]
        )
        with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
            result = await ops.harvest_conversation(
                session,
                _config(tmp_path, tmp_path),
                pool,
                process_message,
                _lock_factory(),
                mid_conversation=True,
            )
        assert result == {"ok_to_compact": True, "harvested": True}
        assert process_message.await_args is not None
        text: str = process_message.await_args.kwargs["text"]
        return text

    @pytest.mark.asyncio
    async def test_harvest_asks_from_the_span_day_and_names_the_fact(
        self, tmp_path: Path
    ) -> None:
        pool = _pool(facts=[self._fact("plans_2026-09-10")])
        brief = await self._dispatch(pool, tmp_path)
        assert "Facts already written for this stretch" in brief
        assert "  - nicolas · plans_2026-09-10 · away Mon–Tue, back on Wed" in brief
        # Same predicate as the episodes query: midnight UTC of the span's
        # first day, not the span's first stamp (07:43Z).
        fact_query = [
            c for c in pool.fetch.await_args_list if "knowledge.facts" in c.args[0]
        ]
        assert len(fact_query) == 1
        assert fact_query[0].args[1] == _dt.datetime(
            2026, 9, 10, 0, 0, tzinfo=_dt.timezone.utc
        )

    @pytest.mark.asyncio
    async def test_harvest_with_nothing_on_record_carries_no_block(
        self, tmp_path: Path
    ) -> None:
        brief = await self._dispatch(_pool(), tmp_path)
        assert "Facts already written" not in brief
        assert "Conversation since your last consolidation" in brief


class TestHarvestBriefKnowsWhyItRuns:
    """The pre-destructive brief says whether the conversation is over.

    A threshold compaction fires because the context filled up, not because
    the user left: a harvest can write a fact at high confidence from the
    first half of a live exchange that the second half refutes. The brief
    says so and asks for what is still
    moving to be graded below 1.0 or left for the pass that sees the end.
    The forced nightly compaction and the close hook pass False — there the
    conversation really is over — and the brief reads as before.
    """

    _IN_PROGRESS = "context filled up, not because the"

    def test_mid_conversation_brief_says_the_exchange_may_go_on(self) -> None:
        brief = ops._build_harvest_brief(
            "user: hi\nagent: hello",
            [],
            [],
            mid_conversation=True,
            pronouns=_HE,
            organization=_ORG,
        )
        assert self._IN_PROGRESS in brief
        assert "confidence below 1.0" in brief
        assert "provisional" in brief
        # Placed directly under the framing sentence, before the harvest
        # instructions and the hygiene rules — the agent reads why before what.
        assert (
            brief.index("about to be compacted or closed")
            < brief.index(self._IN_PROGRESS)
            < brief.index("Record what lasts")
        )
        assert brief.index(self._IN_PROGRESS) < brief.index(
            "Before writing anything durable"
        )
        assert "user: hi" in brief

    def test_end_of_conversation_brief_omits_the_in_progress_line(self) -> None:
        brief = ops._build_harvest_brief(
            "user: hi\nagent: hello",
            [],
            [],
            mid_conversation=False,
            pronouns=_HE,
            organization=_ORG,
        )
        assert self._IN_PROGRESS not in brief
        assert "provisional" not in brief
        assert "about to be compacted or closed" in brief
        assert "Record what lasts" in brief

    def test_the_flag_has_no_default(self) -> None:
        # Every caller must say which case it is — a silent default would
        # re-create the 09-03 shape at the next new call site.
        with pytest.raises(TypeError):
            ops._build_harvest_brief("user: hi", [], [])  # type: ignore[call-arg]

    @staticmethod
    def _user_session() -> Any:
        session = AsyncMock()
        session.id = "sess-user"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = [
            {"role": "user", "content": "the rebate rate is 40 percent"},
            {"role": "agent", "text": "let me check that"},
        ]
        return session

    async def _dispatch(self, tmp_path: Path, *, mid_conversation: bool) -> str:
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)
        process_message = AsyncMock()
        with patch("consolidation.update_consolidation_state", new_callable=AsyncMock):
            result = await ops.harvest_conversation(
                self._user_session(),
                _config(tmp_path, tmp_path),
                pool,
                process_message,
                _lock_factory(),
                mid_conversation=mid_conversation,
            )
        assert result == {"ok_to_compact": True, "harvested": True}
        text: str = process_message.await_args.kwargs["text"]
        return text

    @pytest.mark.asyncio
    async def test_harvest_threads_the_flag_into_the_dispatched_brief(
        self, tmp_path: Path
    ) -> None:
        assert self._IN_PROGRESS in await self._dispatch(
            tmp_path, mid_conversation=True
        )
        assert self._IN_PROGRESS not in await self._dispatch(
            tmp_path, mid_conversation=False
        )

    @pytest.mark.asyncio
    async def test_harvest_requires_the_flag(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError):
            await ops.harvest_conversation(  # type: ignore[call-arg]
                self._user_session(),
                _config(tmp_path, tmp_path),
                _pool(),
                AsyncMock(),
                _lock_factory(),
            )


class TestMemoryHygiene:
    def test_harvest_brief_includes_hygiene_rules(self):
        from operations import _build_harvest_brief

        brief = _build_harvest_brief(
            "user: hi\nagent: hello",
            [],
            [],
            mid_conversation=False,
            pronouns=_HE,
            organization=_ORG,
        )
        assert "transient failures" in brief
        assert "broken" in brief
        # The conversation is still present.
        assert "user: hi" in brief

    def test_maintain_brief_includes_hygiene_rules(self):
        from pathlib import Path
        from operations import _build_maintain_brief

        brief = _build_maintain_brief(
            protocol="PROTOCOL BODY",
            now_local="Monday 2026-06-16 10:00 UTC",
            last_pass_at=None,
            changed_files=[],
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas last messaged 40 minutes ago.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )
        assert "transient failures" in brief
        # The workspace protocol body is still appended verbatim.
        assert "PROTOCOL BODY" in brief

    def test_maintain_brief_leaves_what_goes_in_the_ledger_to_the_protocol(self):
        """The header points at the ledger for reading only. MAINTAIN.md step 6
        says a pass that did nothing writes nothing; a header telling every pass
        to append what it asked/fixed would make many entries a "quiet pass"
        line."""
        from pathlib import Path
        from operations import _build_maintain_brief

        brief = _build_maintain_brief(
            protocol="PROTOCOL BODY",
            now_local="Monday 2026-06-16 10:00 UTC",
            last_pass_at=None,
            changed_files=[],
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas last messaged 40 minutes ago.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )
        header = brief.split("=== Your maintenance protocol")[0]
        ledger_line = next(line for line in header.splitlines() if "LEDGER.md" in line)
        assert "so you don't re-ask" in ledger_line
        assert "append" not in ledger_line


class TestDidLinesNamedInTheBrief:
    """Each brief says once what the ``[did]:`` and ``[back room]:`` lines of its conversation are.

    A pass that saw only the agent's words could rule a note it had written a
    false claim; the serializer records its calls, and the brief tells the
    agent those lines are the record, not its account.
    """

    _CONVERSATION = (
        "user: save it\nagent: [did]: write → Written 3 chars to notes/input/n.md"
    )

    @staticmethod
    def _maintain(conversation: str) -> str:
        from operations import _build_maintain_brief

        return _build_maintain_brief(
            protocol="PROTOCOL BODY",
            now_local="Monday 2026-06-16 10:00 UTC",
            last_pass_at=None,
            changed_files=[],
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation=conversation,
            conversation_continues=False,
            idle_line="Nicolas last messaged 40 minutes ago.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )

    def test_the_maintain_brief_names_the_line_just_before_the_conversation(self):
        brief = self._maintain(self._CONVERSATION)
        note = brief.index("a [did]: line records one of your own tool calls")
        assert (
            note
            < brief.index("Conversation since your last pass")
            < brief.index("[did]: write")
        )
        assert brief.count("[did]: line") == 1

    def test_the_note_says_what_a_back_room_line_is_and_whom_it_was_not_passed_to(self):
        brief = self._maintain(self._CONVERSATION)
        assert brief.count("A [back room]: line is a sub-agent you sent") == 1
        assert "never passed on to him is still yours to keep" in brief

    def test_a_pass_with_no_conversation_is_not_told_about_the_line(self):
        brief = self._maintain("")
        assert "[did]" not in brief
        assert "\n\nConversation since your last pass" in brief

    def test_the_harvest_brief_names_the_line_just_before_the_conversation(self):
        from operations import _build_harvest_brief

        brief = _build_harvest_brief(
            self._CONVERSATION,
            [],
            [],
            mid_conversation=False,
            pronouns=_HE,
            organization=_ORG,
        )
        note = brief.index("a [did]: line records one of your own tool calls")
        assert (
            note
            < brief.index("Conversation since your last consolidation")
            < brief.index("[did]: write")
        )


class TestSkillProposalRule:
    def test_maintain_brief_includes_skill_proposal_rule(self):
        from pathlib import Path
        from operations import _build_maintain_brief

        brief = _build_maintain_brief(
            protocol="PROTOCOL BODY",
            now_local="Monday 2026-06-16 10:00 UTC",
            last_pass_at=None,
            changed_files=[],
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas last messaged 40 minutes ago.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )
        assert "Skill proposals" in brief
        assert "Do NOT edit" in brief
        assert "PROTOCOL BODY" in brief

    def test_harvest_brief_excludes_skill_proposal_rule(self):
        from operations import _build_harvest_brief

        # Skill proposals are a maintenance-tend concern, not a pre-destructive
        # harvest concern — the harvest brief must stay lean.
        brief = _build_harvest_brief(
            "user: hi\nagent: hello",
            [],
            [],
            mid_conversation=False,
            pronouns=_HE,
            organization=_ORG,
        )
        assert "Skill proposals" not in brief


# ─── Changed-files attribution in the brief ──────────────────────


class TestChangedFilesAttribution:
    """The brief says who wrote each changed file, so a pass never invents a
    maintenance run to account for the diary cron's writes."""

    def _brief(self, changed_files: list[str]) -> str:
        from pathlib import Path
        from operations import _build_maintain_brief

        return _build_maintain_brief(
            protocol="PROTO",
            now_local="Friday 2026-09-04 14:00 CEST",
            last_pass_at=None,
            changed_files=changed_files,
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas has no messages on record yet.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )

    def test_external_and_self_authored_are_split(self) -> None:
        """The Pass-272 shape: one external file among four cron-written ones."""
        brief = self._brief(
            [
                "CONTEXT.md",
                "MEMORY.md",
                "TOOLS.md",
                "notes/diaries/2026-09-03.md",
                "notes/diaries/2026-09-04.md",
            ]
        )
        heading = brief.index("Files of yours changed since last pass:")
        external = brief.index("changed by someone else")
        own = brief.index("yours (the diary/compaction cron")
        assert heading < external < own
        # TOOLS.md is the only externally changed file and sits under the
        # external label; every cron-written file sits under the own label.
        ext_section = brief[external:own]
        own_section = brief[own : brief.index("Structured facts created")]
        assert "    - TOOLS.md" in ext_section
        assert "MEMORY.md" not in ext_section
        for f in (
            "CONTEXT.md",
            "MEMORY.md",
            "notes/diaries/2026-09-03.md",
            "notes/diaries/2026-09-04.md",
        ):
            assert f"    - {f}" in own_section
        assert "TOOLS.md" not in own_section
        assert "nothing to log for these" in own_section

    def test_only_self_authored_files_leave_external_empty(self) -> None:
        """The quiet-allowance shape: the external half reads (none)."""
        brief = self._brief(["MEMORY.md", "notes/diaries/2026-09-05.md"])
        external = brief.index("changed by someone else")
        own = brief.index("yours (the diary/compaction cron")
        assert "(none)" in brief[external:own]
        assert "    - MEMORY.md" in brief[own:]
        assert "    - notes/diaries/2026-09-05.md" in brief[own:]

    def test_the_configured_diary_dir_is_listed_as_the_agents(self) -> None:
        from pathlib import Path
        from operations import _build_maintain_brief

        brief = _build_maintain_brief(
            protocol="PROTO",
            now_local="Saturday 2026-09-19 14:00 CEST",
            last_pass_at=None,
            changed_files=["journal/2026-09-19.md", "notes/diaries/2026-09-19.md"],
            own_writes=frozenset(),
            diary_dir="journal",
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas has no messages on record yet.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )
        external = brief.index("changed by someone else")
        own = brief.index("yours (the diary/compaction cron")
        assert "    - notes/diaries/2026-09-19.md" in brief[external:own]
        assert "    - journal/2026-09-19.md" in brief[own:]

    def test_no_changed_files_renders_plain_none(self) -> None:
        """Nothing changed → the single (none) line, no sub-labels at all."""
        brief = self._brief([])
        heading = brief.index("Files of yours changed since last pass:")
        nxt = brief.index("Structured facts created")
        assert brief[heading:nxt].strip().endswith("(none)")
        assert "changed by someone else" not in brief
        assert "yours (the diary/compaction cron" not in brief


# ─── Instruction-file snapshots + the diff a flagged one carries ─


class TestInstructionSnapshots:
    """The four instruction files as the previous pass saw them, and what a
    flagged one resolves to against that copy."""

    def _ws(self, tmp_path: Path, **files: str) -> Path:
        ws = tmp_path / "ws"
        ws.mkdir()
        for name, body in files.items():
            (ws / name).write_text(body)
        return ws

    def test_snapshot_dir_under_data_dir(self) -> None:
        assert maintain_state.snapshot_dir(Path("/data")) == Path(
            "/data/maintain/snapshots"
        )

    def test_snapshots_cover_the_instruction_files_present(
        self, tmp_path: Path
    ) -> None:
        ws = self._ws(
            tmp_path, **{"MAINTAIN.md": "m", "AGENTS.md": "a", "MEMORY.md": "x"}
        )
        texts = maintain_state.read_instruction_files(ws)
        assert texts == {"MAINTAIN.md": "m", "AGENTS.md": "a"}
        snaps = maintain_state.snapshot_dir(tmp_path / "data")
        maintain_state.save_instruction_snapshots(snaps, texts)
        assert sorted(p.name for p in snaps.iterdir()) == ["AGENTS.md", "MAINTAIN.md"]
        assert (snaps / "MAINTAIN.md").read_text() == "m"

    def test_flagged_file_with_a_snapshot_carries_a_unified_diff(
        self, tmp_path: Path
    ) -> None:
        snaps = tmp_path / "snaps"
        maintain_state.save_instruction_snapshots(
            snaps, {"MAINTAIN.md": "one\ntwo\nthree\n"}
        )
        kept, diffs = maintain_state.diff_instruction_files(
            snaps,
            {"MAINTAIN.md": "one\ntwo\nthree\nfour — new entry\n"},
            ["MAINTAIN.md", "notes/x.md"],
        )
        assert kept == ["MAINTAIN.md", "notes/x.md"]
        assert diffs == {
            "MAINTAIN.md": (
                "--- MAINTAIN.md (as your last pass saw it)\n"
                "+++ MAINTAIN.md (now)\n"
                "@@ -2,2 +2,3 @@\n"
                " two\n"
                " three\n"
                "+four — new entry"
            )
        }

    def test_touched_but_identical_file_is_not_a_change(self, tmp_path: Path) -> None:
        """The mtime flag is not evidence of an edit: a file with the same text
        as the copy the last pass saw leaves the changed list, so it cannot
        wake a full pass (a side effect of the diff rather than a second
        mechanism such as a content hash)."""
        snaps = tmp_path / "snaps"
        maintain_state.save_instruction_snapshots(snaps, {"MAINTAIN.md": "same\n"})
        kept, diffs = maintain_state.diff_instruction_files(
            snaps,
            {"MAINTAIN.md": "same\n"},
            ["MAINTAIN.md", "notes/x.md"],
        )
        assert kept == ["notes/x.md"]
        assert diffs == {}

    def test_flagged_file_without_a_snapshot_stays_flagged_without_a_diff(
        self,
        tmp_path: Path,
    ) -> None:
        kept, diffs = maintain_state.diff_instruction_files(
            tmp_path / "absent",
            {"AGENTS.md": "a\n"},
            ["AGENTS.md"],
        )
        assert kept == ["AGENTS.md"]
        assert diffs == {}

    def test_non_instruction_files_pass_through(self, tmp_path: Path) -> None:
        snaps = tmp_path / "snaps"
        maintain_state.save_instruction_snapshots(snaps, {"MAINTAIN.md": "m\n"})
        changed = ["MEMORY.md", "notes/diaries/2026-09-10.md", "notes/a.md"]
        kept, diffs = maintain_state.diff_instruction_files(
            snaps,
            {"MAINTAIN.md": "m\n"},
            changed,
        )
        assert kept == changed
        assert diffs == {}


class TestInstructionDiffInBrief:
    """A flagged instruction file brings its diff into the brief, under the flag."""

    def _brief(self, changed_files: list[str], diffs: dict[str, str]) -> str:
        from pathlib import Path
        from operations import _build_maintain_brief

        return _build_maintain_brief(
            protocol="PROTO",
            now_local="Thursday 2026-09-10 22:00 CEST",
            last_pass_at=None,
            changed_files=changed_files,
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs=diffs,
            new_facts=[],
            span_last_user_at=None,
            conflicts=[],
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas has no messages on record yet.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )

    def test_diff_renders_under_the_flag(self) -> None:
        diff = (
            "--- MAINTAIN.md (as your last pass saw it)\n+++ MAINTAIN.md (now)\n"
            "@@ -1 +1,2 @@\n old\n+new line"
        )
        brief = self._brief(["MAINTAIN.md", "MEMORY.md"], {"MAINTAIN.md": diff})
        external = brief.index("changed by someone else")
        own = brief.index("yours (the diary/compaction cron")
        section = brief[external:own]
        assert "    - MAINTAIN.md — what moved since your last pass" in section
        assert "        +++ MAINTAIN.md (now)" in section
        assert "        +new line" in section
        assert section.index("- MAINTAIN.md") < section.index("+new line")
        assert "+new line" not in brief[own:]

    def test_no_snapshot_renders_the_flag_alone(self) -> None:
        brief = self._brief(["AGENTS.md"], {})
        assert "    - AGENTS.md (no copy from an earlier pass on record" in brief
        assert "+++" not in brief

    def test_vault_files_carry_no_diff_line(self) -> None:
        brief = self._brief(["notes/idea.md"], {})
        assert "    - notes/idea.md\n" in brief
        assert "no copy from an earlier pass" not in brief

    def test_diff_is_capped_by_line_with_the_rest_counted(self) -> None:
        from operations import _MAX_DIFF_LINES

        header = [
            "--- SOUL.md (as your last pass saw it)",
            "+++ SOUL.md (now)",
            "@@ -1 +1,90 @@",
        ]
        body = [f"+line {i}" for i in range(_MAX_DIFF_LINES + 25)]
        brief = self._brief(["SOUL.md"], {"SOUL.md": "\n".join(header + body)})
        last_shown = _MAX_DIFF_LINES - len(header) - 1
        assert f"        +line {last_shown}\n" in brief
        assert f"+line {last_shown + 1}" not in brief
        hidden = len(header) + len(body) - _MAX_DIFF_LINES
        assert f"        … +{hidden} more diff lines" in brief


class TestInstructionSnapshotLifecycle:
    """Snapshots are written by a real pass and read by the next. The two
    failures they guard are the assertions: a second same-day edit read as
    already reconciled, and a touched file waking a full pass."""

    async def _run(
        self, workspace: Path, data_dir: Path
    ) -> tuple[dict[str, Any], AsyncMock]:
        pm = AsyncMock()
        with patch("operations.run_maintenance", AsyncMock(return_value=({}, []))):
            result = await ops.handle_maintain(
                _config(workspace, data_dir),
                _pool(last_user_epoch=None),
                None,
                _session_mgr(),
                pm,
                _lock_factory(),
            )
        return result, pm

    @pytest.mark.asyncio
    async def test_first_pass_flags_without_a_diff_and_writes_the_copies(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        result, pm = await self._run(workspace, data_dir)
        assert result["outcome"] == "ran"
        assert result["instruction_diffs"] == []
        text = pm.await_args.kwargs["text"]
        assert "    - MAINTAIN.md (no copy from an earlier pass on record" in text
        snaps = maintain_state.snapshot_dir(data_dir)
        assert (snaps / "MAINTAIN.md").read_text() == (
            workspace / "MAINTAIN.md"
        ).read_text()

    @pytest.mark.asyncio
    async def test_second_edit_shows_exactly_what_moved(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        first, _ = await self._run(workspace, data_dir)
        assert first["outcome"] == "ran"
        protocol = workspace / "MAINTAIN.md"
        protocol.write_text(
            protocol.read_text()
            + "\n## What changed here recently\n- 2026-09-09 · a new entry addressed to you\n"
        )
        _touch_after_pass(protocol)
        second, pm = await self._run(workspace, data_dir)
        assert second["outcome"] == "ran"
        assert second["trigger"] == "substance"
        assert second["instruction_diffs"] == ["MAINTAIN.md"]
        text = pm.await_args.kwargs["text"]
        assert "    - MAINTAIN.md — what moved since your last pass" in text
        assert "        +++ MAINTAIN.md (now)" in text
        assert "        +- 2026-09-09 · a new entry addressed to you" in text
        # The snapshot now holds the edited text, so a third pass diffs from here.
        snaps = maintain_state.snapshot_dir(data_dir)
        assert (snaps / "MAINTAIN.md").read_text() == protocol.read_text()

    @pytest.mark.asyncio
    async def test_touched_but_identical_file_does_not_wake_a_pass(
        self,
        workspace: Path,
        data_dir: Path,
    ) -> None:
        first, _ = await self._run(workspace, data_dir)
        assert first["outcome"] == "ran"
        _touch_after_pass(workspace / "MAINTAIN.md")
        second, pm = await self._run(workspace, data_dir)
        assert second["outcome"] == "skipped_nothing_new"
        pm.assert_not_awaited()


# ─── Conflicts block in the brief ────────────────────────────────


class TestConflictsBlock:
    """The capped conflicts block appears in the brief when pairs exist."""

    def _make_conflict(
        self,
        entity: str,
        attribute: str,
        id1: int,
        val1: str,
        id2: int,
        val2: str,
    ) -> dict[str, Any]:
        return {
            "entity": entity,
            "attribute": attribute,
            "id1": id1,
            "val1": val1,
            "id2": id2,
            "val2": val2,
        }

    def _brief(self, conflicts: list[dict[str, Any]]) -> str:
        from pathlib import Path
        from operations import _build_maintain_brief

        return _build_maintain_brief(
            protocol="PROTO",
            now_local="Monday 2026-07-18 10:00 UTC",
            last_pass_at=None,
            changed_files=[],
            own_writes=frozenset(),
            diary_dir=SAMPLE_DIARY_DIR,
            instruction_diffs={},
            new_facts=[],
            span_last_user_at=None,
            conflicts=conflicts,
            twins=[],
            episodes=[],
            conversation="",
            conversation_continues=False,
            idle_line="Nicolas has no messages on record yet.",
            ledger_path=Path("/data/workspace/LEDGER.md"),
            pronouns=_HE,
        )

    def test_no_conflicts_omits_block(self) -> None:
        """Zero conflicts → the block is absent so the brief stays unchanged."""
        brief = self._brief([])
        assert "Fact pairs" not in brief
        assert "duplicates or contradictions" not in brief

    def test_conflicts_block_present_and_structured(self) -> None:
        """When conflicts exist the block appears with entity/attribute/ids."""
        conflict = self._make_conflict(
            "nicolas",
            "attended_event",
            1,
            "Trade-fair AI workshop, May 2026",
            2,
            "Trade-fair AI workshop, May 2026",
        )
        brief = self._brief([conflict])
        assert "Fact pairs flagged as possible duplicates or contradictions" in brief
        assert "nicolas" in brief
        assert "attended_event" in brief
        assert "[#1]" in brief
        assert "[#2]" in brief

    def test_conflicts_cap_limits_shown_pairs(self) -> None:
        """Only the first 15 pairs are shown; total count is reported."""
        from operations import _MAX_CONFLICT_PAIRS

        # Use non-overlapping id pairs: pair i → id1=i*2-1, id2=i*2.
        # This avoids the id2 of pair N equalling the id1 of pair N+1.
        conflicts = [
            self._make_conflict("e", "a", i * 2 - 1, f"val{i}", i * 2, f"xval{i}")
            for i in range(1, _MAX_CONFLICT_PAIRS + 5)  # 19 pairs (4 over cap)
        ]
        brief = self._brief(conflicts)
        assert f"{len(conflicts)} total" in brief
        assert f"showing the {_MAX_CONFLICT_PAIRS} oldest" in brief
        # Last shown pair uses id1=2*15-1=29; first uncapped uses id1=2*16-1=31.
        last_shown_id = _MAX_CONFLICT_PAIRS * 2 - 1
        first_uncapped_id = (_MAX_CONFLICT_PAIRS + 1) * 2 - 1
        assert f"[#{last_shown_id}]" in brief
        assert f"[#{first_uncapped_id}]" not in brief

    def test_conflicts_under_cap_shows_total_only(self) -> None:
        """Fewer than cap pairs: 'N total' without 'showing the N oldest'."""
        conflicts = [
            self._make_conflict("e", "a", 1, "v1", 2, "v2"),
            self._make_conflict("e", "b", 3, "v3", 4, "v4"),
        ]
        brief = self._brief(conflicts)
        assert "2 total" in brief
        assert "showing" not in brief


# ─── Post-compaction watermark re-point ──────────────────────────


class TestAdvanceConsolidationAfterCompaction:
    """Contract: re-point the watermark at the rewritten post-compaction list.

    Compaction keeps a verbatim tail the pre-destructive harvest already
    consolidated; without the re-point the next harvest re-presents it and the
    conversation lands in durable memory twice.
    """

    @staticmethod
    def _session(contact: str, *, compactions: int, messages: int) -> Any:
        session = AsyncMock()
        session.id = "sess-1"
        session.contact = contact
        session.compaction_count = compactions
        session.messages = [{"role": "user"}] * messages
        return session

    @pytest.mark.asyncio
    async def test_user_session_watermark_advances_to_rewritten_list(self) -> None:
        pool = _pool()
        session = self._session("user:Nicolas", compactions=8, messages=14)

        with patch(
            "consolidation.update_consolidation_state", new_callable=AsyncMock
        ) as mock_update:
            await ops.advance_consolidation_after_compaction(
                session, pool, _lock_factory()
            )

        mock_update.assert_awaited_once_with("sess-1", 8, 14, pool)

    @pytest.mark.asyncio
    async def test_non_user_session_is_skipped(self) -> None:
        """Non-user sessions never consolidate — and the gate must precede the
        lock, since a maintenance-session compaction runs inside a caller that
        already holds this non-reentrant lock."""
        pool = _pool()
        session = self._session("system:maintenance", compactions=2, messages=9)
        lock_factory = _lock_factory()

        async with lock_factory(ops._MAINTAIN_SESSION_KEY):
            with patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update:
                await asyncio.wait_for(
                    ops.advance_consolidation_after_compaction(
                        session, pool, lock_factory
                    ),
                    timeout=1.0,
                )

        mock_update.assert_not_awaited()


class TestHarvestSpanGate:
    """Contract: a span with no real user message is consumed, not harvested.

    The harvest reads the span itself (``consolidation.span_has_user_message``)
    under the maintenance lock — the caller no longer guesses via session-level
    proxies (the ``session_was_empty`` proxy missed a session holding only the
    agent's own reach-out). A declined span's watermark must still advance, or
    the session-close hook harvests the identical span moments later and the
    cost is relocated rather than removed.
    """

    @staticmethod
    def _session(messages: list[dict[str, Any]]) -> Any:
        session = AsyncMock()
        session.id = "sess-diary"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = messages
        return session

    @staticmethod
    def _unharvested_pool() -> AsyncMock:
        """Pool with no consolidation_state row — the whole span is unprocessed."""
        pool = _pool()
        pool.fetchrow = AsyncMock(return_value=None)
        return pool

    async def _harvest(
        self, session: Any, tmp_path: Path
    ) -> tuple[dict[str, Any], AsyncMock, AsyncMock]:
        pool = self._unharvested_pool()
        process_message = AsyncMock()
        with patch(
            "consolidation.update_consolidation_state", new_callable=AsyncMock
        ) as mock_update:
            result = await ops.harvest_conversation(
                session,
                _config(tmp_path, tmp_path),
                pool,
                process_message,
                _lock_factory(),
                mid_conversation=False,
            )
        return result, process_message, mock_update

    @pytest.mark.asyncio
    async def test_diary_only_span_declines_and_advances_watermark(
        self, tmp_path: Path
    ) -> None:
        """The nightly diary turn (synthetic user row) is not conversation."""
        session = self._session(
            [
                {
                    "role": "user",
                    "synthetic": True,
                    "content": "[AUTOMATED DAILY MAINTENANCE] write today's diary",
                },
                {"role": "agent", "content": "diary written"},
            ]
        )
        result, process_message, mock_update = await self._harvest(session, tmp_path)

        process_message.assert_not_awaited()
        mock_update.assert_awaited_once()
        assert mock_update.await_args.args[:3] == ("sess-diary", 0, 2)
        assert result == {"ok_to_compact": True, "harvested": False}
        # ok_to_compact must stay True: returning False stalls compaction on
        # every quiet night instead of skipping one harvest.
        assert result["ok_to_compact"] is True

    @pytest.mark.asyncio
    async def test_reachout_only_span_declines(self, tmp_path: Path) -> None:
        """An unanswered reach-out is the agent's output awaiting a reply, not
        conversation — a case an empty-session proxy misses."""
        session = self._session(
            [
                {
                    "role": "user",
                    "synthetic": True,
                    "content": "[external trigger: scheduled check-in]",
                },
                {"role": "agent", "content": "reached out about the hike"},
            ]
        )
        result, process_message, mock_update = await self._harvest(session, tmp_path)

        process_message.assert_not_awaited()
        assert mock_update.await_args.args[:3] == ("sess-diary", 0, 2)
        assert result == {"ok_to_compact": True, "harvested": False}

    @pytest.mark.asyncio
    async def test_real_user_message_in_span_dispatches(self, tmp_path: Path) -> None:
        """A span holding a message the user actually wrote must harvest."""
        session = self._session(
            [
                {"role": "user", "synthetic": False, "content": "hey, quick question"},
                {"role": "agent", "content": "here's the answer"},
            ]
        )
        result, process_message, mock_update = await self._harvest(session, tmp_path)

        process_message.assert_awaited_once()
        assert mock_update.await_args.args[:3] == ("sess-diary", 0, 2)
        assert result == {"ok_to_compact": True, "harvested": True}

    @pytest.mark.asyncio
    async def test_legacy_unmarked_user_row_dispatches(self, tmp_path: Path) -> None:
        """Rows persisted before the synthetic marker existed count as the
        user — the conservative direction: a false positive costs one pass,
        a false negative would silently consume a real reply."""
        session = self._session(
            [
                {
                    "role": "user",
                    "content": "[AUTOMATED DAILY MAINTENANCE] write today's diary",
                },
                {"role": "agent", "content": "diary written"},
            ]
        )
        result, process_message, mock_update = await self._harvest(session, tmp_path)

        process_message.assert_awaited_once()
        assert mock_update.await_args.args[:3] == ("sess-diary", 0, 2)
        assert result == {"ok_to_compact": True, "harvested": True}


# ─── Spans past the brief's conversation cap ─────────────────────


def _fenced_span(rows: int, chars_per_row: int) -> list[dict[str, Any]]:
    """Alternating user/agent rows, each fenced by its own open/close marker.

    Row *i* opens with ``[mNN]`` and closes with ``[/mNN]``, so a brief carries
    the row whole exactly when it holds both — and a row cut at the cap shows
    up as an opener without its closer.
    """
    span: list[dict[str, Any]] = []
    for i in range(rows):
        body = f"[m{i:02d}] " + "x" * (chars_per_row - 14) + f" [/m{i:02d}]"
        span.append(
            {"role": "user", "content": body}
            if i % 2 == 0
            else {"role": "agent", "text": body}
        )
    return span


def _rows_carried(brief: str, rows: int) -> list[int]:
    """Indices of the fenced rows *brief* carries, cut or whole."""
    return [i for i in range(rows) if f"[m{i:02d}] " in brief]


# 48 rows x 2,500 chars: ~120k chars, ~15.5k cl100k tokens of conversation,
# three times the brief's budget on a 20,000-token window
# (``operations._conversation_budget``: a quarter of it).
_LONG_ROWS = 48
_LONG_ROW_CHARS = 2_500
_SMALL_WINDOW = 20_000


class TestHarvestCoversASpanPastTheCap:
    """Contract: every row of the span is on record before the watermark passes it.

    The brief's conversation has a budget (a share of the model's window),
    and the harvest used to advance the watermark to the end of the span
    regardless — so a longer span lost its tail twice over: the brief never showed it, and the watermark said
    it had been harvested, so compaction summarized it away and no later
    harvest re-presented it. The callers are destructive (a compaction, a
    session close), so the harvest owes them the whole span in one call:
    consecutive slices, one turn each, the watermark moving to the end of a
    slice only once that slice's turn has completed.

    Real Postgres for the watermark: its value at each dispatch is the
    evidence. Only the model turn (``process_message``) is stubbed.
    """

    @staticmethod
    def _session(messages: list[dict[str, Any]]) -> Any:
        session = AsyncMock()
        session.id = "sess-long"
        session.contact = "user:Nicolas"
        session.compaction_count = 0
        session.messages = messages
        return session

    @staticmethod
    async def _watermark(pool: Any) -> int | None:
        mark: int | None = await pool.fetchval(
            "SELECT last_message_count FROM knowledge.consolidation_state "
            "WHERE session_id = $1",
            "sess-long",
        )
        return mark

    @pytest.mark.asyncio
    async def test_span_past_the_cap_is_harvested_whole_before_the_watermark_reaches_its_end(
        self, pool: Any, tmp_path: Path
    ) -> None:
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        dispatched: list[tuple[str, int | None]] = []

        async def process_message(**kwargs: Any) -> bool:
            dispatched.append((kwargs["text"], await self._watermark(pool)))
            return True

        result = await ops.harvest_conversation(
            self._session(messages),
            _config(tmp_path, tmp_path, window=_SMALL_WINDOW),
            pool,
            process_message,
            _lock_factory(),
            mid_conversation=False,
        )

        assert result == {"ok_to_compact": True, "harvested": True}
        assert len(dispatched) >= 2
        # Every row reaches exactly one brief, and reaches it whole.
        for i in range(len(messages)):
            holders = [brief for brief, _ in dispatched if f"[m{i:02d}] " in brief]
            assert len(holders) == 1, f"row {i} is carried by {len(holders)} briefs"
            assert f"[/m{i:02d}]" in holders[0], f"row {i} is carried cut"
        # Each slice's turn ran with the watermark exactly where its own
        # conversation begins: the end of the slice before it, never further.
        for brief, mark in dispatched:
            first_row = _rows_carried(brief, len(messages))[0]
            assert mark == (first_row or None)
        # The end of the span is recorded only once the last slice completed.
        assert await self._watermark(pool) == len(messages)

    @pytest.mark.asyncio
    async def test_a_failed_slice_blocks_compaction_and_the_retry_starts_where_the_last_completed_slice_ended(
        self, pool: Any, tmp_path: Path
    ) -> None:
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        session = self._session(messages)
        config = _config(tmp_path, tmp_path, window=_SMALL_WINDOW)
        outcomes = iter([True, False])

        async def second_turn_fails(**_: Any) -> bool:
            return next(outcomes)

        result = await ops.harvest_conversation(
            session,
            config,
            pool,
            second_turn_fails,
            _lock_factory(),
            mid_conversation=True,
        )
        assert result == {"ok_to_compact": False, "harvested": True}
        mark = await self._watermark(pool)
        assert mark is not None and 0 < mark < len(messages)

        retried: list[str] = []

        async def process_message(**kwargs: Any) -> bool:
            retried.append(kwargs["text"])
            return True

        result = await ops.harvest_conversation(
            session,
            config,
            pool,
            process_message,
            _lock_factory(),
            mid_conversation=True,
        )
        assert result == {"ok_to_compact": True, "harvested": True}
        carried = sorted(
            i for brief in retried for i in _rows_carried(brief, len(messages))
        )
        assert carried == list(range(mark, len(messages)))
        assert await self._watermark(pool) == len(messages)


class TestMaintainPassRecordsOnlyWhatItsBriefCarried:
    """Contract: the pass's watermark stops where its brief's conversation stops.

    One pass carries at most the budget's worth of conversation (the full
    MAINTAIN.md protocol runs once per pass, not once per slice). The rest
    stays unconsolidated for the next harvest — the next pass, or the
    compaction/close harvest, which slices — instead of being marked
    harvested unseen.
    """

    @pytest.mark.asyncio
    async def test_watermark_advances_to_the_end_of_the_carried_rows(
        self, workspace: Path, data_dir: Path
    ) -> None:
        messages = _fenced_span(_LONG_ROWS, _LONG_ROW_CHARS)
        session = AsyncMock()
        session.id = "sess-user"
        session.compaction_count = 0
        session.messages = messages
        mgr = AsyncMock()
        mgr.list_contacts = AsyncMock(return_value=["user:Nicolas"])
        mgr.get_or_create = AsyncMock(return_value=session)
        pool = _pool(last_user_epoch=None)
        pool.fetchrow = AsyncMock(return_value=None)  # nothing consolidated yet
        pm = AsyncMock(return_value=True)

        with (
            patch("operations.run_maintenance", AsyncMock(return_value=({}, []))),
            patch(
                "consolidation.update_consolidation_state", new_callable=AsyncMock
            ) as mock_update,
        ):
            result = await ops.handle_maintain(
                _config(workspace, data_dir, window=_SMALL_WINDOW),
                pool,
                None,
                mgr,
                pm,
                _lock_factory(),
            )

        assert result["outcome"] == "ran"
        brief = pm.await_args.kwargs["text"]
        mock_update.assert_awaited_once()
        session_id, compaction_count, mark, _ = mock_update.await_args.args
        assert (session_id, compaction_count) == ("sess-user", 0)
        assert 0 < mark < len(messages)
        assert _rows_carried(brief, len(messages)) == list(range(mark))
        assert all(f"[/m{i:02d}]" in brief for i in range(mark))
