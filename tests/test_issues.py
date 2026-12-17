"""report_issue files a defect the agent hit for its operator to triage.

The tool writes one ``issue`` row into ``sessions.events`` of the session the
turn runs in, and nothing else: no network call, no file, no message. The
operator's monitoring reads those rows. What reaches that row is held by code,
not by the model: each field one line with no control characters and under
its limit, no value of a secret the daemon holds, at most a day's cap, and the
same defect filed once a week.

Real test Postgres through the ``pool`` fixture.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from config import SUBAGENT_DENY_DEFAULT
from tools import issues, set_dispatching_session, set_dispatching_talker

_SESSION = "sess-issue-1"


@pytest.fixture
async def filing(pool: Any) -> Any:
    """A turn of the user session, with the tool wired to the test pool."""
    await pool.execute(
        "INSERT INTO sessions.sessions (id, contact, model) VALUES ($1, $2, $3)",
        _SESSION,
        "user:nicolas",
        "test-model",
    )
    set_dispatching_session(_SESSION)
    set_dispatching_talker("user")
    issues.configure(pool=pool)
    yield pool
    issues.configure(pool=None)
    set_dispatching_session("")
    set_dispatching_talker("")


async def _rows(pool: Any) -> list[Any]:
    return list(
        await pool.fetch(
            "SELECT id, session_id, payload FROM sessions.events "
            "WHERE event_type = 'issue' ORDER BY id"
        )
    )


async def _report(
    what: str = "memory_get returns a deleted file",
    evidence: str = "memory_get MEMORY.md 2026-10-15 14:02Z: Error: no such file",
    impact: str = "the agent could not read its own index",
) -> str:
    return await issues.tool_report_issue(what=what, evidence=evidence, impact=impact)


class TestFiling:
    async def test_a_report_is_one_issue_row_in_the_turns_session(
        self, filing: Any
    ) -> None:
        result = await _report()

        rows = await _rows(filing)
        assert len(rows) == 1
        row = rows[0]
        assert row["session_id"] == _SESSION
        payload = json.loads(row["payload"])
        assert payload["what"] == "memory_get returns a deleted file"
        assert payload["evidence"].startswith("memory_get MEMORY.md")
        assert payload["impact"] == "the agent could not read its own index"
        assert payload["talker"] == "user"
        assert (
            result
            == f"Filed as issue #{row['id']}. The maintainers read it at their next daily review."
        )

    async def test_each_field_is_stored_as_one_line_without_control_characters(
        self, filing: Any
    ) -> None:
        await _report(
            what="tts\nfails\t on long  scripts\x07",
            evidence="tts 14:02Z:\r\nError: 500",
            impact="no voice\x00note",
        )

        payload = json.loads((await _rows(filing))[0]["payload"])
        assert payload["what"] == "tts fails on long scripts"
        assert payload["evidence"] == "tts 14:02Z: Error: 500"
        assert payload["impact"] == "no voice note"

    async def test_a_field_over_its_limit_is_refused_and_nothing_is_filed(
        self, filing: Any
    ) -> None:
        result = await _report(evidence="x" * (issues.EVIDENCE_MAX + 1))

        assert result.startswith("Error: evidence is")
        assert str(issues.EVIDENCE_MAX) in result
        assert await _rows(filing) == []

    async def test_an_empty_what_is_refused(self, filing: Any) -> None:
        result = await _report(what=" \n\t ")

        assert result.startswith("Error: what is empty")
        assert await _rows(filing) == []

    async def test_an_empty_evidence_or_impact_is_filed(self, filing: Any) -> None:
        result = await _report(evidence="", impact="")

        assert result.startswith("Filed as issue #")
        payload = json.loads((await _rows(filing))[0]["payload"])
        assert payload["evidence"] == "" and payload["impact"] == ""


class TestNoSecrets:
    async def test_the_value_of_a_secret_the_daemon_holds_is_refused(
        self,
        filing: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        secret = "tok-7f3a9c1e5b2d8f4a6c0e"
        monkeypatch.setenv("LUCYD_TEST_HTTP_TOKEN", secret)

        result = await _report(
            evidence=f"curl -H 'Authorization: Bearer {secret}' failed"
        )

        assert result.startswith("Error:")
        assert "LUCYD_TEST_HTTP_TOKEN" in result
        assert secret not in result
        assert await _rows(filing) == []

    async def test_the_password_inside_a_url_setting_is_refused(
        self,
        filing: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(
            "LUCYD_TEST_DATABASE_URL", "postgres://lucyd:Zq7wPp2Lk9xV@db:5432/agent"
        )

        result = await _report(evidence="psql login as lucyd with Zq7wPp2Lk9xV refused")

        assert result.startswith("Error:")
        assert "LUCYD_TEST_DATABASE_URL" in result
        assert "Zq7wPp2Lk9xV" not in result
        assert await _rows(filing) == []

    async def test_a_plain_setting_under_the_agent_prefix_does_not_block_a_report(
        self,
        filing: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``LUCYD_CONFIG=/config/lucyd.toml`` is a path the agent may cite, not a credential."""
        monkeypatch.setenv("LUCYD_TEST_CONFIG", "/config/lucyd.toml")

        result = await _report(
            evidence="/config/lucyd.toml [tools] enabled lists a tool that registers nothing"
        )

        assert result.startswith("Filed as issue #")

    async def test_a_short_value_of_a_secret_name_does_not_block_a_report(
        self,
        filing: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A flag like ``LUCYD_DEBUG_PASS=1`` is no secret worth refusing a report over."""
        monkeypatch.setenv("LUCYD_TEST_PASS", "1")

        result = await _report(what="exec exit 1 on a heredoc")

        assert result.startswith("Filed as issue #")


class TestRate:
    async def test_the_same_what_within_seven_days_is_filed_once(
        self, filing: Any
    ) -> None:
        first = await _report()
        second = await _report(
            what="  Memory_get returns a DELETED file ", evidence="again 15:00Z"
        )

        rows = await _rows(filing)
        assert len(rows) == 1
        assert first.startswith(f"Filed as issue #{rows[0]['id']}")
        assert second.startswith(f"Already filed as issue #{rows[0]['id']}")

    async def test_the_same_what_older_than_seven_days_is_filed_again(
        self, filing: Any
    ) -> None:
        await _report()
        await filing.execute(
            "UPDATE sessions.events SET created_at = now() - interval '8 days' WHERE event_type = 'issue'"
        )

        result = await _report()

        assert result.startswith("Filed as issue #")
        assert len(await _rows(filing)) == 2

    async def test_a_report_past_the_daily_cap_is_refused(self, filing: Any) -> None:
        for n in range(issues.DAILY_CAP):
            assert (await _report(what=f"defect {n}")).startswith("Filed as issue #")

        result = await _report(what="one too many")

        assert result.startswith("Error:")
        assert f"{issues.DAILY_CAP} issues" in result
        assert len(await _rows(filing)) == issues.DAILY_CAP

    async def test_issues_older_than_a_day_do_not_count_toward_the_cap(
        self, filing: Any
    ) -> None:
        for n in range(issues.DAILY_CAP):
            await _report(what=f"defect {n}")
        await filing.execute(
            "UPDATE sessions.events SET created_at = now() - interval '25 hours' WHERE event_type = 'issue'"
        )

        assert (await _report(what="a new day")).startswith("Filed as issue #")

    async def test_parallel_reports_never_pass_the_cap(self, filing: Any) -> None:
        """Tool calls of one model turn run in parallel: the cap still holds."""
        results = await asyncio.gather(
            *(_report(what=f"parallel defect {n}") for n in range(issues.DAILY_CAP + 3))
        )

        assert (
            sum(r.startswith("Filed as issue #") for r in results) == issues.DAILY_CAP
        )
        assert len(await _rows(filing)) == issues.DAILY_CAP


class TestWhoMayFile:
    async def test_outside_a_turn_nothing_is_filed(self, filing: Any) -> None:
        set_dispatching_session("")

        result = await _report()

        assert result.startswith("Error:")
        assert await _rows(filing) == []

    def test_sub_agents_are_denied_the_tool_by_default(self) -> None:
        """Helpers read, the agent writes: a helper's finding comes back to the agent first."""
        assert "report_issue" in SUBAGENT_DENY_DEFAULT

    def test_a_script_cannot_call_the_tool(self) -> None:
        from tools import scripting

        assert "report_issue" not in scripting._SCRIPT_SAFE_TOOLS

    def test_every_talker_is_offered_the_tool(self) -> None:
        spec = next(t for t in issues.TOOLS if t.name == "report_issue")
        assert spec.talkers is None

    def test_the_tool_schema_states_each_limit(self) -> None:
        spec = next(t for t in issues.TOOLS if t.name == "report_issue")
        props = spec.input_schema["properties"]
        assert props["what"]["maxLength"] == issues.WHAT_MAX
        assert props["evidence"]["maxLength"] == issues.EVIDENCE_MAX
        assert props["impact"]["maxLength"] == issues.IMPACT_MAX
        assert spec.input_schema["required"] == ["what", "evidence", "impact"]
