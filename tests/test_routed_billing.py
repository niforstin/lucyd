"""A routed call bills at the model it ran on, not at primary's rates.

``[models.routing]`` sends compaction and sub-agents to their own
``[models.<name>]`` section, but both paths recorded the call against
``[models.primary]``: an Opus sub-agent under a Sonnet primary landed in
``metering.costs`` at ~40 % of what it cost, a cheaper route over-reported,
and the Prometheus call labels (taken from the provider that ran) disagreed
with the cost row (taken from primary's config).

``LucydDaemon.cost_context_for(role)`` now reads the same
``[models.<name>]`` section ``get_provider(role)`` built the call's provider
from, so rates, currency, provider label and model name cannot name a
different model than the one that answered — and a role with no route, or
one whose provider could not be created, bills at primary exactly as it runs
on primary.
"""

from __future__ import annotations

from typing import Any

import pytest

import maintain_state
from config import Config
from context import ContextBuilder
from conversion import CurrencyConverter
from lucyd import LucydDaemon
from metering import MeteringDB
from pipeline import _MessageState
from providers import CostContext, LLMProvider
from session import Session, SessionManager
from tools import ToolRegistry

_PRIMARY = {
    "provider": "anthropic",
    "model": "sonnet-primary",
    "cost_per_mtok": [3.0, 15.0],
    "currency": "EUR",
}
_ROUTED = {
    "provider": "smoke-local",
    "model": "opus-routed",
    "cost_per_mtok": [5.0, 25.0],
    "currency": "USD",
}
# A route whose provider cannot be created: api_key_env names a variable the
# fixture unsets, which is the ValueError get_provider falls back to primary on.
_UNUSABLE = {
    "provider": "anthropic",
    "model": "keyless-route",
    "api_key_env": "LUCYD_TEST_ABSENT_KEY",
    "cost_per_mtok": [99.0, 99.0],
    "currency": "USD",
}

_PRIMARY_BILLING = ("sonnet-primary", "anthropic", [3.0, 15.0], "EUR")
_ROUTED_BILLING = ("opus-routed", "smoke-local", [5.0, 25.0], "USD")

# static-rate FX: a USD row is converted and carries fx_rate, an EUR row is not.
_FX_RATE = 2.0


def _billing(cost: CostContext) -> tuple[str, str, list[float], str]:
    """The four fields that decide what a call costs and who is billed."""
    return (cost.model_name, cost.provider_name, cost.cost_rates, cost.currency)


@pytest.fixture
def make_daemon(minimal_toml_data, tmp_path, tmp_workspace, monkeypatch):
    """A daemon with its primary provider live and a given routing table."""
    monkeypatch.delenv("LUCYD_TEST_ABSENT_KEY", raising=False)
    monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)

    def _make(
        routing: dict[str, str], models: dict[str, dict[str, Any]] | None = None
    ) -> LucydDaemon:
        data = minimal_toml_data
        data["agent"]["workspace"] = str(tmp_workspace)
        data["paths"] = {
            "data_dir": str(tmp_path / "data"),
            "state_dir": str(tmp_path / "state"),
            "log_file": str(tmp_path / "lucyd.log"),
        }
        data["models"]["primary"] = dict(_PRIMARY)
        data["models"].update(models or {})
        data["models"]["routing"] = routing
        daemon = LucydDaemon(Config(data))
        daemon._init_provider()
        return daemon

    return _make


class TestRoleBillingResolution:
    """Which ``[models.*]`` section a role's cost fields come from."""

    def test_routed_role_bills_at_the_routed_model(self, make_daemon):
        daemon = make_daemon({"subagent": "opus-route"}, {"opus-route": dict(_ROUTED)})

        cost = daemon.cost_context_for("subagent", "s-1", "subagent")

        assert _billing(cost) == _ROUTED_BILLING
        # ... and it is the section the call's provider was built from.
        assert daemon.get_provider("subagent").model == "opus-routed"

    def test_unrouted_role_bills_at_primary(self, make_daemon):
        """The common case: no routing entry, so the role runs and bills primary."""
        daemon = make_daemon({})

        assert daemon.get_provider("compaction") is daemon.provider
        assert (
            _billing(daemon.cost_context_for("compaction", "s-2", "agentic"))
            == _PRIMARY_BILLING
        )

    def test_unusable_route_bills_at_primary_because_it_runs_on_primary(
        self, make_daemon
    ):
        """A route whose provider cannot be created falls back — billing with it."""
        daemon = make_daemon({"compaction": "keyless"}, {"keyless": dict(_UNUSABLE)})

        assert daemon.get_provider("compaction") is daemon.provider
        assert (
            _billing(daemon.cost_context_for("compaction", "s-3", "agentic"))
            == _PRIMARY_BILLING
        )

    def test_session_call_type_and_metering_are_the_daemon_s(self, make_daemon):
        """Only the rates are read off the role; attribution stays the caller's."""
        daemon = make_daemon({"subagent": "opus-route"}, {"opus-route": dict(_ROUTED)})
        daemon.metering_db = MeteringDB(pool=None)  # type: ignore[arg-type]
        daemon.converter = CurrencyConverter(
            api_url="", static_rate=_FX_RATE, cache_ttl_seconds=0
        )

        cost = daemon.cost_context_for("subagent", "sess-7", "subagent")

        assert (cost.session_id, cost.call_type) == ("sess-7", "subagent")
        assert cost.metering is daemon.metering_db
        assert cost.converter is daemon.converter


class _SpySessionManager(SessionManager):
    """Records the provider and cost context ``_compact_session`` hands over."""

    def __init__(self, pool: Any) -> None:
        super().__init__(pool)
        self.compaction_provider: LLMProvider | None = None
        self.compaction_cost: CostContext | None = None

    async def compact_session(
        self,
        session: Session,
        provider: LLMProvider,
        compaction_prompt: str,
        trace_id: str = "",
        **kwargs: Any,
    ) -> None:
        self.compaction_provider = provider
        self.compaction_cost = kwargs["cost"]


def _ctx(session: Session, trace_id: str) -> _MessageState:
    """A turn's state bag as process_message fills it.

    The primary model's name is all the billing it carries: the rates are
    resolved through ``cost_context_for``, which a routed compaction used to
    take from here instead.
    """
    return _MessageState(
        text="hi",
        sender="testuser",
        talker="user",
        trace_id=trace_id,
        session=session,
        model_name=_PRIMARY["model"],
    )


def _wire_pipeline(
    daemon: LucydDaemon, pool: Any, workspace: Any
) -> _SpySessionManager:
    """Build the daemon's real pipeline over a session manager that records."""
    spy = _SpySessionManager(pool)
    daemon.pool = pool
    daemon.metering_db = MeteringDB(pool)
    daemon.session_mgr = spy
    daemon.context_builder = ContextBuilder(
        workspace=workspace,
        stable_files=daemon.config.context_stable,
        semi_stable_files=daemon.config.context_semi_stable,
        self_writes=maintain_state.self_writes_path(daemon.config.data_dir),
    )
    daemon.tool_registry = ToolRegistry()
    daemon._ensure_pipeline()
    return spy


class TestRoutedCompactionBilling:
    """``_compact_session`` runs on the compaction role's provider."""

    @pytest.mark.asyncio
    async def test_routed_compaction_bills_at_the_routed_model(
        self,
        make_daemon,
        pool,
        tmp_workspace,
    ):
        daemon = make_daemon(
            {"compaction": "opus-route"}, {"opus-route": dict(_ROUTED)}
        )
        spy = _wire_pipeline(daemon, pool, tmp_workspace)
        session = await spy.get_or_create("user:testuser", model="sonnet-primary")
        ctx = _ctx(session, "trace-compaction")

        await daemon.pipeline._compact_session(ctx, 0.3)

        assert _billing(spy.compaction_cost) == _ROUTED_BILLING
        # ``metrics.record_api_call`` labels the call from the provider object,
        # ``MeteringDB.record`` the cost from this context: they name one model.
        assert (
            spy.compaction_provider.model,
            spy.compaction_provider.provider_name,
        ) == (spy.compaction_cost.model_name, spy.compaction_cost.provider_name)

    @pytest.mark.asyncio
    async def test_unrouted_compaction_bills_at_primary(
        self,
        make_daemon,
        pool,
        tmp_workspace,
    ):
        daemon = make_daemon({})
        spy = _wire_pipeline(daemon, pool, tmp_workspace)
        session = await spy.get_or_create("user:testuser", model="sonnet-primary")
        ctx = _ctx(session, "trace-primary")

        await daemon.pipeline._compact_session(ctx, 0.3)

        assert spy.compaction_provider is daemon.provider
        assert _billing(spy.compaction_cost) == _PRIMARY_BILLING


class TestPrimaryTurnBilling:
    """The turn's own calls are metered through ``cost_context_for`` too."""

    @pytest.mark.asyncio
    async def test_the_primary_context_is_resolved_through_cost_context_for(
        self,
        make_daemon,
        pool,
        tmp_workspace,
    ):
        """One place reads a role's rates: the primary context is no longer
        assembled from fields copied onto the turn state."""
        daemon = make_daemon({})
        spy = _wire_pipeline(daemon, pool, tmp_workspace)
        session = await spy.get_or_create("user:testuser", model="sonnet-primary")
        ctx = _ctx(session, "trace-turn")
        asked: list[tuple[str, str, str]] = []
        real = daemon.cost_context_for

        def recording(role: str, session_id: str, call_type: str) -> CostContext:
            asked.append((role, session_id, call_type))
            return real(role, session_id, call_type)

        daemon.pipeline._cost_context_for = recording

        cost = daemon.pipeline._build_cost_context(ctx)

        assert asked == [("primary", session.id, ctx.call_type)]
        assert _billing(cost) == _PRIMARY_BILLING


class TestRoutedSubAgentBilling:
    """``sessions_spawn`` runs on the subagent role's provider.

    The probe that found this read ``('local-no-tools', 'anthropic',
    [2.0, 10.0], 'USD')`` off the spawned context: the routed model's *name*
    with primary's provider label, rates and currency. The row below is the
    same four fields after they have been through ``metering.costs``.
    """

    @pytest.mark.asyncio
    async def test_routed_sub_agent_row_carries_the_routed_model(
        self,
        make_daemon,
        pool,
    ):
        import tools.agents as agents

        daemon = make_daemon({"subagent": "opus-route"}, {"opus-route": dict(_ROUTED)})
        daemon.metering_db = MeteringDB(pool)
        daemon.converter = CurrencyConverter(
            api_url="", static_rate=_FX_RATE, cache_ttl_seconds=0
        )
        agents.configure(
            config=daemon.config,
            provider=daemon.provider,  # primary — what the row used to carry
            get_provider=daemon.get_provider,  # routed — what actually answers
            tool_registry=ToolRegistry(),
            cost_context_for=daemon.cost_context_for,
        )

        result = await agents.tool_sessions_spawn(prompt="do the legwork")

        assert result == "SMOKE_TEST_OK"  # the routed provider answered
        rows = await pool.fetch(
            "SELECT model, provider, input_tokens, output_tokens, cost_eur, fx_rate, call_type "
            "FROM metering.costs",
        )
        assert len(rows) == 1
        row = rows[0]
        assert (row["model"], row["provider"], row["call_type"]) == (
            "opus-routed",
            "smoke-local",
            "subagent",
        )
        # The routed rates, converted at the routed currency's rate — primary's
        # [3.0, 15.0] EUR would have produced a larger number and no fx_rate.
        # cost_eur is NUMERIC(12, 6), so the expectation is rounded like the column.
        native = row["input_tokens"] * 5.0 / 1e6 + row["output_tokens"] * 25.0 / 1e6
        assert float(row["cost_eur"]) == round(native / _FX_RATE, 6)
        assert float(row["fx_rate"]) == _FX_RATE
