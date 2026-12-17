"""Sub-agent tool — sessions_spawn.

Spawns a sub-agent with scoped prompt, scoped tools, and a
provider instance for the specified model. Provider-agnostic.
"""

from __future__ import annotations

import datetime as _dt
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from . import (
    ToolSpec,
    dispatching_call,
    dispatching_session,
    dispatching_talker,
    set_interim_sink,
)

from config import USER_CLOCK_FMT
from memory import _normalize_entity
from messages import Message
from providers import CostContext
from tools.indexer import effective_include_patterns

if TYPE_CHECKING:
    from config import Config
    from providers import LLMProvider
    from session import SessionManager
    from tools import ToolRegistry

log = logging.getLogger(__name__)

# Set at daemon startup
_config: Config | None = None
_provider: LLMProvider | None = None
_get_provider: Callable[[str], LLMProvider] | None = None  # callback(role) → provider
_cost_context_for: Callable[[str, str, str], CostContext] | None = (
    None  # callback(role, session, call_type)
)
_tool_registry: ToolRegistry | None = None
# Where the spawning turn's session is found, to store the sub-agent's record in it
_session_manager: SessionManager | None = None
# Active deny set — set by config at configure() time
_subagent_deny: set[str] = set()

# Sub-agent defaults — resolved from config at configure() time
_default_max_turns: int = 50
_default_timeout: float = 600.0

# The model roles a sub-agent runs on (config.MODEL_ROLES): [models.routing]
# subagent, or subagent_deep when the call sets deep; each on the mind side
# when unset. Its provider and its rates are both resolved from it.
_SUBAGENT_ROLE = "subagent"
_DEEP_ROLE = "subagent_deep"

# What a sub-agent's answer ends with when its last call stopped at the
# model's output limit: the spawning agent must not take it for whole.
_CUT_NOTE = "[The sub-agent's answer was cut at its output limit: it is incomplete.]"

# A sub-agent bills to the session that spawned it, so its cost joins to
# sessions.sessions and lands in the per-contact split. call_type is what
# keeps delegated spend separable from the parent's own turns.
_SUBAGENT_CALL_TYPE = "subagent"


def configure(
    config: Config | None = None,
    provider: LLMProvider | None = None,
    tool_registry: ToolRegistry | None = None,
    session_manager: SessionManager | None = None,
    get_provider: Callable[[str], LLMProvider] | None = None,
    cost_context_for: Callable[[str, str, str], CostContext] | None = None,
    **_: object,
) -> None:
    global \
        _config, \
        _provider, \
        _get_provider, \
        _cost_context_for, \
        _tool_registry, \
        _subagent_deny
    global _session_manager
    global _default_max_turns, _default_timeout
    if config is not None:
        _config = config
    if provider is not None:
        _provider = provider
    if get_provider is not None:
        _get_provider = get_provider
    if cost_context_for is not None:
        _cost_context_for = cost_context_for
    if tool_registry is not None:
        _tool_registry = tool_registry
    if session_manager is not None:
        _session_manager = session_manager
    # Apply deny-list from config
    if config is not None:
        deny = config.subagent_deny
        _subagent_deny = set(deny) if deny is not None else set()
        _default_max_turns = config.subagent_max_turns
        _default_timeout = config.subagent_timeout


def _memory_conventions(config: Config) -> list[str]:
    """Memory conventions for a sub-agent preamble when memory tools are in scope.

    The entity example is the deployment's own user and agent, written the way
    ``memory_write`` stores entity names. The path example is the workspace-root
    file every deployment has, not a dated one under ``[behavior.compaction]
    diary_dir``: that directory is configured, and the indexed-patterns line
    below already names the deployment's own.
    """
    return [
        "- Entity names: lowercase with underscores (e.g., "
        f"'{_normalize_entity(config.user_name)}', '{_normalize_entity(config.agent_name)}')",
        "- memory_get paths are workspace-relative (e.g., 'MEMORY.md')",
        "- Indexed files: "
        + ", ".join(effective_include_patterns(config.indexer_include_patterns)),
    ]


def _build_subagent_preamble(
    scoped_tools: list[dict[str, Any]],
    deep: bool,
) -> str:
    """The helper's system prompt: what it is for, the user's clock, the conventions its tools need.

    A brief, not a manual: the tools reach it as their schemas, so none is
    listed here, and none it was not given is named; no turn budget is
    shown (the loop holds the limit); the task is the message it answers,
    never repeated here (Anthropic's guidance on sub-agents). A *deep* helper was handed a question to
    think through: it is asked for its whole answer and what that answer
    rests on, which the spawning agent words for the user; one doing legwork
    is asked for a concise summary.
    """
    # The user's wall clock, not the container's: a sub-agent asked about
    # "today" or "this evening" reasons about the user's day, and the container
    # runs UTC. Unconfigured (no configure() yet) there is no [user] timezone
    # to read, so it renders UTC — labelled UTC by the format's %Z, which is
    # also what the schema default for the key resolves to.
    tz = _config.user_tz if _config else _dt.timezone.utc
    now = _dt.datetime.now(tz).strftime(USER_CLOCK_FMT)
    parts = [
        "You are a sub-agent spawned to think a question through. Work it out and "
        "return your whole answer as text: what you found or decided, what your "
        "answer rests on, and what stays uncertain. The agent who asked reads only "
        "this and puts it in its own words for the user."
        if deep
        else "You are a sub-agent spawned to complete a specific task. "
        "Complete the task and return a clear, concise text summary of what you did "
        "and the result.",
        "",
        f"Current date/time: {now}",
    ]
    if not scoped_tools:
        parts.extend(["", "You have no tools: work from the task text alone."])

    tool_names = {t["name"] for t in scoped_tools}
    if (
        tool_names & {"memory_search", "memory_get", "memory_write", "memory_forget"}
        and _config
    ):
        parts.append("")
        parts.append("## Memory Conventions")
        parts.append("")
        parts.extend(_memory_conventions(_config))

    if tool_names & {"read", "write", "edit"} and _config:
        paths = getattr(_config, "filesystem_allowed_paths", [])
        if paths:
            parts.append("")
            parts.append(f"## Allowed file paths: {', '.join(paths)}")

    parts.append("")
    parts.append("Your session is ephemeral: its context is discarded after this task.")
    return "\n".join(parts)


def _refused_tool_names(tools: list[str], available: list[dict[str, Any]]) -> str:
    """The error for a ``tools`` list naming a tool a helper cannot have, else "".

    A tool name is a mechanic: one dropped without a word can leave a helper
    without ``web_search`` (when the agent names a tool it does not have, such
    as ``code_execution``), and it then spends its calls on search-engine pages
    that block it.
    """
    names = {t["name"] for t in available}
    unknown = [n for n in tools if n not in names]
    denied = [n for n in tools if n in names and n in _subagent_deny]
    if not unknown and not denied:
        return ""
    why = []
    if unknown:
        why.append(f"no tool here is called {', '.join(unknown)}")
    if denied:
        why.append(f"a helper may not have {', '.join(denied)} ([tools] subagent_deny)")
    allowed = ", ".join(sorted(names - _subagent_deny))
    return (
        f"Error: no helper started: {'; '.join(why)}. A helper can have: {allowed}. "
        "Spawn again naming only those, or leave tools out for all of them."
    )


async def tool_sessions_spawn(
    prompt: str,
    tools: list[str] | None = None,
    max_turns: int = 0,
    timeout: float = 0.0,
    deep: bool = False,
) -> str:
    """Spawn a sub-agent for delegated work.

    Args:
        prompt: Task description / instructions for the sub-agent.
        tools: Tool names to make available (default: all except denied).
        max_turns: Max agentic loop iterations (0 = use config default).
        timeout: Timeout per API call in seconds (0 = use config default).
        deep: A question to think through: the subagent_deep role, and the
            whole answer back instead of a summary.
    """
    if _config is None:
        return "Error: Agent system not initialized"

    # Resolve defaults from config
    max_turns = max_turns if max_turns > 0 else _default_max_turns
    timeout = timeout if timeout > 0 else _default_timeout

    role = _DEEP_ROLE if deep else _SUBAGENT_ROLE
    provider = _get_provider(role) if _get_provider else _provider
    if provider is None:
        return "Error: No provider configured"

    # Scope tools: what the spawning turn is offered by its talker, which the
    # helper inherits (an operator turn's helper gets no memory tool either),
    # less the deny-list.
    if _tool_registry is None:
        return "Error: Tool registry not initialized"
    caps = provider.capabilities
    available = _tool_registry.get_schemas_for_talker(dispatching_talker())
    if not caps.supports_tools:
        # As for the primary (supports_tools = false): the model gets no
        # tools, so the loop's single call is the answer.
        scoped_tools = []
    elif tools is not None:
        refused = _refused_tool_names(tools, available)
        if refused:
            return refused
        scoped_tools = [t for t in available if t["name"] in tools]
    else:
        scoped_tools = [t for t in available if t["name"] not in _subagent_deny]

    # The brief as system prompt; the task once, as the message it answers.
    system_blocks = [
        {"text": _build_subagent_preamble(scoped_tools, deep), "tier": "stable"}
    ]
    # A sub-agent's prefix is read by its own loop iterations only, seconds
    # apart — the 5m default; the conversation's 1h TTL would be pure premium.
    fmt_system = provider.format_system(system_blocks, cache_scope="loop")

    messages: list[Message] = [{"role": "user", "content": prompt}]
    # Read before the nested loop, which sets both again for its own calls.
    session_id, call_id = dispatching_session(), dispatching_call()
    outcome = "error"

    start_time = time.time()

    # Bill the model that ran the sub-agent: the daemon reads the rates off
    # the same [models.*] section _get_provider(role) settled on.
    cost_ctx = (
        _cost_context_for(role, session_id, _SUBAGENT_CALL_TYPE)
        if _cost_context_for
        else CostContext.none()
    )

    # The nested loop gets no interim sink: this call runs as its own task
    # with its own context copy, so the reset reaches every tool the
    # sub-agent calls and nothing the spawning turn holds. With no sink,
    # send_message refuses even when [tools] subagent_deny does not name it —
    # the deny list is config an operator can empty; this is what keeps a
    # sub-agent off the user's phone.
    set_interim_sink(None)

    try:
        # Late import: the agentic loop is a separate module that also
        # depends on tools (via ToolRegistry). Importing it eagerly here
        # would also make every test that patches `agentic.run_agentic_loop`
        # have to re-target the patch at `tools.agents.run_agentic_loop`.
        import agentic

        loop_cfg = agentic.LoopConfig(
            max_turns=max_turns,
            timeout=timeout,
            api_retries=_config.api_retries,
            api_retry_base_delay=_config.api_retry_base_delay,
            loop_guard_repeat_limit=_config.loop_guard_repeat_limit,
        )
        response = await agentic.run_agentic_loop(
            provider=provider,
            system=fmt_system,
            messages=messages,
            tools=scoped_tools,
            tool_executor=_tool_registry.sized_for(caps.max_context_tokens),
            config=loop_cfg,
            cost=cost_ctx,
            cache_scope="loop",
        )
        elapsed = time.time() - start_time
        result = response.text or "(no output)"
        if response.stop_reason == "max_tokens":
            result = f"{result}\n\n{_CUT_NOTE}"
        tokens = f"in:{response.usage.input_tokens} out:{response.usage.output_tokens}"
        log.info(
            "Sub-agent completed in %.1fs (%s): %s...", elapsed, tokens, result[:100]
        )
        outcome = "ok"
        return result

    except TimeoutError:
        outcome = "timeout"
        return f"Error: Sub-agent timed out after {timeout}s"
    except Exception as e:
        log.error("Sub-agent failed: %s", e, exc_info=True)
        return f"Error: Sub-agent failed: {e}"
    finally:
        # The prompt row is the spawning call's own argument; the rest is what ran.
        await _record_spawn(session_id, call_id, outcome, messages[1:])


async def _record_spawn(
    session_id: str, call_id: str, outcome: str, rows: list[Message]
) -> None:
    """Store the sub-agent's rows in the session whose turn spawned it."""
    session = (
        next((s for s in _session_manager.list_sessions() if s.id == session_id), None)
        if _session_manager is not None
        else None
    )
    if session is None:
        log.warning(
            "Sub-agent record not stored: the spawning session %s is not loaded (%d rows, call %s)",
            session_id or "(none)",
            len(rows),
            call_id or "(none)",
        )
        return
    await session.add_subagent_record(call_id, outcome, rows)


# One text whatever model the sub-agents run on: it names none, so a route
# never changes the spawning agent's cached tool schemas, and it says when to
# hand a question over for thought and that the answer is then the agent's to
# word.
_DESCRIPTION = (
    "Spawn a sub-agent for delegated work. It is ephemeral — its context is discarded "
    "after the task, so what it reads never enters yours. Delegate by what comes back, "
    "not by size: work whose inputs or outputs are tool text — web searches, reading long "
    "files, comparing options, analysis, running commands, anything that returns pages of "
    "results or code. Set deep for a question that needs careful thought before you answer "
    "it — a hard problem, a plan, a decision with many sides: the sub-agent thinks it "
    "through and hands back its whole answer, which you then say in your own words. Prose "
    "you would say or write yourself (a reply, an email, a note) is not delegation "
    "material. Without deep the sub-agent does the legwork and hands back only a clean "
    "summary. It cannot message the user, schedule jobs or write memory — do those "
    "yourself with what it returns."
)


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="sessions_spawn",
        description=_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Task description / instructions for the sub-agent",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names to make available (default: all except the sub-agent deny list)",
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout per API call in seconds (default: same as parent agent)",
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum turns for the sub-agent (0 = use default)",
                    "default": 0,
                },
                "deep": {
                    "type": "boolean",
                    "description": "true for a question to think through: the whole answer comes back (default: legwork, a summary)",
                    "default": False,
                },
            },
            "required": ["prompt"],
        },
        function=tool_sessions_spawn,
    ),
]
