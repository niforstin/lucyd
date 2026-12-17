"""A token limit the framework estimates names its unit wherever it is logged.

``context._estimate_tokens`` counts with tiktoken's ``cl100k_base``, OpenAI's
tokenizer, which is only an approximation for Anthropic; Anthropic's own count of the same text runs up to
1.35 times higher. The system prompt cap, the recall budget, a tool result's
cap and the persona check are set and logged in these estimates; compaction
decides on the provider's measured usage. A line that says only "tokens" reads
as the model's tokens.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from context import ContextBuilder
from lucyd import LucydDaemon
from memory import RecallBlock, inject_recall
from providers import ModelCapabilities


def _builder(workspace: Path, max_system_tokens: int = 0) -> ContextBuilder:
    (workspace / "SOUL.md").write_text("I am the agent. " * 40)
    (workspace / "MEMORY.md").write_text("- a remembered line\n" * 200)
    return ContextBuilder(
        workspace=workspace,
        stable_files=["SOUL.md"],
        semi_stable_files=["MEMORY.md"],
        self_writes=workspace / "self-writes.json",
        max_system_tokens=max_system_tokens,
    )


def _messages(caplog, logger: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == logger]


def test_the_system_prompt_cap_names_its_unit(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG, logger="context"):
        _builder(tmp_path, max_system_tokens=50).build(talker="user")

    lines = _messages(caplog, "context")
    capped = [m for m in lines if "trimming" in m or "max_system_tokens" in m]
    assert capped, lines
    assert [m for m in capped if "cl100k" not in m] == []
    budget = [m for m in lines if m.startswith("Context budget")]
    assert budget and "cl100k" in budget[0]


def test_the_recall_budget_names_its_unit(caplog):
    blocks = [RecallBlock(priority=10, section="[Known facts]", entries=["x " * 50])]
    with caplog.at_level(logging.DEBUG, logger="memory"):
        inject_recall(blocks, max_tokens=500)
        inject_recall(blocks, max_tokens=0)

    lines = [m for m in _messages(caplog, "memory") if m.startswith("Recall budget")]
    assert len(lines) == 2
    assert [m for m in lines if "cl100k" not in m] == []


def test_the_persona_check_names_its_unit(tmp_path, caplog):
    for window in (100, 300, 1_000_000):
        daemon = SimpleNamespace(
            provider=SimpleNamespace(
                capabilities=ModelCapabilities(max_context_tokens=window)
            ),
            context_builder=_builder(tmp_path),
        )
        with caplog.at_level(logging.INFO, logger="lucyd"):
            LucydDaemon._validate_persona_budget(daemon)  # type: ignore[arg-type]

    lines = [m for m in _messages(caplog, "lucyd") if "Persona" in m]
    assert len(lines) == 3
    assert [m for m in lines if "cl100k" not in m] == []
