"""Tests for config.py — TOML loading, validation, property access."""

import os
from pathlib import Path

import pytest

from config import (
    SUBAGENT_DENY_DEFAULT,
    Config,
    ConfigError,
    _load_dotenv,
    load_config,
)

MINIMAL_TOML = """\
[agent]
name = "TestAgent"
workspace = "/tmp/test-workspace"

[user]
name = "testuser"

[models.primary]
provider = "anthropic"
model = "claude-haiku-4-5-20251001"
"""


class TestValidConfig:
    def test_loads_primary_and_embeddings(self, minimal_toml_data):
        """Primary and embeddings model sections parse."""
        cfg = Config(minimal_toml_data)
        assert cfg.model_config("primary")["model"] == "claude-opus-4-6"
        assert "embeddings" in cfg._data.get("models", {})

    def test_model_cost_per_mtok_is_four_elements(self, minimal_toml_data):
        """cost_per_mtok must be [input, output, cache_read, cache_write]."""
        cfg = Config(minimal_toml_data)
        primary = cfg.model_config("primary")
        rates = primary["cost_per_mtok"]
        assert isinstance(rates, list)
        assert len(rates) == 4
        assert rates == [5.0, 25.0, 0.5, 6.25]

    def test_thinking_config_on_primary(self, minimal_toml_data):
        """Primary model has thinking_enabled."""
        cfg = Config(minimal_toml_data)
        primary = cfg.model_config("primary")
        assert primary["thinking_enabled"] is True


class TestMissingFields:
    def test_missing_agent_name_raises(self):
        """Missing [agent] name should raise ConfigError."""
        data = {
            "agent": {"workspace": "/tmp"},
            "user": {"name": "testuser"},
            "models": {"primary": {"provider": "anthropic", "model": "x"}},
        }
        with pytest.raises(ConfigError, match="name"):
            Config(data)

    def test_missing_primary_model_raises(self):
        """Missing [models.primary] should raise ConfigError."""
        data = {
            "agent": {"name": "Test", "workspace": "/tmp"},
            "user": {"name": "testuser"},
            "models": {},
        }
        with pytest.raises(ConfigError, match="primary"):
            Config(data)

    def test_missing_user_name_raises(self):
        """Missing [user] name should raise ConfigError."""
        data = {
            "agent": {"name": "Test", "workspace": "/tmp"},
            "models": {"primary": {"provider": "anthropic", "model": "x"}},
        }
        with pytest.raises(ConfigError, match=r"\[user\] name"):
            Config(data)

    def test_empty_user_name_raises(self):
        """Empty [user] name should raise ConfigError."""
        data = {
            "agent": {"name": "Test", "workspace": "/tmp"},
            "user": {"name": ""},
            "models": {"primary": {"provider": "anthropic", "model": "x"}},
        }
        with pytest.raises(ConfigError, match=r"\[user\] name"):
            Config(data)


class TestUserIdentity:
    def test_user_name_accessible(self, minimal_toml_data):
        """user_name property returns the configured value."""
        cfg = Config(minimal_toml_data)
        assert cfg.user_name == "testuser"

    def test_user_name_preserves_case(self):
        """user_name is returned as configured (case-sensitive)."""
        data = {
            "agent": {"name": "Test", "workspace": "/tmp"},
            "user": {"name": "Nicolas"},
            "models": {"primary": {"provider": "anthropic", "model": "x"}},
        }
        cfg = Config(data)
        assert cfg.user_name == "Nicolas"


class TestTalkerConstants:
    def test_operator_senders(self):
        """OPERATOR_SENDERS enumerates allowed operator surfaces.

        Only `agentctl` is valid: it is the single operator UI surface.
        cli + web were removed — scripts that used to send sender="cli"
        must switch to "agentctl" or use a different talker entirely.
        """
        from config import OPERATOR_SENDERS

        assert OPERATOR_SENDERS == frozenset(("agentctl",))

    def test_system_senders(self):
        """SYSTEM_SENDERS enumerates allowed system event buckets."""
        from config import SYSTEM_SENDERS

        assert SYSTEM_SENDERS == frozenset(("maintenance", "automation", "error"))

    def test_agent_senders(self):
        """AGENT_SENDERS enumerates allowed agent targets."""
        from config import AGENT_SENDERS

        assert AGENT_SENDERS == frozenset(("self", "other"))


class TestToolFiltering:
    def test_tools_enabled_list(self, minimal_toml_data):
        """Only tools in enabled list are returned."""
        cfg = Config(minimal_toml_data)
        enabled = cfg.tools_enabled
        assert "read" in enabled
        assert "write" in enabled
        # Not in our minimal list
        assert "web_search" not in enabled


class TestModelConfig:
    def test_model_config_missing_raises(self):
        cfg = Config(
            {
                "agent": {"name": "Test", "workspace": "/tmp/test"},
                "user": {"name": "testuser"},
                "models": {"primary": {"provider": "anthropic", "model": "test"}},
            }
        )
        with pytest.raises(ValueError, match="nonexistent"):
            cfg.model_config("nonexistent")


class TestCompactionMaxTokens:
    def test_default(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.compaction_max_tokens == 2048

    def test_override(self, minimal_toml_data):
        minimal_toml_data.setdefault("behavior", {}).setdefault("compaction", {})[
            "max_tokens"
        ] = 4096
        cfg = Config(minimal_toml_data)
        assert cfg.compaction_max_tokens == 4096


class TestFilesystemAllowedPaths:
    def test_reads_allowed_paths_from_config(self, minimal_toml_data):
        """allowed_paths are read from config and resolved."""
        cfg = Config(minimal_toml_data)
        paths = cfg.filesystem_allowed_paths
        assert any("/tmp" in p for p in paths)

    def test_explicit_overrides_default(self, minimal_toml_data):
        """Explicit allowed_paths replaces the default."""
        minimal_toml_data["tools"]["filesystem"] = {"allowed_paths": ["/data/"]}
        cfg = Config(minimal_toml_data)
        paths = cfg.filesystem_allowed_paths
        assert len(paths) == 1
        assert paths[0].startswith("/data")


class TestWebSearchApiKey:
    def test_web_search_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("MY_BRAVE_KEY", "sk-brave-123")
        cfg = Config(
            {
                "agent": {"name": "Test", "workspace": "/tmp/test"},
                "user": {"name": "testuser"},
                "models": {"primary": {"provider": "anthropic", "model": "test"}},
                "tools": {"web_search": {"api_key_env": "MY_BRAVE_KEY"}},
            }
        )
        assert cfg.web_search_api_key == "sk-brave-123"

    def test_web_search_api_key_missing_env(self):
        cfg = Config(
            {
                "agent": {"name": "Test", "workspace": "/tmp/test"},
                "user": {"name": "testuser"},
                "models": {"primary": {"provider": "anthropic", "model": "test"}},
                "tools": {"web_search": {"api_key_env": "NONEXISTENT_KEY"}},
            }
        )
        assert cfg.web_search_api_key == ""

    def test_web_search_api_key_empty_when_no_env_var(self, minimal_toml_data):
        """Empty api_key_env returns empty string."""
        cfg = Config(minimal_toml_data)
        assert cfg.web_search_api_key == ""


class TestUnnamedKeys:
    """A key no _SCHEMA entry names is never read — the loader walks _SCHEMA."""

    def test_a_key_the_schema_does_not_name_is_ignored(self, minimal_toml_data):
        """Deployed configs carry keys the schema does not name — `[behavior]
        debounce_ms` among them — and none may fail the load or become an attribute.
        """
        minimal_toml_data["behavior"] = {"debounce_ms": 500, "silent_tokens": ["HUSH"]}
        cfg = Config(minimal_toml_data)
        assert not hasattr(cfg, "debounce_ms")
        assert cfg.silent_tokens == ["HUSH"]

    def test_the_retired_memory_keys_are_ignored(self, minimal_toml_data):
        """A deployment still carrying `[memory] search_top_k` / `vector_search_limit`
        loads unchanged: the schema names neither, so each is inert rather than
        fatal until the operator drops the line. A `[models.routing]` key that
        names no role is refused instead (tests/test_each_process_runs_on_its_own_model.py):
        a route that routes nothing is a mechanics failure, not an inert line.
        """
        minimal_toml_data["memory"]["search_top_k"] = 10
        minimal_toml_data["memory"]["vector_search_limit"] = 10000
        cfg = Config(minimal_toml_data)
        assert not hasattr(cfg, "memory_top_k")
        assert not hasattr(cfg, "vector_search_limit")


class TestLoadConfig:
    def test_load_valid(self, tmp_path):
        toml_file = tmp_path / "test.toml"
        toml_file.write_text(MINIMAL_TOML)
        cfg = load_config(str(toml_file))
        assert cfg.agent_name == "TestAgent"

    def test_load_missing_file(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(str(tmp_path / "nonexistent.toml"))

    def test_load_with_overrides(self, tmp_path):
        toml_file = tmp_path / "test.toml"
        toml_file.write_text(MINIMAL_TOML)
        cfg = load_config(str(toml_file), overrides={"agent.name": "Override"})
        assert cfg.agent_name == "Override"


class TestRelativePathsResolveAgainstTheConfigDir:
    """A relative path in lucyd.toml names the same file whatever directory the
    daemon starts in: ``~`` is expanded, then a relative value resolves against
    the directory holding lucyd.toml. Every load here runs from another working
    directory, so a CWD-relative resolution shows as a wrong path.
    """

    @pytest.fixture
    def conf(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        conf = tmp_path.resolve() / "conf"
        conf.mkdir()
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("LUCYD_DATA_DIR", raising=False)
        return conf

    @staticmethod
    def _load(
        conf: Path, workspace: str = "/tmp/test-workspace", extra: str = ""
    ) -> Config:
        toml = conf / "lucyd.toml"
        toml.write_text(
            f'[agent]\nname = "TestAgent"\nworkspace = "{workspace}"\n\n'
            '[user]\nname = "testuser"\n\n'
            '[models.primary]\nprovider = "anthropic"\nmodel = "test"\n\n' + extra
        )
        return load_config(toml)

    def test_a_relative_workspace_resolves_against_the_config_dir(
        self, conf: Path
    ) -> None:
        cfg = self._load(conf, workspace="ws")
        assert cfg.workspace == conf / "ws"

    def test_a_relative_allowed_paths_entry_resolves_against_the_config_dir(
        self,
        conf: Path,
    ) -> None:
        cfg = self._load(
            conf, extra='[tools.filesystem]\nallowed_paths = ["shared/"]\n'
        )
        assert cfg.filesystem_allowed_paths == [str(conf / "shared")]

    def test_relative_state_dir_and_log_file_resolve_against_the_config_dir(
        self,
        conf: Path,
    ) -> None:
        cfg = self._load(
            conf, extra='[paths]\nstate_dir = "run"\nlog_file = "logs/lucyd.log"\n'
        )
        assert cfg.state_dir == conf / "run"
        assert cfg.log_file == conf / "logs" / "lucyd.log"

    def test_a_relative_data_dir_resolves_against_the_config_dir_and_so_do_its_derived_paths(
        self,
        conf: Path,
    ) -> None:
        cfg = self._load(conf, extra='[paths]\ndata_dir = "data"\n')
        assert cfg.data_dir == conf / "data"
        assert cfg.state_dir == conf / "data"
        assert cfg.log_file == conf / "data" / "logs" / "lucyd.log"
        assert cfg.http_download_dir == str(conf / "data" / "downloads")

    def test_an_empty_state_dir_log_file_or_download_dir_derives_from_data_dir(
        self,
        conf: Path,
    ) -> None:
        """An empty path value is the unset one, never the config directory."""
        cfg = self._load(
            conf,
            extra='[http]\ndownload_dir = ""\n\n'
            '[paths]\ndata_dir = "data"\nstate_dir = ""\nlog_file = ""\n',
        )
        assert cfg.state_dir == conf / "data"
        assert cfg.log_file == conf / "data" / "logs" / "lucyd.log"
        assert cfg.http_download_dir == str(conf / "data" / "downloads")

    def test_a_relative_download_dir_resolves_against_the_config_dir(
        self, conf: Path
    ) -> None:
        cfg = self._load(conf, extra='[http]\ndownload_dir = "dl"\n')
        assert cfg.http_download_dir == str(conf / "dl")

    def test_data_dir_expands_the_home_directory(
        self, conf: Path, tmp_path: Path
    ) -> None:
        """Unexpanded, ``~/lucyd`` became a directory literally named ``~``."""
        cfg = self._load(conf, extra='[paths]\ndata_dir = "~/lucyd"\n')
        assert cfg.data_dir == tmp_path.resolve() / "home" / "lucyd"

    def test_the_lucyd_data_dir_variable_expands_the_home_directory(
        self,
        conf: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("LUCYD_DATA_DIR", "~/lucyd")
        cfg = self._load(conf, extra='[paths]\ndata_dir = "data"\n')
        assert cfg.data_dir == tmp_path.resolve() / "home" / "lucyd"

    def test_a_relative_lucyd_data_dir_variable_resolves_against_the_working_directory(
        self,
        conf: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The variable is not a lucyd.toml value: the container's entrypoint creates
        the directory from it verbatim, so the daemon reads it the way that shell does."""
        monkeypatch.setenv("LUCYD_DATA_DIR", "data")
        cfg = self._load(conf)
        assert cfg.data_dir == tmp_path.resolve() / "elsewhere" / "data"

    def test_plugins_dir_and_providers_dir_expand_the_home_directory(
        self,
        conf: Path,
        tmp_path: Path,
    ) -> None:
        home = tmp_path.resolve() / "home"
        (home / "prov").mkdir(parents=True)
        (home / "prov" / "emb.toml").write_text(
            'type = "openai"\n\n[models.embeddings]\nmodel = "emb-model"\n'
            'base_url = "http://127.0.0.1:1/v1"\n'
        )
        cfg = self._load(
            conf,
            extra=(
                '[providers]\nload = ["emb"]\ndir = "~/prov"\n\n'
                '[tools]\nplugins_dir = "~/plugins"\n'
            ),
        )
        assert cfg.embedding_model == "emb-model"
        assert cfg.plugins_dir == home / "plugins"


# ─── .env parsing ────────────────────────────────────────────────

# (id, line, key, expected value — None means the key must stay unset).
# The id names the rule; the rules themselves are in
# docs/configuration.md#environment-variables.
DOTENV_CASES = [
    ("R1-line-whitespace-ignored", "  CB42=v  ", "CB42", "v"),
    ("R2-blank-line", "   ", "CB42", None),
    ("R2-comment-line", "# CB42=v", "CB42", None),
    ("R2-indented-comment-line", "   # CB42=v", "CB42", None),
    ("R3-export-prefix", "export CB42=v", "CB42", "v"),
    ("R3-export-prefix-tab", "export\tCB42=v", "CB42", "v"),
    ("R3-export-prefix-extra-space", "export   CB42=v", "CB42", "v"),
    ("R3-export-is-also-a-legal-key", "export=v", "export", "v"),
    ("R3-bare-export-is-not-an-assignment", "export CB42", "CB42", None),
    ("R4-line-without-equals", "CB42", "CB42", None),
    ("R5-key-is-trimmed", " CB42 =v", "CB42", "v"),
    ("R5-splits-on-the-first-equals", "CB42==v", "CB42", "=v"),
    ("R5-value-keeps-later-equals", "CB42=a=b", "CB42", "a=b"),
    ("R6-inline-comment", "CB42=v # note", "CB42", "v"),
    ("R6-inline-comment-after-tab", "CB42=v\t# note", "CB42", "v"),
    ("R6-comment-runs-to-end-of-line", "CB42=v # a # b", "CB42", "v"),
    ("R6-comment-only-leaves-an-empty-value", "CB42= # note", "CB42", ""),
    ("R6-comment-after-a-quoted-value", 'CB42="a b" # note', "CB42", "a b"),
    ("R7-hash-inside-a-word", "CB42=a#b", "CB42", "a#b"),
    ("R7-hash-starting-the-value", "CB42=#foo", "CB42", "#foo"),
    ("R7-hash-inside-double-quotes", 'CB42="a#b"', "CB42", "a#b"),
    ("R7-hash-inside-single-quotes", "CB42='a #b'", "CB42", "a #b"),
    ("R8-trailing-whitespace-dropped", "CB42=v   ", "CB42", "v"),
    ("R8-quotes-protect-inner-whitespace", 'CB42=" a b "', "CB42", " a b "),
    ("R9-double-quoted", 'CB42="v"', "CB42", "v"),
    ("R9-single-quoted", "CB42='v'", "CB42", "v"),
    ("R9-quote-inside-the-value-survives", 'CB42="abc\'"', "CB42", "abc'"),
    ("R9-other-quote-inside-survives", "CB42='a\"b'", "CB42", 'a"b'),
    ("R9-empty-quoted-value", 'CB42=""', "CB42", ""),
    ("R9-empty-value", "CB42=", "CB42", ""),
    ("R9-exported-empty-value", "export CB42=", "CB42", ""),
    (
        "R10-unterminated-quote-stays-literal",
        'CB42="unterminated',
        "CB42",
        '"unterminated',
    ),
    ("R10-unterminated-quote-keeps-the-hash", 'CB42="a # b', "CB42", '"a # b'),
    ("R10-quotes-inside-a-word-stay-literal", 'CB42=a"b"c', "CB42", 'a"b"c'),
    ("R10-only-one-pair-is-removed", 'CB42="""x"""', "CB42", '""x""'),
    ("R11-no-variable-expansion", "CB42=a$HOME", "CB42", "a$HOME"),
    ("R11-no-backslash-escapes", "CB42=a\\ b", "CB42", "a\\ b"),
    ("R11-no-command-substitution", "CB42=a`id`", "CB42", "a`id`"),
]


class TestDotenvParsing:
    """One `.env` line, parsed the way `sh` reads the subset a `.env` uses.

    A loader that does `.strip('"').strip("'")` strips *runs* of quotes rather
    than one wrapping pair, keeps an inline ` # comment` inside the value, and
    turns `export K=v` into a key named `export K`. Every row below
    was checked against `sh -c '. ./f.env; printf "%s" "$K"'`; the rules, and
    the places they deliberately part from the shell, are in
    docs/configuration.md#environment-variables.
    """

    @pytest.fixture
    def load_line(self, tmp_path, monkeypatch):
        """Load a one-line .env into an environment of our own and hand it back."""

        def _load(line, environ=None):
            (tmp_path / ".env").write_text(line + "\n", encoding="utf-8")
            monkeypatch.setattr(os, "environ", {} if environ is None else environ)
            _load_dotenv(tmp_path / "lucyd.toml")
            return os.environ

        return _load

    @pytest.mark.parametrize(
        "line,key,expected",
        [case[1:] for case in DOTENV_CASES],
        ids=[case[0] for case in DOTENV_CASES],
    )
    def test_line_parses_as_the_shell_reads_it(self, load_line, line, key, expected):
        assert load_line(line).get(key) == expected

    def test_an_existing_variable_wins_over_the_file(self, load_line):
        assert load_line("CB42=from-file", {"CB42": "from-env"})["CB42"] == "from-env"

    def test_a_whole_file_loads(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "# secrets\n\nexport CB42_A=alpha # the first one\nCB42_B='b#b'\nCB42_C=\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(os, "environ", {})
        _load_dotenv(tmp_path / "lucyd.toml")
        assert os.environ == {"CB42_A": "alpha", "CB42_B": "b#b", "CB42_C": ""}

    def test_a_missing_file_is_not_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(os, "environ", {})
        _load_dotenv(tmp_path / "lucyd.toml")
        assert os.environ == {}

    def test_an_unreadable_file_is_skipped_not_fatal(self, tmp_path, monkeypatch):
        """A root-owned 0600 .env is a deployment choice: the entrypoint sourced
        it before dropping privileges, so the daemon relies on the exported env.
        """
        (tmp_path / ".env").write_text("CB42=v\n", encoding="utf-8")

        def _denied(*_args, **_kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "open", _denied)
        monkeypatch.setattr(os, "environ", {})
        _load_dotenv(tmp_path / "lucyd.toml")
        assert os.environ == {}


# ─── today_start_ts ──────────────────────────────────────────────


class TestTodayStartTs:
    """QUALITY-1: Shared timestamp calculation utility."""

    def test_returns_midnight_timestamp(self):
        """today_start_ts returns a timestamp at midnight."""
        import time

        from config import today_start_ts

        ts = today_start_ts()
        # Convert back and check it's midnight
        t = time.localtime(ts)
        assert t.tm_hour == 0
        assert t.tm_min == 0
        assert t.tm_sec == 0

    def test_returns_today(self):
        """Returned timestamp is for today, not some other day."""
        import time

        from config import today_start_ts

        ts = today_start_ts()
        today = time.strftime("%Y-%m-%d")
        ts_day = time.strftime("%Y-%m-%d", time.localtime(ts))
        assert ts_day == today


# ─── Vision Config ────────────────────────────────────────────────


class TestPluginConfig:
    """Plugin system config properties."""

    def test_plugins_dir_default(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.plugins_dir == cfg.config_dir / "plugins.d"

    def test_plugins_dir_override(self, minimal_toml_data):
        minimal_toml_data["tools"]["plugins_dir"] = "my_plugins"
        cfg = Config(minimal_toml_data)
        assert cfg.plugins_dir == cfg.config_dir / "my_plugins"

    def test_subagent_deny_defaults_to_the_read_only_helper_set(
        self, minimal_toml_data
    ):
        """Key absent → helpers get no outbound, scheduling, memory-write or issue-report tool."""
        del minimal_toml_data["tools"]["subagent_deny"]
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_deny == list(SUBAGENT_DENY_DEFAULT)
        assert set(cfg.subagent_deny) == {
            "sessions_spawn",
            "send_message",
            "send_file",
            "remind_user",
            "schedule_self_task",
            "cancel_scheduled",
            "memory_write",
            "memory_forget",
            "record_episode",
            "report_issue",
        }

    def test_subagent_deny_custom(self, minimal_toml_data):
        minimal_toml_data["tools"]["subagent_deny"] = ["sessions_spawn", "tts"]
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_deny == ["sessions_spawn", "tts"]

    def test_subagent_deny_empty_list(self, minimal_toml_data):
        minimal_toml_data["tools"]["subagent_deny"] = []
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_deny == []

    def test_subagent_max_turns_default(self, minimal_toml_data):
        """0 (default) resolves to parent's max_turns_per_message."""
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_max_turns == cfg.max_turns

    def test_subagent_max_turns_override(self, minimal_toml_data):
        minimal_toml_data["tools"]["subagent_max_turns"] = 25
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_max_turns == 25

    def test_subagent_timeout_default(self, minimal_toml_data):
        """0 (default) resolves to parent's agent_timeout."""
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_timeout == cfg.agent_timeout

    def test_subagent_timeout_override(self, minimal_toml_data):
        minimal_toml_data["tools"]["subagent_timeout"] = 300.0
        cfg = Config(minimal_toml_data)
        assert cfg.subagent_timeout == 300.0

    def test_config_dir_exposed(self, minimal_toml_data):
        from pathlib import Path

        cfg = Config(minimal_toml_data, config_dir=Path("/some/dir"))
        assert cfg.config_dir == Path("/some/dir")

    def test_config_dir_defaults_to_cwd(self, minimal_toml_data):
        from pathlib import Path

        cfg = Config(minimal_toml_data)
        assert cfg.config_dir == Path.cwd()


class TestVisionConfig:
    """Vision section defaults and overrides."""

    def test_values_from_config(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.vision_max_image_bytes == 5242880
        assert cfg.vision_max_dimension == 1568

    def test_overrides(self, minimal_toml_data):
        minimal_toml_data["vision"] = {
            "max_image_bytes": 5242880,
            "max_dimension": 768,
        }
        cfg = Config(minimal_toml_data)
        assert cfg.vision_max_image_bytes == 5242880
        assert cfg.vision_max_dimension == 768

    def test_jpeg_quality_steps_default(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.vision_jpeg_quality_steps == [85, 60, 40]

    def test_jpeg_quality_steps_override(self, minimal_toml_data):
        minimal_toml_data.setdefault("vision", {})["jpeg_quality_steps"] = [90, 70]
        cfg = Config(minimal_toml_data)
        assert cfg.vision_jpeg_quality_steps == [90, 70]


class TestEmbeddingConfig:
    """Embedding config — provider-agnostic, model system as source of truth."""

    def test_embedding_model_from_model_system(self, minimal_toml_data):
        """When [models.embeddings] exists, reads model from there."""
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_model == "text-embedding-3-small"

    def test_embedding_base_url_from_model_system(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_base_url == "https://api.openai.com/v1"

    def test_embedding_provider_from_model_system(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_provider == "openai"

    def test_embedding_model_empty_when_no_models_section(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_model == ""

    def test_embedding_base_url_empty_when_no_models_section(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_base_url == ""

    def test_embedding_cost_rates_from_model_system(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_cost_rates == [0.02, 0.0, 0.0, 0.0]

    def test_embedding_cost_rates_empty_when_no_models_section(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_cost_rates == []

    def test_embedding_currency_from_model_system(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_currency == "USD"

    def test_embedding_currency_defaults_to_eur(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]["currency"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_currency == "EUR"

    def test_embedding_currency_eur_when_no_models_section(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_currency == "EUR"

    def test_embedding_api_key_from_env(self, minimal_toml_data, monkeypatch):
        minimal_toml_data["models"]["embeddings"]["api_key_env"] = "TEST_EMBED_KEY"
        monkeypatch.setenv("TEST_EMBED_KEY", "sk-test-123")
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_api_key == "sk-test-123"

    def test_embedding_api_key_empty_when_no_env(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_api_key == ""

    def test_embedding_timeout_default(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_timeout == 15

    def test_embedding_timeout_override(self, minimal_toml_data):
        minimal_toml_data.setdefault("memory", {})["embedding_timeout"] = 30
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_timeout == 30


class TestIndexerConfig:
    """Memory indexer config defaults and overrides."""

    def test_defaults(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.indexer_chunk_size == 1600
        assert cfg.indexer_chunk_overlap == 320
        assert cfg.indexer_embed_batch_limit == 100

    def test_overrides(self, minimal_toml_data):
        minimal_toml_data.setdefault("memory", {})["indexer"] = {
            "chunk_size_chars": 800,
            "chunk_overlap_chars": 200,
            "embed_batch_limit": 50,
        }
        cfg = Config(minimal_toml_data)
        assert cfg.indexer_chunk_size == 800
        assert cfg.indexer_chunk_overlap == 200
        assert cfg.indexer_embed_batch_limit == 50


class TestMaintainConfig:
    """[maintain] self-maintenance heartbeat config defaults and overrides."""

    def test_defaults(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.maintain_enabled is False
        assert cfg.maintain_idle_minutes == 30

    def test_overrides(self, minimal_toml_data):
        minimal_toml_data["maintain"] = {
            "enabled": True,
            "idle_minutes": 90,
        }
        cfg = Config(minimal_toml_data)
        assert cfg.maintain_enabled is True
        assert cfg.maintain_idle_minutes == 90


class TestHttpConfig:
    """HTTP section config — callback timeout, rate limits."""

    def test_defaults(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.http_max_attachment_bytes == 52428800
        assert cfg.http_rate_limit == 30
        assert cfg.http_rate_window == 60
        assert cfg.http_status_rate_limit == 60

    def test_overrides(self, minimal_toml_data):
        minimal_toml_data["http"].update(
            {
                "rate_limit": 100,
                "rate_window": 120,
                "status_rate_limit": 200,
            }
        )
        cfg = Config(minimal_toml_data)
        assert cfg.http_rate_limit == 100
        assert cfg.http_rate_window == 120
        assert cfg.http_status_rate_limit == 200


class TestLoggingConfig:
    """Logging section — hardcoded values, no config overrides."""

    pass


class TestResolvedIdentity:
    """resolved_agent_id falls back to agent_name."""

    def test_defaults_to_agent_name(self, minimal_toml_data: dict) -> None:  # type: ignore[type-arg]
        cfg = Config(minimal_toml_data)
        assert cfg.resolved_agent_id == cfg.agent_name

    def test_explicit_agent_id_wins(self, minimal_toml_data: dict) -> None:  # type: ignore[type-arg]
        minimal_toml_data["agent"]["id"] = "custom-agent"
        cfg = Config(minimal_toml_data)
        assert cfg.resolved_agent_id == "custom-agent"


class TestWebTimeouts:
    """Web search/fetch timeout config."""

    def test_defaults(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.web_search_timeout == 15
        assert cfg.web_fetch_timeout == 15

    def test_overrides(self, minimal_toml_data):
        minimal_toml_data.setdefault("tools", {})["web_search"] = {"timeout": 30}
        minimal_toml_data["tools"]["web_fetch"] = {"timeout": 25}
        cfg = Config(minimal_toml_data)
        assert cfg.web_search_timeout == 30
        assert cfg.web_fetch_timeout == 25


class TestFilesystemConfig:
    """Filesystem tool config."""

    def test_default(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert cfg.filesystem_default_read_limit == 2000

    def test_override(self, minimal_toml_data):
        minimal_toml_data.setdefault("tools", {})["filesystem"] = {
            "default_read_limit": 500,
        }
        cfg = Config(minimal_toml_data)
        assert cfg.filesystem_default_read_limit == 500


class TestCompactionPromptConfig:
    """Compaction prompt config properties."""

    def test_compaction_prompt_includes_agent_name_placeholder(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert "{agent_name}" in cfg.compaction_prompt

    def test_compaction_prompt_includes_max_tokens_placeholder(self, minimal_toml_data):
        cfg = Config(minimal_toml_data)
        assert "{max_tokens}" in cfg.compaction_prompt


# ─── Numeric Range Validation ────────────────────────────────────


class TestNumericRangeValidation:
    """Config rejects dangerous numeric values that could crash at runtime."""

    def test_zero_max_context_tokens_rejected(self, minimal_toml_data):
        minimal_toml_data["models"]["primary"]["max_context_tokens"] = 0
        with pytest.raises(ConfigError, match="max_context_tokens must be > 0"):
            Config(minimal_toml_data)

    def test_negative_max_context_tokens_rejected(self, minimal_toml_data):
        minimal_toml_data["models"]["primary"]["max_context_tokens"] = -1000
        with pytest.raises(ConfigError, match="max_context_tokens must be > 0"):
            Config(minimal_toml_data)

    def test_positive_max_context_tokens_accepted(self, minimal_toml_data):
        minimal_toml_data["models"]["primary"]["max_context_tokens"] = 200000
        cfg = Config(minimal_toml_data)
        assert cfg.model_config("primary")["max_context_tokens"] == 200000

    def test_absent_max_context_tokens_accepted(self, minimal_toml_data):
        """Not all configs set max_context_tokens — absence must not error."""
        minimal_toml_data["models"]["primary"].pop("max_context_tokens", None)
        Config(minimal_toml_data)  # should not raise

    def test_negative_timeout_rejected(self, minimal_toml_data):
        minimal_toml_data.setdefault("behavior", {})["agent_timeout_seconds"] = -5
        with pytest.raises(ConfigError, match="agent_timeout_seconds must be >= 0"):
            Config(minimal_toml_data)

    def test_negative_retry_delay_rejected(self, minimal_toml_data):
        minimal_toml_data.setdefault("behavior", {})["api_retry_base_delay"] = -1.0
        with pytest.raises(ConfigError, match="api_retry_base_delay must be >= 0"):
            Config(minimal_toml_data)

    def test_negative_compaction_threshold_rejected(self, minimal_toml_data):
        minimal_toml_data.setdefault("behavior", {}).setdefault("compaction", {})[
            "threshold_tokens"
        ] = -100
        with pytest.raises(ConfigError, match="threshold_tokens must be >= 1"):
            Config(minimal_toml_data)


class TestBridgesConfig:
    """[bridges] section exposes the active outbound primary."""

    def test_bridges_primary_default_empty(self, minimal_toml_data):
        """If [bridges] is absent, bridges_primary defaults to ''."""
        minimal_toml_data.pop("bridges", None)
        cfg = Config(minimal_toml_data)
        assert cfg.bridges_primary == ""

    def test_bridges_primary_explicit(self, minimal_toml_data):
        minimal_toml_data["bridges"] = {"primary": "telegram"}
        cfg = Config(minimal_toml_data)
        assert cfg.bridges_primary == "telegram"


class TestDeploymentLayoutKeys:
    """[user] sleep_window, [behavior.compaction] diary_dir, [maintain]
    derived_paths, [agent.context] watched_paths and [tools.ocr] lang: parsed
    and checked at load, so a malformed value fails startup instead of a gate
    at 3am."""

    def test_sleep_window_parses_to_local_start_and_end(self, minimal_toml_data):
        import datetime as dt

        minimal_toml_data["user"]["sleep_window"] = "23:30-06:15"
        assert Config(minimal_toml_data).user_sleep_window == (
            dt.time(23, 30),
            dt.time(6, 15),
        )

    def test_sleep_window_unset_is_the_night(self, minimal_toml_data):
        import datetime as dt

        assert Config(minimal_toml_data).user_sleep_window == (
            dt.time(22, 0),
            dt.time(8, 0),
        )

    def test_empty_sleep_window_means_no_window(self, minimal_toml_data):
        minimal_toml_data["user"]["sleep_window"] = ""
        assert Config(minimal_toml_data).user_sleep_window is None

    @pytest.mark.parametrize(
        "bad",
        [
            "22-08",
            "22:00",
            "22:00-08:00-09:00",
            "25:00-08:00",
            "22:00-8:60",
            "22:00-22:00",
            "22:00 to 08:00",
            2200,
            ["22:00", "08:00"],
        ],
    )
    def test_malformed_sleep_window_fails_the_load(self, minimal_toml_data, bad):
        minimal_toml_data["user"]["sleep_window"] = bad
        with pytest.raises(ConfigError, match=r"\[user\] sleep_window"):
            Config(minimal_toml_data)

    def test_diary_dir_is_normalized_to_a_workspace_relative_dir(
        self, minimal_toml_data
    ):
        minimal_toml_data.setdefault("behavior", {}).setdefault("compaction", {})[
            "diary_dir"
        ] = "./notes/diaries/"
        assert Config(minimal_toml_data).diary_dir == "notes/diaries"

    @pytest.mark.parametrize(
        "bad", ["", ".", "/data/workspace/memory", "../memory", "notes/../..", 7]
    )
    def test_diary_dir_outside_the_workspace_fails_the_load(
        self, minimal_toml_data, bad
    ):
        minimal_toml_data.setdefault("behavior", {}).setdefault("compaction", {})[
            "diary_dir"
        ] = bad
        with pytest.raises(ConfigError, match=r"\[behavior.compaction\] diary_dir"):
            Config(minimal_toml_data)

    def test_derived_paths_default_to_none(self, minimal_toml_data):
        assert Config(minimal_toml_data).maintain_derived_paths == []

    @pytest.mark.parametrize(
        "bad", ["notes/artifacts/", ["notes/a.md", ""], ["notes/a.md", 3]]
    )
    def test_derived_paths_must_be_a_list_of_paths(self, minimal_toml_data, bad):
        minimal_toml_data["maintain"] = {"derived_paths": bad}
        with pytest.raises(ConfigError, match=r"\[maintain\] derived_paths"):
            Config(minimal_toml_data)

    def test_watched_paths_default_to_none(self, minimal_toml_data):
        assert Config(minimal_toml_data).context_watched_paths == []

    @pytest.mark.parametrize(
        "bad", ["notes/artifacts/", ["notes/a.md", ""], ["notes/a.md", 3]]
    )
    def test_watched_paths_must_be_a_list_of_paths(self, minimal_toml_data, bad):
        minimal_toml_data["agent"].setdefault("context", {})["watched_paths"] = bad
        with pytest.raises(ConfigError, match=r"\[agent.context\] watched_paths"):
            Config(minimal_toml_data)

    def test_ocr_lang_defaults_to_english(self, minimal_toml_data):
        assert Config(minimal_toml_data).ocr_lang == "eng"


class TestUserAddressingKeys:
    """[user] display_name, organization and pronouns: how the framework's own text names the
    user. Unset, it assumes nothing it was not told; malformed, it fails the load
    instead of rendering a broken sentence into every turn."""

    def test_display_name_defaults_to_the_user_name(self, minimal_toml_data):
        assert Config(minimal_toml_data).user_display_name == "testuser"

    def test_display_name_set(self, minimal_toml_data):
        minimal_toml_data["user"]["display_name"] = "Test User"
        assert Config(minimal_toml_data).user_display_name == "Test User"

    @pytest.mark.parametrize("bad", ["", "   ", 7, ["Test"]])
    def test_blank_or_non_string_display_name_fails_the_load(
        self, minimal_toml_data, bad
    ):
        minimal_toml_data["user"]["display_name"] = bad
        with pytest.raises(ConfigError, match=r"\[user\] display_name"):
            Config(minimal_toml_data)

    def test_organization_is_unset_by_default(self, minimal_toml_data):
        assert Config(minimal_toml_data).user_organization == ""

    def test_organization_set(self, minimal_toml_data):
        minimal_toml_data["user"]["organization"] = "Acme"
        assert Config(minimal_toml_data).user_organization == "Acme"

    @pytest.mark.parametrize("bad", ["", "   ", 7, ["Acme"]])
    def test_blank_or_non_string_organization_fails_the_load(
        self, minimal_toml_data, bad
    ):
        minimal_toml_data["user"]["organization"] = bad
        with pytest.raises(ConfigError, match=r"\[user\] organization"):
            Config(minimal_toml_data)

    def test_pronouns_default_to_they(self, minimal_toml_data):
        pronouns = Config(minimal_toml_data).user_pronouns
        assert (pronouns.subject, pronouns.object, pronouns.possessive) == (
            "they",
            "them",
            "their",
        )

    def test_pronouns_parse_subject_object_possessive(self, minimal_toml_data):
        minimal_toml_data["user"]["pronouns"] = " he / him / his "
        pronouns = Config(minimal_toml_data).user_pronouns
        assert (pronouns.subject, pronouns.object, pronouns.possessive) == (
            "he",
            "him",
            "his",
        )

    @pytest.mark.parametrize(
        "bad",
        [
            "he/him",
            "he/him/his/himself",
            "he//his",
            "/him/his",
            "he",
            "",
            3,
            ["he", "him", "his"],
        ],
    )
    def test_pronouns_need_exactly_three_parts(self, minimal_toml_data, bad):
        minimal_toml_data["user"]["pronouns"] = bad
        with pytest.raises(ConfigError, match=r"\[user\] pronouns"):
            Config(minimal_toml_data)

    def test_silent_token_is_the_first_configured(self, minimal_toml_data):
        minimal_toml_data["behavior"] = {"silent_tokens": ["HUSH", "QUIET"]}
        assert Config(minimal_toml_data).silent_token == "HUSH"

    def test_no_silent_tokens_means_no_silent_token(self, minimal_toml_data):
        minimal_toml_data["behavior"] = {"silent_tokens": []}
        assert Config(minimal_toml_data).silent_token == ""


class TestEveryModelSectionIsChecked:
    """The structural checks cover every [models.*] section, not just primary.

    A routed section with a missing key used to reach provider creation hours
    after startup and surface as a logged fallback to primary — the deployment
    ran on the wrong model, billed at the wrong rates, with one WARNING line.
    """

    def _routed(self, minimal_toml_data, section):
        minimal_toml_data["models"]["opus"] = section
        minimal_toml_data["models"]["routing"] = {"subagent": "opus"}
        return minimal_toml_data

    def test_routed_section_without_model_is_named(self, minimal_toml_data):
        data = self._routed(minimal_toml_data, {"provider": "anthropic"})
        with pytest.raises(ConfigError, match=r"\[models\.opus\] model is required"):
            Config(data)

    def test_routed_section_without_provider_is_named(self, minimal_toml_data):
        data = self._routed(minimal_toml_data, {"model": "claude-opus-5"})
        with pytest.raises(ConfigError, match=r"\[models\.opus\] provider is required"):
            Config(data)

    def test_routed_section_max_context_tokens_must_be_positive(
        self, minimal_toml_data
    ):
        data = self._routed(
            minimal_toml_data,
            {
                "provider": "anthropic",
                "model": "claude-opus-5",
                "max_context_tokens": 0,
            },
        )
        with pytest.raises(
            ConfigError, match=r"\[models\.opus\] max_context_tokens must be > 0"
        ):
            Config(data)

    def test_every_error_in_every_section_is_reported_at_once(self, minimal_toml_data):
        """Both sections, both keys — one ConfigError naming all four."""
        minimal_toml_data["models"]["primary"] = {"max_context_tokens": -1}
        minimal_toml_data["models"]["opus"] = {}
        minimal_toml_data["models"]["routing"] = {"subagent": "opus"}
        with pytest.raises(ConfigError) as exc:
            Config(minimal_toml_data)
        message = str(exc.value)
        for expected in (
            "[models.primary] provider is required",
            "[models.primary] model is required",
            "[models.primary] max_context_tokens must be > 0",
            "[models.opus] provider is required",
            "[models.opus] model is required",
        ):
            assert expected in message

    def test_routing_is_not_a_model_section(self, minimal_toml_data):
        """[models.routing] is a table of role -> section name, not a model."""
        minimal_toml_data["models"]["routing"] = {"subagent": "primary"}
        cfg = Config(minimal_toml_data)
        assert cfg.model_section("subagent") == "primary"

    def test_a_complete_routed_section_loads(self, minimal_toml_data):
        data = self._routed(
            minimal_toml_data,
            {
                "provider": "anthropic",
                "model": "claude-opus-5",
                "max_context_tokens": 200000,
            },
        )
        cfg = Config(data)
        assert cfg.model_config("opus")["model"] == "claude-opus-5"


class TestEmbeddingsSectionNeedsAnEndpoint:
    """[models.embeddings] without a base_url can only degrade, so it fails here.

    The embeddings endpoint has no SDK default — a chat section's empty
    base_url means "use the SDK's", an embeddings section's means "there is
    nowhere to POST". Leaving the section out entirely is the deliberate
    FTS-only deployment and stays legal; writing half of it is a mistake the
    daemon cannot repair, and unchecked it surfaces only as memory search
    quietly returning fewer hits.
    """

    def test_embeddings_without_base_url_fails_startup(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]["base_url"]
        with pytest.raises(
            ConfigError, match=r"\[models\.embeddings\] base_url is required"
        ):
            Config(minimal_toml_data)

    def test_no_embeddings_section_is_legal(self, minimal_toml_data):
        del minimal_toml_data["models"]["embeddings"]
        cfg = Config(minimal_toml_data)
        assert cfg.embedding_base_url == ""
        assert cfg.embedding_model == ""

    def test_a_chat_section_still_needs_no_base_url(self, minimal_toml_data):
        """Only the embeddings role is affected — chat providers have defaults."""
        minimal_toml_data["models"]["primary"].pop("base_url", None)
        assert Config(minimal_toml_data).model_config("primary")["model"]


class TestDatabaseRequired:
    """A database URL is required, and the two ways it can be missing differ.

    ``[database] url_env`` unset and ``url_env`` naming a variable that never
    reached the process are different mistakes in different files, so they must
    not produce the same sentence.
    """

    def test_missing_url_env_names_the_config_key(self, minimal_toml_data):
        minimal_toml_data.pop("database", None)
        cfg = Config(minimal_toml_data)
        with pytest.raises(ConfigError, match=r"\[database\] url_env") as exc:
            cfg.require_database_url()
        assert "lucyd.toml" in str(exc.value)

    def test_unset_env_var_is_named_in_the_error(self, minimal_toml_data, monkeypatch):
        monkeypatch.delenv("SOME_VAR", raising=False)
        minimal_toml_data["database"] = {"url_env": "SOME_VAR"}
        cfg = Config(minimal_toml_data)
        with pytest.raises(ConfigError, match="SOME_VAR") as exc:
            cfg.require_database_url()
        assert ".env" in str(exc.value)

    def test_empty_env_var_is_named_in_the_error(self, minimal_toml_data, monkeypatch):
        monkeypatch.setenv("SOME_VAR", "")
        minimal_toml_data["database"] = {"url_env": "SOME_VAR"}
        cfg = Config(minimal_toml_data)
        with pytest.raises(ConfigError, match="SOME_VAR") as exc:
            cfg.require_database_url()
        assert ".env" in str(exc.value)

    def test_the_two_failures_do_not_share_a_message(
        self, minimal_toml_data, monkeypatch
    ):
        """The unset-variable case must not claim nothing was configured."""
        monkeypatch.delenv("SOME_VAR", raising=False)
        no_key = dict(minimal_toml_data)
        no_key.pop("database", None)
        with pytest.raises(ConfigError) as unset_key:
            Config(no_key).require_database_url()

        named = dict(minimal_toml_data)
        named["database"] = {"url_env": "SOME_VAR"}
        with pytest.raises(ConfigError) as empty_var:
            Config(named).require_database_url()

        assert str(unset_key.value) != str(empty_var.value)
        assert "SOME_VAR" not in str(unset_key.value)

    def test_a_configured_url_is_returned(self, minimal_toml_data, monkeypatch):
        monkeypatch.setenv("SOME_VAR", "postgres://u:p@h:5432/d")
        minimal_toml_data["database"] = {"url_env": "SOME_VAR"}
        assert (
            Config(minimal_toml_data).require_database_url()
            == "postgres://u:p@h:5432/d"
        )

    def test_building_a_config_without_a_database_is_still_legal(
        self, minimal_toml_data
    ):
        """The requirement belongs to running a daemon, not to holding a Config."""
        minimal_toml_data.pop("database", None)
        assert Config(minimal_toml_data).agent_name == "TestAgent"
