"""Tests for tool_rpc.py — capability-scoped RPC for programmatic tool calling.

Covers the capability store (mint/check/revoke, expiry) and the generated
stub-module source (presence of expected stubs, the _call helper, the nonce
path, and that the emitted source is valid Python).
"""

from tool_rpc import Capability, CapabilityStore, generate_stub_module


class TestCapabilityStore:
    def test_mint_then_check_true_for_allowed_tool(self):
        store = CapabilityStore()
        token = store.mint(
            frozenset({"read", "web_search"}),
            ttl_seconds=10,
            session_id="s",
            talker="user",
        )
        assert store.check(token, "read") is not None
        assert store.check(token, "web_search") is not None

    def test_check_false_for_tool_not_in_allow_list(self):
        store = CapabilityStore()
        token = store.mint(
            frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user"
        )
        assert store.check(token, "exec") is None

    def test_check_false_for_unknown_token(self):
        store = CapabilityStore()
        store.mint(frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user")
        assert store.check("not-a-real-token", "read") is None

    def test_check_false_once_expired(self):
        store = CapabilityStore()
        token = store.mint(
            frozenset({"read"}),
            ttl_seconds=10,
            session_id="s",
            talker="user",
            now=1000.0,
        )
        # Within the TTL window the grant is live.
        assert store.check(token, "read", now=1005.0) is not None
        # Past expiry (1000 + 10 = 1010) the grant is dead.
        assert store.check(token, "read", now=1011.0) is None

    def test_revoke_makes_check_false(self):
        store = CapabilityStore()
        token = store.mint(
            frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user"
        )
        assert store.check(token, "read") is not None
        store.revoke(token)
        assert store.check(token, "read") is None

    def test_revoke_is_idempotent(self):
        store = CapabilityStore()
        token = store.mint(
            frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user"
        )
        store.revoke(token)
        # A second revoke of the same (now absent) token must not raise.
        store.revoke(token)
        assert store.check(token, "read") is None

    def test_mint_returns_distinct_tokens(self):
        store = CapabilityStore()
        a = store.mint(
            frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user"
        )
        b = store.mint(
            frozenset({"read"}), ttl_seconds=10, session_id="s", talker="user"
        )
        assert a != b

    def test_capability_is_frozen(self):
        cap = Capability(
            allowed_tools=frozenset({"read"}),
            expires_at=1.0,
            session_id="s",
            talker="user",
        )
        # frozen=True dataclass — attribute assignment raises.
        import dataclasses

        try:
            cap.expires_at = 2.0  # type: ignore[misc]
        except dataclasses.FrozenInstanceError:
            pass
        else:  # pragma: no cover - guards the frozen contract
            raise AssertionError("Capability should be frozen")


class TestGenerateStubModule:
    _SPECS = [
        (
            "web_search",
            "Search the web.",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        (
            "read",
            "Read a file.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        ),
    ]

    def test_contains_stub_for_each_tool(self):
        src = generate_stub_module(
            self._SPECS, port=8100, nonce_path="/tmp/x.cap", timeout=120
        )
        assert "def web_search(" in src
        assert "def read(" in src

    def test_contains_call_helper(self):
        src = generate_stub_module(
            self._SPECS, port=8100, nonce_path="/tmp/x.cap", timeout=120
        )
        assert "def _call(" in src
        assert "/api/v1/tool/invoke" in src
        assert "X-Tool-Cap" in src

    def test_embeds_nonce_path(self):
        src = generate_stub_module(
            self._SPECS, port=8100, nonce_path="/tmp/run/abc.cap", timeout=120
        )
        assert "/tmp/run/abc.cap" in src

    def test_embeds_port_and_timeout(self):
        src = generate_stub_module(
            self._SPECS, port=9999, nonce_path="/tmp/x.cap", timeout=77
        )
        assert "_PORT = 9999" in src
        assert "_TIMEOUT = 77" in src

    def test_output_is_valid_python(self):
        src = generate_stub_module(
            self._SPECS, port=8100, nonce_path="/tmp/x.cap", timeout=120
        )
        # Must compile cleanly — this is what the child `import lucyd_tools` relies on.
        compile(src, "lucyd_tools.py", "exec")

    def test_handles_quotes_and_newlines_in_description(self):
        specs = [
            (
                "read",
                'A "tricky"\ndescription with quotes.',
                {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            )
        ]
        src = generate_stub_module(
            specs, port=8100, nonce_path="/tmp/x.cap", timeout=120
        )
        # repr() of the docstring keeps the source valid despite quotes/newlines.
        compile(src, "lucyd_tools.py", "exec")

    def test_empty_specs_still_valid(self):
        src = generate_stub_module([], port=8100, nonce_path="/tmp/x.cap", timeout=120)
        compile(src, "lucyd_tools.py", "exec")
        assert "def _call(" in src

    def test_non_identifier_tool_name_is_skipped(self):
        """A non-identifier name can't become a valid def — it must be omitted,
        not emitted as broken/injectable source. A valid name still appears and
        the result compiles."""
        specs = [
            ("bad name", "has a space", {"type": "object", "properties": {}}),
            (
                "read",
                "Read a file.",
                {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            ),
        ]
        src = generate_stub_module(
            specs, port=8100, nonce_path="/tmp/x.cap", timeout=120
        )
        assert "bad name" not in src
        assert "def read(" in src
        compile(src, "lucyd_tools.py", "exec")
