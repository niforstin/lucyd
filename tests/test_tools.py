"""Tests for tools/__init__.py — ToolRegistry error handling and tool contracts."""

import json
import logging
import sys

import pytest

import tools
from tools import ToolRegistry, ToolSpec, _coerce_arguments, send_message


class TestToolErrorHandling:
    """SEC-7: Generic tool error messages — no detail leakage."""

    @pytest.mark.asyncio
    async def test_tool_error_does_not_leak_details(self):
        """Tool error response includes exception type but not message content (paths, secrets)."""
        reg = ToolRegistry()

        def bad_tool():
            raise FileNotFoundError("/secret/path/to/file.db")

        reg.register(
            ToolSpec(
                name="bad",
                description="A bad tool",
                input_schema={"type": "object", "properties": {}},
                function=bad_tool,
            ),
            source="test",
        )
        result = await reg.execute("bad", {})
        assert "Error:" in result["text"]
        assert "Tool 'bad' failed (FileNotFoundError)" in result["text"]
        # Exception message must NOT leak — could contain paths, credentials
        assert "/secret/path" not in result["text"]

    @pytest.mark.asyncio
    async def test_tool_error_is_logged(self, caplog):
        """Detailed error should be logged for debugging."""
        reg = ToolRegistry()

        def exploding_tool():
            raise ValueError("detailed internal error info")

        reg.register(
            ToolSpec(
                name="explode",
                description="Exploding tool",
                input_schema={"type": "object", "properties": {}},
                function=exploding_tool,
            ),
            source="test",
        )
        with caplog.at_level(logging.ERROR, logger="tools"):
            await reg.execute("explode", {})
        assert "detailed internal error info" in caplog.text


# ─── ToolSpec talkers + ToolRegistry filter ─────────────────────


class TestToolSpecTalkers:
    """ToolSpec.talkers gates a tool to specific talker contexts."""

    def test_talkers_default_is_none(self):
        """A tool with no talkers field is available everywhere (None)."""
        spec = ToolSpec(
            name="any",
            description="test",
            input_schema={"type": "object", "properties": {}},
            function=lambda: "ok",
        )
        assert spec.talkers is None

    def test_talkers_explicit_frozenset(self):
        """A tool can declare talkers as a frozenset of Talker literals."""
        spec = ToolSpec(
            name="agent_only",
            description="test",
            input_schema={"type": "object", "properties": {}},
            function=lambda: "ok",
            talkers=frozenset({"agent"}),
        )
        assert spec.talkers == frozenset({"agent"})

    def test_get_schemas_for_talker_includes_unscoped_tools(self):
        """A tool with talkers=None registers and appears in every talker's schema list."""
        reg = ToolRegistry()
        assert (
            reg.register(
                ToolSpec(
                    name="any",
                    description="test",
                    input_schema={"type": "object", "properties": {}},
                    function=lambda: "ok",
                    talkers=None,
                ),
                source="test",
            )
            is True
        )
        for talker in ("user", "operator", "system", "agent"):
            assert any(s["name"] == "any" for s in reg.get_schemas_for_talker(talker))

    def test_get_schemas_for_talker_filters_scoped_tools(self):
        """A tool with talkers={agent} only appears for talker='agent'."""
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="agent_only",
                description="test",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "ok",
                talkers=frozenset({"agent"}),
            ),
            source="test",
        )
        assert any(
            s["name"] == "agent_only" for s in reg.get_schemas_for_talker("agent")
        )
        for other in ("user", "operator", "system"):
            assert not any(
                s["name"] == "agent_only" for s in reg.get_schemas_for_talker(other)
            )

    def test_empty_talkers_gate_is_refused_like_a_misspelled_one(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An empty gate matches no turn — the same silent removal as a typo.

        frozenset() is a valid frozenset[Talker], so the type checker cannot
        catch it either. It reaches the same end as talkers={"agents"}: the
        tool is registered and offered to nobody, with nothing said.
        """
        registry = ToolRegistry()
        spec = ToolSpec(
            name="empty_gated",
            description="test",
            input_schema={"type": "object", "properties": {}},
            function=lambda: "ok",
            talkers=frozenset(),
        )

        with caplog.at_level(logging.ERROR):
            registered = registry.register(spec, source="probe_plugin.py")

        assert registered is False
        assert "empty_gated" not in registry
        for talker in ("user", "operator", "system", "agent"):
            assert not any(
                s["name"] == "empty_gated"
                for s in registry.get_schemas_for_talker(talker)
            )
        message = caplog.records[-1].getMessage()
        assert "empty" in message
        assert "empty_gated" in message and "probe_plugin.py" in message

    def test_shipped_send_message_gate_registers_for_agent_and_user_turns(self):
        """send_message is the one shipped user of the field: it must pass validation."""
        spec = next(t for t in send_message.TOOLS if t.name == "send_message")
        reg = ToolRegistry()
        assert reg.register(spec, source="built-in tools.send_message") is True
        for offered in ("agent", "user"):
            assert [s["name"] for s in reg.get_schemas_for_talker(offered)] == [
                "send_message"
            ]
        for other in ("operator", "system"):
            assert reg.get_schemas_for_talker(other) == []

    def test_unknown_talker_is_refused_with_an_error_naming_it(self, caplog):
        """A misspelled talker is named in an ERROR, not silently gated to nobody."""
        reg = ToolRegistry()
        with caplog.at_level(logging.ERROR, logger="tools"):
            registered = reg.register(
                ToolSpec(
                    name="typo_gated",
                    description="test",
                    input_schema={"type": "object", "properties": {}},
                    function=lambda: "ok",
                    talkers=frozenset({"agents"}),
                ),
                source="typo_plugin.py",
            )
        assert registered is False
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1
        assert "'agents'" in errors[0]
        assert "typo_gated" in errors[0]
        assert "typo_plugin.py" in errors[0]
        for valid in ("user", "operator", "system", "agent"):
            assert valid in errors[0]

    def test_tool_refused_for_an_unknown_talker_is_offered_to_no_talker(self):
        """The refusal is total: the name is unregistered and in no schema list."""
        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="typo_gated",
                description="test",
                input_schema={"type": "object", "properties": {}},
                function=lambda: "ok",
                talkers=frozenset({"agent", "agents"}),
            ),
            source="typo_plugin.py",
        )
        assert "typo_gated" not in reg
        for talker in ("user", "operator", "system", "agent"):
            assert reg.get_schemas_for_talker(talker) == []


class TestArgumentCoercion:
    """execute() parses or refuses each argument against its declared schema type.

    Weaker models emit integer/number/boolean params as JSON strings; the
    framework coerces at the boundary so handlers trusting their type
    annotations don't crash downstream (e.g. an asyncpg int4 DataError when a
    string reaches an integer-typed query parameter). A value that is neither
    the declared type nor a parseable string of it is refused, so no handler
    needs its own defensive type check.
    """

    @staticmethod
    def _int_param_tool(received: dict[str, object]):
        """A tool whose schema declares an integer param; records what it got."""

        def fn(item_id, status):
            received["item_id"] = item_id
            received["status"] = status
            return "ok"

        return ToolSpec(
            name="commit",
            description="x",
            input_schema={
                "type": "object",
                "properties": {
                    "item_id": {"type": "integer"},
                    "status": {"type": "string"},
                },
                "required": ["item_id", "status"],
            },
            function=fn,
        )

    @pytest.mark.asyncio
    async def test_stringified_int_is_coerced_before_dispatch(self):
        """A JSON-string integer ('92') reaches the handler as int 92, not str."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._int_param_tool(received), source="test")
        result = await reg.execute("commit", {"item_id": "92", "status": "done"})
        assert "Error:" not in result["text"]
        assert received["item_id"] == 92
        assert isinstance(received["item_id"], int)
        assert received["status"] == "done"

    @pytest.mark.asyncio
    async def test_already_int_passes_through_untouched(self):
        """An int that is already an int is left alone."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._int_param_tool(received), source="test")
        await reg.execute("commit", {"item_id": 7, "status": "done"})
        assert received["item_id"] == 7
        assert isinstance(received["item_id"], int)

    @pytest.mark.asyncio
    async def test_uncoercible_int_returns_clean_error_not_crash(self):
        """A non-numeric string for an integer param fails closed with a clear message."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._int_param_tool(received), source="test")
        result = await reg.execute("commit", {"item_id": "abc", "status": "done"})
        assert "Error: Invalid arguments for 'commit'" in result["text"]
        assert "item_id must be an integer" in result["text"]
        # handler must NOT have been called with the bad value
        assert "item_id" not in received

    @pytest.mark.asyncio
    async def test_stringified_number_is_coerced(self):
        """A JSON-string number ('1.5') reaches the handler as float."""
        reg = ToolRegistry()
        received: dict[str, object] = {}

        def fn(amount):
            received["amount"] = amount
            return "ok"

        reg.register(
            ToolSpec(
                name="num",
                description="x",
                input_schema={
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                },
                function=fn,
            ),
            source="test",
        )
        await reg.execute("num", {"amount": "1.5"})
        assert received["amount"] == 1.5
        assert isinstance(received["amount"], float)

    @pytest.mark.asyncio
    async def test_stringified_bool_is_coerced(self):
        """A JSON-string boolean ('true'/'false') reaches the handler as bool."""
        reg = ToolRegistry()
        received: dict[str, object] = {}

        def fn(flag):
            received["flag"] = flag
            return "ok"

        reg.register(
            ToolSpec(
                name="flag",
                description="x",
                input_schema={
                    "type": "object",
                    "properties": {"flag": {"type": "boolean"}},
                },
                function=fn,
            ),
            source="test",
        )
        await reg.execute("flag", {"flag": "false"})
        assert received["flag"] is False

    @pytest.mark.asyncio
    async def test_string_param_is_not_coerced(self):
        """A string-typed param keeps its string value even when numeric-looking."""
        reg = ToolRegistry()
        received: dict[str, object] = {}

        def fn(code):
            received["code"] = code
            return "ok"

        reg.register(
            ToolSpec(
                name="str_tool",
                description="x",
                input_schema={
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                },
                function=fn,
            ),
            source="test",
        )
        await reg.execute("str_tool", {"code": "007"})
        assert received["code"] == "007"
        assert isinstance(received["code"], str)

    @staticmethod
    def _array_param_tool(received: dict[str, object]) -> ToolSpec:
        """A tool whose schema declares an array param; records what it got."""

        def fn(topics):
            received["topics"] = topics
            return "ok"

        return ToolSpec(
            name="tag_tool",
            description="x",
            input_schema={
                "type": "object",
                "properties": {
                    "topics": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topics"],
            },
            function=fn,
        )

    @pytest.mark.asyncio
    async def test_json_string_array_is_coerced(self):
        """A JSON-encoded array string reaches the handler as a list."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        result = await reg.execute("tag_tool", {"topics": '["a", "b"]'})
        assert "Error:" not in result["text"]
        assert received["topics"] == ["a", "b"]

    @pytest.mark.asyncio
    async def test_python_repr_array_is_refused(self):
        """A Python list repr is no JSON array: refused, as any other dialect."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        result = await reg.execute(
            "tag_tool", {"topics": "['drone alpinist', 'fpv drone']"}
        )
        assert result["text"].startswith("Error: Invalid arguments")
        assert "topics" not in received

    @pytest.mark.asyncio
    async def test_comma_joined_array_string_fails_closed(self):
        """A comma-joined word list is ambiguous — rejected, not guessed at (episode 103 shape)."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        result = await reg.execute(
            "tag_tool", {"topics": "linkedin, analytics, personal-brand"}
        )
        assert "Error: Invalid arguments for 'tag_tool'" in result["text"]
        assert "topics must be a JSON array" in result["text"]
        assert "topics" not in received

    @pytest.mark.asyncio
    async def test_json_non_list_string_for_array_fails_closed(self):
        """A parseable string that isn't a list is still rejected."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        result = await reg.execute("tag_tool", {"topics": '"analytics"'})
        assert "Error: Invalid arguments for 'tag_tool'" in result["text"]
        assert "topics" not in received

    @pytest.mark.asyncio
    async def test_actual_array_passes_through_untouched(self):
        """A real list is left alone."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        await reg.execute("tag_tool", {"topics": ["a"]})
        assert received["topics"] == ["a"]

    # Strings json.loads cannot read, among them the ones that fail with
    # something other than json.JSONDecodeError: a plain ValueError past the
    # int-to-str digit limit and RecursionError past its nesting depth.
    _UNPARSEABLE_ARRAY_STRINGS = [
        pytest.param("{[]: 1}", id="unhashable-dict-key-TypeError"),
        pytest.param("{1, []}", id="unhashable-set-member-TypeError"),
        pytest.param("[" * 100_000 + "]" * 100_000, id="json-nesting-RecursionError"),
        pytest.param("-" * 7_000 + "1", id="parser-stack-overflow-MemoryError"),
        pytest.param("[" + "1" * 5_000 + "]", id="integer-past-digit-limit-ValueError"),
    ]

    @pytest.mark.parametrize("value", _UNPARSEABLE_ARRAY_STRINGS)
    def test_unparseable_array_string_raises_the_array_value_error(self, value: str):
        """Every way the two parsers fail becomes the one ValueError execute() turns into a tool error."""
        schema = {"type": "object", "properties": {"topics": {"type": "array"}}}
        with pytest.raises(
            ValueError, match=r'^topics must be a JSON array like \["a", "b"\], got '
        ):
            _coerce_arguments({"topics": value}, schema)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", _UNPARSEABLE_ARRAY_STRINGS)
    async def test_unparseable_array_string_is_refused_with_the_array_message(
        self, value: str
    ):
        """The model gets the registry's array refusal, not an exception from inside a parser."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._array_param_tool(received), source="test")
        result = await reg.execute("tag_tool", {"topics": value})
        assert result["text"].startswith(
            'Error: Invalid arguments for \'tag_tool\': topics must be a JSON array like ["a", "b"], got '
        )
        assert "topics" not in received

    def test_long_json_array_string_still_parses(self):
        """A JSON array string of any length is read by json.loads."""
        schema = {"type": "object", "properties": {"topics": {"type": "array"}}}
        topics = ["word"] * 25_000
        value = json.dumps(topics)
        assert len(value) > 150_000
        assert _coerce_arguments({"topics": value}, schema) == {"topics": topics}

    # One refused value per checked type, each far past the echo cut: a
    # 200k-char unparseable string for the four types a string is parsed as,
    # and a list holding one for ``string``.
    _LONG_REFUSED_VALUES = [
        pytest.param(
            "array", 'a JSON array like ["a", "b"]', "x" * 200_000, id="array"
        ),
        pytest.param("string", "a string", ["x" * 200_000], id="string"),
        pytest.param("integer", "an integer", "x" * 200_000, id="integer"),
        pytest.param("number", "a number", "x" * 200_000, id="number"),
        pytest.param("boolean", "a boolean", "x" * 200_000, id="boolean"),
    ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("declared", "expected", "value"), _LONG_REFUSED_VALUES)
    async def test_long_refused_value_is_cut_in_the_tool_error_with_its_length_marked(
        self,
        declared: str,
        expected: str,
        value: object,
    ):
        """The model reads the start of what it sent and how much was cut, not the whole value back."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool(declared, received), source="test")
        result = await reg.execute("typed", {"arg": value})
        assert "x" * 1_000 not in result["text"]
        cut = tools._REFUSED_VALUE_ECHO_CHARS
        echo = repr(value)
        assert result["text"] == (
            f"Error: Invalid arguments for 'typed': arg must be {expected}, "
            f"got {echo[:cut]}…(+{len(echo) - cut} chars)"
        )
        assert "arg" not in received

    @pytest.mark.asyncio
    async def test_long_refused_value_is_cut_in_the_coercion_warning_log(
        self,
        caplog: pytest.LogCaptureFixture,
    ):
        """The warning line carries the same cut echo, so a huge argument's text does not land in the log."""
        reg = ToolRegistry()
        reg.register(self._array_param_tool({}), source="test")
        value = "x" * 200_000
        with caplog.at_level(logging.WARNING, logger="tools"):
            await reg.execute("tag_tool", {"topics": value})
        assert "x" * 1_000 not in caplog.text
        cut = tools._REFUSED_VALUE_ECHO_CHARS
        echo = repr(value)
        assert (
            "Tool tag_tool argument coercion failed: topics must be a JSON array like "
            f'["a", "b"], got {echo[:cut]}…(+{len(echo) - cut} chars)'
        ) in caplog.text

    @staticmethod
    def _one_param_tool(declared: object, received: dict[str, object]) -> ToolSpec:
        """A tool with one optional param ``arg`` of the declared type; records what it got."""

        def fn(arg=None):
            received["arg"] = arg
            return "ok"

        return ToolSpec(
            name="typed",
            description="x",
            input_schema={
                "type": "object",
                "properties": {"arg": {"type": declared}},
            },
            function=fn,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("declared", "value", "message"),
        [
            ("array", 5, 'arg must be a JSON array like ["a", "b"], got 5'),
            (
                "array",
                {"a": 1},
                'arg must be a JSON array like ["a", "b"], got {\'a\': 1}',
            ),
            ("string", 5, "arg must be a string, got 5"),
            ("string", 1.5, "arg must be a string, got 1.5"),
            ("string", True, "arg must be a string, got True"),
            ("string", ["a"], "arg must be a string, got ['a']"),
            ("string", {"a": 1}, "arg must be a string, got {'a': 1}"),
            ("integer", 3.5, "arg must be an integer, got 3.5"),
            ("integer", True, "arg must be an integer, got True"),
            ("integer", [1], "arg must be an integer, got [1]"),
            ("integer", {"n": 1}, "arg must be an integer, got {'n': 1}"),
            ("number", True, "arg must be a number, got True"),
            ("number", [1.5], "arg must be a number, got [1.5]"),
            ("boolean", 1, "arg must be a boolean, got 1"),
            ("boolean", 0, "arg must be a boolean, got 0"),
            ("boolean", [True], "arg must be a boolean, got [True]"),
        ],
    )
    async def test_non_string_value_of_the_wrong_type_is_refused_before_dispatch(
        self,
        declared: str,
        value: object,
        message: str,
    ):
        """A value that is neither the declared type nor a string of it fails closed.

        The dict-for-array case is the dangerous one: a handler doing
        ``list(value)`` would iterate the dict's keys instead of failing.
        """
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool(declared, received), source="test")
        result = await reg.execute("typed", {"arg": value})
        assert result["text"] == f"Error: Invalid arguments for 'typed': {message}"
        assert "arg" not in received

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("declared", "value"),
        [
            ("string", "x"),
            ("integer", 7),
            ("number", 1.5),
            ("number", 2),
            ("boolean", False),
            ("array", ["a"]),
        ],
    )
    async def test_value_already_of_the_declared_type_passes_through_untouched(
        self,
        declared: str,
        value: object,
    ):
        """A value of the declared JSON type reaches the handler as sent — an integer is a number too."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool(declared, received), source="test")
        result = await reg.execute("typed", {"arg": value})
        assert result["text"] == "ok"
        assert received["arg"] == value
        assert type(received["arg"]) is type(value)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("value", "echo"),
        [
            pytest.param("inf", "'inf'", id="string-inf"),
            pytest.param("-Infinity", "'-Infinity'", id="string-minus-infinity"),
            pytest.param("nan", "'nan'", id="string-nan"),
            pytest.param("1e999999", "'1e999999'", id="string-past-float-range"),
            pytest.param(float("inf"), "inf", id="float-inf"),
            pytest.param(float("-inf"), "-inf", id="float-minus-inf"),
            pytest.param(float("nan"), "nan", id="float-nan"),
        ],
    )
    async def test_a_number_a_float_cannot_hold_finitely_is_refused_before_dispatch(
        self,
        value: object,
        echo: str,
    ):
        """JSON has no infinity or NaN; a ``number`` argument that is one reaches no handler.

        A handler compares the value (``sessions_spawn``'s ``timeout > 0``):
        ``inf`` would pass it and lift the helper's per-call timeout, ``nan``
        would fail it and silently take the default.
        """
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool("number", received), source="test")
        result = await reg.execute("typed", {"arg": value})
        assert result["text"] == (
            f"Error: Invalid arguments for 'typed': arg must be a finite number, got {echo}"
        )
        assert "arg" not in received

    @pytest.mark.asyncio
    async def test_an_integer_past_float_range_is_refused_as_a_number(self):
        """An int JSON's grammar allows but no float holds is refused, never handed on to overflow in a handler."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool("number", received), source="test")
        result = await reg.execute("typed", {"arg": 10**400})
        assert result["text"].startswith(
            "Error: Invalid arguments for 'typed': arg must be a finite number, got 1000"
        )
        assert "arg" not in received

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "raw", ['{"arg": 1e999}', '{"arg": Infinity}', '{"arg": NaN}']
    )
    async def test_tool_arguments_json_parses_to_infinity_or_nan_are_refused(
        self, raw: str
    ):
        """The providers read tool arguments with json.loads, which turns these into inf and nan."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool("number", received), source="test")
        result = await reg.execute("typed", json.loads(raw))
        assert "arg must be a finite number" in result["text"]
        assert "arg" not in received

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(sys.float_info.max, sys.float_info.max, id="largest-float"),
            pytest.param("1e308", 1e308, id="string-near-the-top"),
            pytest.param("-0.5", -0.5, id="string-negative"),
            pytest.param(10**300, 10**300, id="large-int-a-float-holds"),
        ],
    )
    async def test_a_finite_number_at_the_edge_of_float_range_still_passes(
        self, value: object, expected: object
    ):
        """The refusal is exactly the non-finite edge: the largest values a float holds reach the handler."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool("number", received), source="test")
        result = await reg.execute("typed", {"arg": value})
        assert result["text"] == "ok"
        assert received["arg"] == expected

    @pytest.mark.asyncio
    async def test_whole_valued_float_for_integer_reaches_handler_as_int(self):
        """3.0 is an integer in JSON; the handler gets int 3, usable as a slice index or int4."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool("integer", received), source="test")
        result = await reg.execute("typed", {"arg": 3.0})
        assert result["text"] == "ok"
        assert received["arg"] == 3
        assert type(received["arg"]) is int

    @pytest.mark.asyncio
    @pytest.mark.parametrize("declared", ["object", ["string", "null"]])
    async def test_value_for_an_unchecked_declared_type_passes_through_untouched(
        self,
        declared: object,
    ):
        """Only the five checked types are enforced; an object or a union type is handed on as sent."""
        reg = ToolRegistry()
        received: dict[str, object] = {}
        reg.register(self._one_param_tool(declared, received), source="test")
        result = await reg.execute("typed", {"arg": 5})
        assert result["text"] == "ok"
        assert received["arg"] == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "declared", ["string", "integer", "number", "boolean", "array"]
    )
    async def test_null_for_an_optional_param_passes_through_for_every_type(
        self, declared: str
    ):
        """A model-sent null reaches the handler as None, whatever type the schema declares."""
        reg = ToolRegistry()
        received: dict[str, object] = {"arg": "unset"}
        reg.register(self._one_param_tool(declared, received), source="test")
        result = await reg.execute("typed", {"arg": None})
        assert result["text"] == "ok"
        assert received["arg"] is None


class TestAttachmentSourceRegistry:
    """execute() records the ``text`` argument behind tool-generated files.

    The send_message mirror uses the record to surface a tts script in the
    user session instead of only the literal text param (often a bare sigil).
    """

    @staticmethod
    def _tts_like_tool(out_path: str) -> ToolSpec:
        """A tool that takes ``text`` and returns a generated file path."""

        def fn(text: str) -> dict[str, object]:
            return {"text": "Voice message sent", "attachments": [out_path]}

        return ToolSpec(
            name="fake_tts",
            description="x",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
            function=fn,
        )

    @pytest.mark.asyncio
    async def test_text_arg_with_attachment_is_recorded(self, tmp_path):
        from tools import attachment_source_text

        out = tmp_path / "speech.mp3"
        out.write_bytes(b"id3")
        reg = ToolRegistry()
        reg.register(self._tts_like_tool(str(out)), source="test")
        await reg.execute("fake_tts", {"text": "the spoken script"})
        assert attachment_source_text(str(out)) == "the spoken script"

    @pytest.mark.asyncio
    async def test_attachment_without_text_arg_is_not_recorded(self, tmp_path):
        """send_file-shaped tools (path in, attachment out) record nothing."""
        from tools import attachment_source_text

        out = tmp_path / "doc.pdf"
        out.write_bytes(b"pdf")

        def fn(file_path: str) -> dict[str, object]:
            return {"text": "Sending doc.pdf", "attachments": [file_path]}

        reg = ToolRegistry()
        reg.register(
            ToolSpec(
                name="fake_send_file",
                description="x",
                input_schema={
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                },
                function=fn,
            ),
            source="test",
        )
        await reg.execute("fake_send_file", {"file_path": str(out)})
        assert attachment_source_text(str(out)) is None

    @pytest.mark.asyncio
    async def test_registry_is_bounded(self, tmp_path):
        """Old entries are evicted FIFO once the cap is exceeded."""
        from tools import _ATTACHMENT_SOURCE_MAX, attachment_source_text

        reg = ToolRegistry()
        first = tmp_path / "f0.mp3"
        first.write_bytes(b"x")
        reg.register(self._tts_like_tool(str(first)), source="test")
        await reg.execute("fake_tts", {"text": "script 0"})
        for i in range(1, _ATTACHMENT_SOURCE_MAX + 1):
            p = tmp_path / f"f{i}.mp3"
            p.write_bytes(b"x")
            reg2 = ToolRegistry()
            reg2.register(self._tts_like_tool(str(p)), source="test")
            await reg2.execute("fake_tts", {"text": f"script {i}"})
        assert attachment_source_text(str(first)) is None
        assert attachment_source_text(
            str(tmp_path / f"f{_ATTACHMENT_SOURCE_MAX}.mp3")
        ) == (f"script {_ATTACHMENT_SOURCE_MAX}")
