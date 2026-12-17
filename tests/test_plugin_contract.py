"""Tests for the plugin runtime contract (plugins.py).

Covers:
- Typed error hierarchy and its classification attributes
- run_plugin_op: success, non-retryable, retryable exhaustion, retry success
- Prometheus emission (calls_total, duration_seconds, retries_total)
- ToolRegistry integration with PluginError subclasses
- strip_audio_tags: voice-direction tags never reach a text the user reads
- transcribe_audio_attachments + the critical-preprocessor dispatch it feeds:
  one failed transcription costs that attachment only
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import metrics
import plugins as plugins_mod
from attachments import Attachment
from pipeline import _VOICE_INBOUND_RE, MessagePipeline
from plugins import (
    _TRANSCRIPTION_NO_SPEECH,
    AUDIO_TAGS,
    PluginAuth,
    PluginEmptyOutput,
    PluginError,
    PluginInvalidInput,
    PluginNotConfigured,
    PluginQuota,
    PluginTransient,
    PluginUpstream,
    PreprocessorSpec,
    TranscribeFn,
    list_plugin_health,
    mark_configured,
    mark_unconfigured,
    plugin_health,
    record_registrations,
    strip_audio_tags,
    run_plugin_op,
    transcribe_audio_attachments,
)
from tools import ToolRegistry, ToolSpec


# ─── Error hierarchy classification ──────────────────────────────


class TestPluginErrorClassification:
    """Each subclass declares the right code, retryable, and user_safe flags."""

    def test_base_defaults(self) -> None:
        err = PluginError("something")
        assert err.code == "plugin_error"
        assert err.retryable is False
        assert err.user_safe is False
        assert str(err) == "something"

    def test_empty_message_falls_back_to_class_name(self) -> None:
        err = PluginAuth()
        assert str(err) == "PluginAuth"

    def test_invalid_input_is_user_safe(self) -> None:
        err = PluginInvalidInput("voice_id 'foo' not found")
        assert err.code == "invalid_input"
        assert err.user_safe is True
        assert err.retryable is False

    def test_transient_is_retryable(self) -> None:
        assert PluginTransient().retryable is True
        assert PluginTransient().code == "transient"

    def test_upstream_is_retryable(self) -> None:
        assert PluginUpstream().retryable is True
        assert PluginUpstream().code == "upstream"

    def test_auth_quota_empty_are_not_retryable(self) -> None:
        assert PluginAuth().retryable is False
        assert PluginQuota().retryable is False
        assert PluginEmptyOutput().retryable is False

    def test_not_configured(self) -> None:
        assert PluginNotConfigured().code == "not_configured"
        assert PluginNotConfigured().retryable is False


# ─── run_plugin_op ───────────────────────────────────────────────


class TestRunPluginOp:
    """Retry policy, metric emission, exception propagation."""

    @pytest.mark.asyncio
    async def test_success_path_returns_result(self) -> None:
        async def fn(x: int) -> int:
            return x * 2

        result = await run_plugin_op("test", "op", fn, 21)
        assert result == 42

    @pytest.mark.asyncio
    async def test_non_retryable_error_raises_immediately(self) -> None:
        calls = 0

        async def fn() -> None:
            nonlocal calls
            calls += 1
            raise PluginAuth("bad token")

        with pytest.raises(PluginAuth):
            await run_plugin_op("test", "op", fn, retry_max=3, retry_backoff=0)
        assert calls == 1

    @pytest.mark.asyncio
    async def test_retryable_error_retries_up_to_retry_max(self) -> None:
        calls = 0

        async def fn() -> None:
            nonlocal calls
            calls += 1
            raise PluginTransient("timeout")

        with pytest.raises(PluginTransient):
            await run_plugin_op("test", "op", fn, retry_max=2, retry_backoff=0)
        assert calls == 3  # initial + 2 retries

    @pytest.mark.asyncio
    async def test_retryable_recovers_on_later_attempt(self) -> None:
        calls = 0

        async def fn() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise PluginTransient("still timing out")
            return "finally"

        result = await run_plugin_op(
            "test",
            "op",
            fn,
            retry_max=3,
            retry_backoff=0,
        )
        assert result == "finally"
        assert calls == 3

    @pytest.mark.asyncio
    async def test_user_safe_invalid_input_is_not_retried(self) -> None:
        calls = 0

        async def fn() -> None:
            nonlocal calls
            calls += 1
            raise PluginInvalidInput("bad voice")

        with pytest.raises(PluginInvalidInput):
            await run_plugin_op("test", "op", fn, retry_max=5, retry_backoff=0)
        assert calls == 1

    @pytest.mark.asyncio
    async def test_emits_success_metric(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")

        async def fn() -> str:
            return "ok"

        before = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="metric_test_s",
            operation="op",
            status="success",
            code="",
        )._value.get()
        await run_plugin_op("metric_test_s", "op", fn, retry_backoff=0)
        after = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="metric_test_s",
            operation="op",
            status="success",
            code="",
        )._value.get()
        assert after == before + 1

    @pytest.mark.asyncio
    async def test_emits_error_metric_with_code(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")

        async def fn() -> None:
            raise PluginAuth("bad token")

        before = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="metric_test_e",
            operation="op",
            status="error",
            code="auth_failed",
        )._value.get()
        with pytest.raises(PluginAuth):
            await run_plugin_op(
                "metric_test_e",
                "op",
                fn,
                retry_max=0,
                retry_backoff=0,
            )
        after = metrics.PLUGIN_CALLS_TOTAL.labels(
            plugin="metric_test_e",
            operation="op",
            status="error",
            code="auth_failed",
        )._value.get()
        assert after == before + 1

    @pytest.mark.asyncio
    async def test_emits_retry_metric_per_retry(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")

        async def fn() -> None:
            raise PluginTransient("timeout")

        before = metrics.PLUGIN_RETRIES_TOTAL.labels(
            plugin="metric_test_r",
            operation="op",
            code="transient",
        )._value.get()
        with pytest.raises(PluginTransient):
            await run_plugin_op(
                "metric_test_r",
                "op",
                fn,
                retry_max=3,
                retry_backoff=0,
            )
        after = metrics.PLUGIN_RETRIES_TOTAL.labels(
            plugin="metric_test_r",
            operation="op",
            code="transient",
        )._value.get()
        assert after == before + 3  # 3 retries


# ─── Configure gauge ─────────────────────────────────────────────


class TestConfiguredGauge:
    """mark_configured / mark_unconfigured set the gauge correctly."""

    def test_mark_configured_sets_one(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")
        mark_configured("test_plugin_c", backend="testing")
        val = metrics.PLUGIN_CONFIGURED.labels(
            plugin="test_plugin_c",
            backend="testing",
        )._value.get()
        assert val == 1

    def test_mark_unconfigured_sets_zero(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")
        mark_configured("test_plugin_u", backend="testing")
        mark_unconfigured("test_plugin_u", backend="testing")
        val = metrics.PLUGIN_CONFIGURED.labels(
            plugin="test_plugin_u",
            backend="testing",
        )._value.get()
        assert val == 0


# ─── Plugin state registry / health endpoints ───────────────────


class TestPluginHealth:
    """list_plugin_health / plugin_health reflect mark_configured state and
    the names the loader registered."""

    def setup_method(self) -> None:
        plugins_mod._plugin_state.clear()

    def test_unknown_plugin_returns_none(self) -> None:
        assert plugin_health("nonexistent") is None

    def test_mark_configured_reflected_in_health(self) -> None:
        mark_configured("test_hc", backend="openai")
        health = plugin_health("test_hc")
        assert health == {
            "name": "test_hc",
            "configured": True,
            "backend": "openai",
            "tools": [],
            "preprocessors": [],
        }

    def test_mark_unconfigured_reflected_in_health(self) -> None:
        mark_unconfigured("test_hu", backend="")
        health = plugin_health("test_hu")
        assert health == {
            "name": "test_hu",
            "configured": False,
            "backend": "",
            "tools": [],
            "preprocessors": [],
        }

    def test_unconfigured_after_configured_overwrites(self) -> None:
        mark_configured("test_flip", backend="x")
        mark_unconfigured("test_flip", backend="x")
        assert plugin_health("test_flip") == {
            "name": "test_flip",
            "configured": False,
            "backend": "x",
            "tools": [],
            "preprocessors": [],
        }

    def test_registrations_name_what_the_loader_registered(self) -> None:
        mark_configured("test_reg", backend="elevenlabs")
        record_registrations("test_reg", ["tts"], [])
        assert plugin_health("test_reg") == {
            "name": "test_reg",
            "configured": True,
            "backend": "elevenlabs",
            "tools": ["tts"],
            "preprocessors": [],
        }

    def test_registrations_for_a_plugin_that_declared_no_state_are_dropped(
        self,
    ) -> None:
        """A plugin absent from the registry stays absent: the loader warns
        about the missing mark_configured / mark_unconfigured instead."""
        record_registrations("test_silent", ["tts"], ["stt"])
        assert plugin_health("test_silent") is None

    def test_configure_again_clears_an_earlier_registration(self) -> None:
        mark_configured("test_again", backend="x")
        record_registrations("test_again", ["tts"], [])
        mark_configured("test_again", backend="x")
        assert plugin_health("test_again")["tools"] == []

    def test_list_is_alphabetical(self) -> None:
        mark_configured("zeta")
        mark_configured("alpha")
        mark_configured("mu")
        names = [p["name"] for p in list_plugin_health()]
        assert names == ["alpha", "mu", "zeta"]


# ─── Tool registry integration ───────────────────────────────────


class TestToolRegistryPluginErrors:
    """ToolRegistry.execute translates PluginError subclasses for the agent."""

    @pytest.mark.asyncio
    async def test_invalid_input_message_is_visible_to_agent(self) -> None:
        reg = ToolRegistry()

        async def bad_arg_tool() -> str:
            raise PluginInvalidInput("voice_id 'foo' not found")

        reg.register(
            ToolSpec(
                name="t",
                description="",
                input_schema={"type": "object", "properties": {}},
                function=bad_arg_tool,
            ),
            source="test",
        )
        result = await reg.execute("t", {})
        assert "voice_id 'foo' not found" in result["text"]

    @pytest.mark.asyncio
    async def test_auth_error_returns_unavailable(self) -> None:
        reg = ToolRegistry()

        async def auth_fail() -> str:
            raise PluginAuth("invalid api key xyz123")

        reg.register(
            ToolSpec(
                name="t2",
                description="",
                input_schema={"type": "object", "properties": {}},
                function=auth_fail,
            ),
            source="test",
        )
        result = await reg.execute("t2", {})
        assert "unavailable" in result["text"]
        assert "invalid api key" not in result["text"]  # secret must not leak
        assert "xyz123" not in result["text"]

    @pytest.mark.asyncio
    async def test_quota_error_returns_unavailable(self) -> None:
        reg = ToolRegistry()

        async def quota_fail() -> str:
            raise PluginQuota("429 limit exceeded")

        reg.register(
            ToolSpec(
                name="t3",
                description="",
                input_schema={"type": "object", "properties": {}},
                function=quota_fail,
            ),
            source="test",
        )
        result = await reg.execute("t3", {})
        assert "unavailable" in result["text"]
        assert "429" not in result["text"]

    @pytest.mark.asyncio
    async def test_tool_call_total_increments_error_on_plugin_error(self) -> None:
        if not metrics.ENABLED:
            pytest.skip("prometheus_client not installed")
        reg = ToolRegistry()

        async def fail() -> str:
            raise PluginUpstream("500")

        reg.register(
            ToolSpec(
                name="t4",
                description="",
                input_schema={"type": "object", "properties": {}},
                function=fail,
            ),
            source="test",
        )
        before = metrics.TOOL_CALLS_TOTAL.labels(
            tool_name="t4", status="error"
        )._value.get()
        await reg.execute("t4", {})
        after = metrics.TOOL_CALLS_TOTAL.labels(
            tool_name="t4", status="error"
        )._value.get()
        assert after == before + 1

    @pytest.mark.asyncio
    async def test_secret_does_not_leak_via_exception_str(self) -> None:
        """PluginError subclasses used for secrets must collapse to 'unavailable'."""
        reg = ToolRegistry()

        async def leaky() -> str:
            raise PluginAuth("Bearer sk-live-9f8e7d6c5b4a3210")

        reg.register(
            ToolSpec(
                name="t5",
                description="",
                input_schema={"type": "object", "properties": {}},
                function=leaky,
            ),
            source="test",
        )
        with patch("tools.log") as mock_log:
            result = await reg.execute("t5", {})
        assert "sk-live" not in result["text"]
        # The log records the detail; the agent does not see it.
        assert mock_log.warning.called


class TestStripAudioTags:
    """Audio tags are voice-only: no text the user reads shows one."""

    def test_every_listed_tag_is_stripped(self) -> None:
        for tag in AUDIO_TAGS:
            assert strip_audio_tags(f"okay [{tag}] fine") == "okay fine"

    def test_tag_at_line_start_leaves_no_space(self) -> None:
        assert (
            strip_audio_tags("[sighs] okay\n[whispers] come here") == "okay\ncome here"
        )

    def test_tag_before_punctuation_leaves_no_space(self) -> None:
        assert strip_audio_tags("that was close [laughs softly].") == "that was close."

    def test_a_run_of_tags_leaves_one_gap(self) -> None:
        assert strip_audio_tags("hey [sighs] [softly] you") == "hey you"

    def test_case_insensitive(self) -> None:
        assert strip_audio_tags("[Laughs Softly] hey") == "hey"

    def test_other_brackets_are_untouched(self) -> None:
        text = (
            "Aus einer Stunde wurden fünf Minuten. [Pause] Der Plan blieb liegen. "
            "Hi [Name], see [the review](https://x.io) and [laughs](https://y.io)."
        )
        assert strip_audio_tags(text) == text

    def test_near_miss_is_not_a_tag(self) -> None:
        assert strip_audio_tags("a [laughing] b") == "a [laughing] b"

    @pytest.mark.parametrize(
        "tag",
        [
            "[sighs]",
            "[Sighs]",
            "[ sighs ]",
            "[\tsighs\t]",
            "[laughs  softly]",
            "[ Laughs \t Softly ]",
        ],
    )
    def test_spaces_inside_the_brackets_do_not_hide_a_tag(self, tag: str) -> None:
        """The elevenlabs voice performs these forms, so the user's text must not show them."""
        assert strip_audio_tags(f"hi {tag} there") == "hi there"

    @pytest.mark.parametrize(
        "text",
        [
            "see [ sighs ](http://x) there",
            "a [laughssoftly] b",
            "a [sig hs] b",
            "a [ Pause ] b",
        ],
    )
    def test_space_tolerance_makes_no_tag_of_anything_else(self, text: str) -> None:
        assert strip_audio_tags(text) == text

    def test_tag_only_text_becomes_empty(self) -> None:
        assert strip_audio_tags("[giggles]") == ""


# ─── One failed transcription costs one attachment ───────


# The fallback both STT plugins register on their critical PreprocessorSpec.
_STT_FALLBACK = "[voice message received — transcription unavailable]"


def _audio(name: str = "v1.oga", *, is_voice: bool = True) -> Attachment:
    return Attachment(
        content_type="audio/ogg",
        local_path=f"/tmp/{name}",
        filename=name,
        size=4096,
        is_voice=is_voice,
    )


def _photo() -> Attachment:
    return Attachment(
        content_type="image/jpeg",
        local_path="/tmp/p1.jpg",
        filename="p1.jpg",
        size=2048,
    )


async def _dispatch(
    text: str,
    attachments: list[Any],
    transcribe: TranscribeFn,
) -> tuple[str, list[Any] | None]:
    """Run the real critical-preprocessor dispatch over the real STT helper.

    The spec mirrors what ``whisper.py`` and ``mistral_stt.py`` register, so
    the assertions below are about the framework path a voice note actually
    takes, not about a stand-in.
    """

    async def _stt(text: str, atts: list[Any], _config: Any) -> tuple[str, list[Any]]:
        return await transcribe_audio_attachments(text, atts, transcribe)

    pipeline = SimpleNamespace(
        _preprocessors=[
            PreprocessorSpec(
                name="stt",
                fn=_stt,
                critical=True,
                fallback_text=_STT_FALLBACK,
            )
        ],
        _config=None,
    )
    return await MessagePipeline._run_preprocessors(pipeline, text, attachments)


class TestOneFailedTranscriptionCostsOneAttachment:
    """A failed voice note must not take the rest of the message with it.

    Two independent losses: the dispatch
    cleared *every* attachment on a critical failure, and the helper
    unwound the whole batch on the first raise — discarding transcripts it
    had already made and paid for. Audio albums and email both deliver a
    voice note beside other attachments, and both reach this path.
    """

    async def test_a_failed_voice_note_leaves_the_photo_beside_it(self) -> None:
        """Probe A: voice + photo, transcription fails — the photo survives."""

        async def failing(_path: str, _content_type: str) -> str:
            raise PluginUpstream("whisper 500")

        photo = _photo()
        text, remaining = await _dispatch("look at this", [_audio(), photo], failing)

        assert remaining == [photo]
        assert "look at this" in text
        assert "transcription unavailable" in text
        assert _VOICE_INBOUND_RE.search(text), repr(text)

    async def test_a_failing_second_voice_note_keeps_the_first_transcript(self) -> None:
        """Probe B: the first transcript is billed before the second is tried.

        whisper.py writes its ``metering.costs`` row inside the transcribe
        call, before the helper appends the text — so unwinding the batch
        threw away a transcript the operator had already paid for.
        """
        billed: list[str] = []

        async def transcribe(path: str, _content_type: str) -> str:
            if path.endswith("v2.oga"):
                raise PluginQuota("429")
            billed.append(path)
            return "guten morgen"

        text, remaining = await _dispatch(
            "",
            [_audio("v1.oga"), _audio("v2.oga")],
            transcribe,
        )

        assert billed == ["/tmp/v1.oga"]
        assert "guten morgen" in text
        assert "[voice message, saved: /tmp/v2.oga]: transcription unavailable" in text
        assert _VOICE_INBOUND_RE.search(text), repr(text)
        assert remaining is None

    async def test_an_unconfigured_plugin_leaves_every_attachment_alone(self) -> None:
        """Wholesale failure: nothing was transcribed, so nothing is consumed.

        ``PluginNotConfigured`` is raised before any backend call and is the
        same verdict for every attachment, so it propagates to the dispatch,
        which appends the plugin's own ``fallback_text``. The attachments go
        on to ``_process_attachments``, which labels them — the photo is not
        destroyed and the audio is named.
        """

        async def unconfigured(_path: str, _content_type: str) -> str:
            raise PluginNotConfigured("OpenAI client not initialized")

        voice, photo = _audio(), _photo()
        text, remaining = await _dispatch("", [voice, photo], unconfigured)

        assert remaining == [voice, photo]
        assert text == _STT_FALLBACK
        assert _VOICE_INBOUND_RE.search(text), repr(text)

    async def test_every_transcription_succeeding_is_unchanged(self) -> None:
        async def transcribe(path: str, _content_type: str) -> str:
            return "erste" if path.endswith("v1.oga") else "zweite"

        photo = _photo()
        text, remaining = await _dispatch(
            "caption",
            [_audio("v1.oga"), photo, _audio("v2.oga")],
            transcribe,
        )

        assert text == (
            "caption\n"
            "[voice message, saved: /tmp/v1.oga]: erste\n"
            "[voice message, saved: /tmp/v2.oga]: zweite"
        )
        assert remaining == [photo]

    async def test_a_failed_audio_file_is_not_announced_as_a_voice_message(
        self,
    ) -> None:
        """``is_voice`` decides the label on failure exactly as on success.

        A music file that failed to transcribe must not make the turn read
        as a voice turn — that would fire the voice reply cue and the voice
        backstop for something the user never spoke.
        """

        async def failing(_path: str, _content_type: str) -> str:
            raise PluginEmptyOutput("nothing came back")

        text, _ = await _dispatch("", [_audio("song.mp3", is_voice=False)], failing)

        assert (
            text
            == f"[audio transcription, saved: /tmp/song.mp3]: {_TRANSCRIPTION_NO_SPEECH}"
        )
        assert not _VOICE_INBOUND_RE.search(text)


class TestASilentRecordingIsNotAnOutage:
    """An STT call that answered with no words is not a broken transcriber.

    A voice note of digital silence (a muted microphone, a headset that did
    not connect) comes back ``empty_output``. Announced to the agent as
    ``transcription unavailable``, the words an outage gives, it would blame
    the speech-to-text service for what was a silent recording.
    """

    async def test_empty_stt_output_reaches_agent_as_no_speech_heard(self) -> None:
        async def silent(_path: str, _content_type: str) -> str:
            raise PluginEmptyOutput("Whisper returned empty transcription")

        text, remaining = await _dispatch("", [_audio()], silent)

        assert (
            text == f"[voice message, saved: /tmp/v1.oga]: {_TRANSCRIPTION_NO_SPEECH}"
        )
        assert "unavailable" not in text
        assert "ask for it again" in text
        assert _VOICE_INBOUND_RE.search(text), repr(text)
        assert remaining is None

    async def test_upstream_stt_error_still_reaches_agent_as_unavailable(self) -> None:
        async def broken(_path: str, _content_type: str) -> str:
            raise PluginUpstream("whisper 500")

        text, _ = await _dispatch("", [_audio()], broken)

        assert text == "[voice message, saved: /tmp/v1.oga]: transcription unavailable"
