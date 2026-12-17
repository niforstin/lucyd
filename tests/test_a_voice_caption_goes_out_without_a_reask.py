"""A voice turn's closing text goes out under the voice note as it is, never asked about again.

A caption re-ask, which handed a voice turn's content-free closing text back to
the model once before delivery, nearly always got the same text back and cost
one more model call each time. It is gone: the loop asks a live user turn nothing at its
close, and the text the turn ends on is delivered.
"""

from types import SimpleNamespace
from typing import cast

from config import Config, Pronouns
from pipeline import MessagePipeline, _MessageState
from providers import LLMResponse, Usage

# The shape of the close it was built against: a proofread verdict about
# the user in the third person, under a voice note, no list, link,
# number, file or code. Made-up words of the same shape.
_CLOSE = (
    "Reads clean. The draft's updated: the plan now reflects the new "
    "direction, and the open question from earlier is written down for "
    "later. Good spot to leave it until they're rested."
)


def _final_nudge(text: str, *, voice: bool = True) -> str | None:
    pipe = object.__new__(MessagePipeline)
    # Only the fields a turn's close reads.
    pipe._config = cast(
        Config,
        SimpleNamespace(
            silent_token="NO_REPLY",
            silent_tokens=["NO_REPLY"],
            user_pronouns=Pronouns("they", "them", "their"),
        ),
    )
    ctx = _MessageState(
        text="",
        sender="nicolas",
        talker="user",
        trace_id="0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
        inbound_voice=voice,
    )
    response = LLMResponse(
        text=text,
        tool_calls=[],
        stop_reason="end_turn",
        usage=Usage(),
        attachments=["/tmp/lucyd-tts-0a1b2c3d.mp3"],
    )
    return pipe._final_nudge(ctx, response)


def test_a_content_free_caption_under_a_voice_note_is_not_asked_about() -> None:
    assert _final_nudge(_CLOSE) is None


def test_a_typed_turn_is_not_asked_about_either() -> None:
    assert _final_nudge(_CLOSE, voice=False) is None


def test_the_pipeline_carries_no_caption_check() -> None:
    assert not hasattr(MessagePipeline, "_caption_reask")
