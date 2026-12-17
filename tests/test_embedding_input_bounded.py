"""A text longer than the embedder takes is cut to its input limit before it is embedded.

Recall embeds the user's whole message as its query. A message carrying a
pasted document can run past text-embedding-3-small's limit of 8,191 tokens
per input: the embedder answers 400, the vector legs of recall drop out for
that turn, and the turn logs ERROR lines.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import httpx
import pytest

from config import Config
from context import _estimate_tokens
from memory import MemoryInterface

_LIMIT = 8191
_EMBEDDER = dict(
    embedding_api_key="key",
    embedding_model="text-embedding-3-small",
    embedding_base_url="https://api.example.com/v1",
    embedding_timeout=15,
    fts_min_results=3,
)


class _Embedder:
    """The embeddings endpoint: 400 for an input over the limit, a vector otherwise."""

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def post(self, url: str, json: dict[str, Any], **_: object) -> httpx.Response:
        self.inputs.append(json["input"])
        request = httpx.Request("POST", url)
        if _estimate_tokens(json["input"]) > _LIMIT:
            return httpx.Response(400, json={"error": "too long"}, request=request)
        body = {"data": [{"embedding": [0.1] * 1536}], "usage": {"prompt_tokens": 1}}
        return httpx.Response(200, json=body, request=request)


def _document(tokens: int) -> str:
    words = "Das Protokoll läuft weiter, the meeting notes go on and on. "
    text = words * (tokens // 10 + 1)
    assert _estimate_tokens(text) > tokens
    return text


@pytest.mark.asyncio
async def test_a_message_over_the_limit_is_embedded_cut_to_it(pool: Any) -> None:
    memory = MemoryInterface(pool=pool, embedding_max_tokens=_LIMIT, **_EMBEDDER)
    embedder = _Embedder()
    message = _document(8500)

    with patch("memory.httpx.post", side_effect=embedder.post):
        embedding = await memory.embed(message)

    assert embedding, "the bounded text embeds"
    (sent,) = embedder.inputs
    assert _estimate_tokens(sent) <= _LIMIT
    assert message.startswith(sent[:1000])


@pytest.mark.asyncio
async def test_a_text_within_the_limit_is_sent_whole(pool: Any) -> None:
    memory = MemoryInterface(pool=pool, embedding_max_tokens=_LIMIT, **_EMBEDDER)
    embedder = _Embedder()

    with patch("memory.httpx.post", side_effect=embedder.post):
        await memory.embed("what did he say about the album?")

    assert embedder.inputs == ["what did he say about the album?"]


@pytest.mark.asyncio
async def test_the_cut_text_is_what_the_cache_answers_for(pool: Any) -> None:
    memory = MemoryInterface(pool=pool, embedding_max_tokens=_LIMIT, **_EMBEDDER)
    embedder = _Embedder()
    message = _document(9000)

    with patch("memory.httpx.post", side_effect=embedder.post):
        first = await memory.embed(message)
        second = await memory.embed(message)

    assert first and second == first
    assert len(embedder.inputs) == 1, "the second call is a cache hit"


def test_the_limit_is_the_embeddings_models_max_context_tokens(
    minimal_toml_data: dict[str, Any],
) -> None:
    minimal_toml_data["models"]["embeddings"]["max_context_tokens"] = _LIMIT
    assert Config(minimal_toml_data).embedding_max_tokens == _LIMIT


def test_no_limit_when_the_model_names_none(
    minimal_toml_data: dict[str, Any],
) -> None:
    assert Config(minimal_toml_data).embedding_max_tokens == 0
