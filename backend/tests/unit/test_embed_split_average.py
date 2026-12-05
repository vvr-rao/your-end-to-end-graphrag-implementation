"""Document vectors over the embedding cap: split into pieces, embed each,
average (token-weighted, unit length). No LLM call."""
from __future__ import annotations

import math

import pytest

from backend.app.services.embed_compress import (
    average_vectors,
    count_embed_tokens,
    embed_long_texts,
    split_for_embed,
)

tiktoken = pytest.importorskip("tiktoken")


def _long(paras: int, words: int = 120) -> str:
    return "\n\n".join(" ".join(f"word{p}x{i}" for i in range(words)) for p in range(paras))


def test_short_text_is_one_piece():
    assert split_for_embed("hello world", 8000) == ["hello world"]


def test_long_text_pieces_under_cap_and_lossless():
    text = _long(60)
    pieces = split_for_embed(text, 2000)
    assert len(pieces) >= 2
    assert all(count_embed_tokens(p) <= 2000 for p in pieces)
    # paragraph cuts keep every paragraph, in order
    assert "\n\n".join(pieces) == text


def test_huge_single_paragraph_is_hard_cut_under_cap():
    text = " ".join(f"tok{i}" for i in range(9000))
    pieces = split_for_embed(text, 2000)
    assert all(count_embed_tokens(p) <= 2000 for p in pieces)
    assert len(pieces) >= 2


def test_average_is_weighted_and_unit_length():
    v = average_vectors([[1.0, 0.0], [0.0, 1.0]], [3.0, 1.0])
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-9)
    assert v[0] > v[1]


class _FakeEmbedder:
    def __init__(self):
        self.calls = []

    async def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]


async def test_embed_long_texts_one_batch_and_meta():
    emb = _FakeEmbedder()
    vecs, meta = await embed_long_texts(["short", _long(60)], emb, target_tokens=2000)
    assert len(emb.calls) == 1                      # every piece in one batch
    assert len(vecs) == 2 and vecs[0] == [5.0, 1.0]  # within cap: vector unchanged
    assert meta[0]["pieces"] == 1 and meta[1]["pieces"] >= 2
    assert not meta[1]["truncated"]
    assert math.isclose(sum(x * x for x in vecs[1]), 1.0, rel_tol=1e-9)
