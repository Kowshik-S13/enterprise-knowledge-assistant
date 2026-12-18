"""Hybrid retriever: BM25 keyword search + optional dense embeddings, fused with RRF.

Why hybrid?
* **BM25** nails exact terms: product codes ("NR-200"), policy names, numbers.
* **Dense embeddings** catch paraphrases ("time off" ≈ "PTO", "laptop stipend" ≈ "equipment
  allowance").
* **Reciprocal Rank Fusion** merges the two ranked lists without having to calibrate their
  incomparable scores: score(d) = Σ 1 / (k + rank_i(d)).
* **Cross-encoder reranking** (optional, second stage): BM25 and embeddings score the query
  and a passage *separately*; a cross-encoder reads them *together*, which is far more
  accurate but too slow to run over every chunk. So it re-orders only the top fused
  candidates. This is the classic "retrieve many cheaply, then rerank a few carefully" pipeline.

The index lives in memory and is rebuilt at startup — fine for thousands of chunks. Past that,
swap `HybridRetriever` for a vector database (pgvector, Qdrant, OpenSearch) behind the same
`search()` interface.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from atlas.observability import get_logger
from atlas.rag.loader import chunk_documents, load_documents

log = get_logger(__name__)

RRF_K = 60
RERANK_CANDIDATES = 20  # how many fused candidates the cross-encoder re-scores
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "do",
        "does",
        "can",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # RRF score of the first stage
    bm25_rank: int | None
    dense_rank: int | None
    rerank_score: float | None = None  # cross-encoder relevance (higher is better)


class Reranker(Protocol):
    """Anything that scores (query, passage) pairs, e.g. fastembed's `TextCrossEncoder`."""

    def rerank(self, query: str, documents: Iterable[str]) -> Iterable[float]: ...


class HybridRetriever:
    def __init__(
        self, chunks: list[Chunk], embedder: Any | None = None, reranker: Reranker | None = None
    ) -> None:
        self.chunks = chunks
        self._embedder = embedder
        self._reranker = reranker
        self._bm25 = BM25Okapi([tokenize(self._index_text(c)) for c in chunks]) if chunks else None
        self._vectors: np.ndarray | None = None
        if embedder is not None and chunks:
            vectors = np.array(list(embedder.embed([self._index_text(c) for c in chunks])))
            self._vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    @staticmethod
    def _index_text(chunk: Chunk) -> str:
        # Index the section title with the body so "PTO policy" matches the PTO section.
        return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text

    @property
    def mode(self) -> str:
        first_stage = "hybrid" if self._vectors is not None else "bm25"
        return f"{first_stage}+rerank" if self._reranker is not None else first_stage

    @classmethod
    def from_directory(
        cls,
        root: Path,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
        dense: bool = False,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        rerank: bool = False,
        rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2",
    ) -> HybridRetriever:
        raw = chunk_documents(load_documents(root), chunk_size, chunk_overlap)
        chunks = [
            Chunk(id=f"{c.source}#{i}", source=c.source, section=c.section, text=c.text)
            for i, c in enumerate(raw)
        ]
        embedder = None
        if dense:
            try:
                from fastembed import TextEmbedding

                embedder = TextEmbedding(model_name=embedding_model)
            except Exception as exc:  # missing extra or no network to fetch the model
                log.warning("dense_retrieval_unavailable_falling_back_to_bm25", error=str(exc))
        reranker = None
        if rerank:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                reranker = TextCrossEncoder(model_name=rerank_model)
            except Exception as exc:  # missing extra or no network to fetch the model
                log.warning("reranker_unavailable_skipping_rerank", error=str(exc))
        retriever = cls(chunks, embedder, reranker)
        log.info("retriever_ready", chunks=len(chunks), mode=retriever.mode)
        return retriever

    def search(self, query: str, top_k: int = 4, candidates: int = 20) -> list[SearchHit]:
        if not self.chunks or self._bm25 is None:
            return []

        bm25_ranked: list[int] = []
        query_tokens = tokenize(query)
        if query_tokens:
            scores = self._bm25.get_scores(query_tokens)
            order = np.argsort(scores)[::-1][:candidates]
            bm25_ranked = [int(i) for i in order if scores[i] > 0]  # require term overlap

        dense_ranked: list[int] = []
        if self._vectors is not None and self._embedder is not None:
            q = np.array(next(iter(self._embedder.query_embed([query]))))
            sims = self._vectors @ (q / np.linalg.norm(q))
            dense_ranked = [int(i) for i in np.argsort(sims)[::-1][:candidates]]

        fused: dict[int, float] = {}
        for ranked in (bm25_ranked, dense_ranked):
            for rank, idx in enumerate(ranked):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        bm25_pos = {idx: r + 1 for r, idx in enumerate(bm25_ranked)}
        dense_pos = {idx: r + 1 for r, idx in enumerate(dense_ranked)}
        fused_ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

        if self._reranker is None or not fused_ranked:
            return [
                SearchHit(self.chunks[i], round(score, 5), bm25_pos.get(i), dense_pos.get(i))
                for i, score in fused_ranked[:top_k]
            ]

        pool = fused_ranked[:RERANK_CANDIDATES]
        passages = [self._index_text(self.chunks[i]) for i, _ in pool]
        relevance = [float(s) for s in self._reranker.rerank(query, passages)]
        reranked = sorted(zip(pool, relevance, strict=True), key=lambda x: x[1], reverse=True)
        return [
            SearchHit(
                self.chunks[i],
                round(score, 5),
                bm25_pos.get(i),
                dense_pos.get(i),
                rerank_score=round(rel, 4),
            )
            for (i, score), rel in reranked[:top_k]
        ]
