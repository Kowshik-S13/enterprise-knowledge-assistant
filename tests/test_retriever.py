from collections.abc import Iterable

import pytest

from atlas.rag import HybridRetriever
from atlas.rag.retriever import Chunk, tokenize
from atlas.tools.documents import build_document_tool


@pytest.mark.parametrize(
    ("query", "expected_source", "expected_text"),
    [
        ("How many PTO days do employees get?", "employee-handbook.md", "20 days of paid time off"),
        ("NR-200 battery warranty", "product-nr200.md", "3,000 charge cycles"),
        ("Q3 2026 total revenue", "financials-fy2026.md", "$53.1M"),
        ("report a lost laptop", "security-policy.md", "within **1 hour**"),
        ("meal per diem international travel", "employee-handbook.md", "USD 100 per day"),
    ],
)
def test_finds_the_right_passage(
    retriever: HybridRetriever, query: str, expected_source: str, expected_text: str
) -> None:
    hits = retriever.search(query, top_k=3)
    assert hits, "expected at least one hit"
    assert any(h.chunk.source == expected_source and expected_text in h.chunk.text for h in hits), [
        (h.chunk.id, h.chunk.text[:80]) for h in hits
    ]


def test_chunks_carry_section_titles(retriever: HybridRetriever) -> None:
    hit = retriever.search("parental leave weeks", top_k=1)[0]
    assert "Parental Leave" in hit.chunk.section


def test_no_term_overlap_returns_nothing(retriever: HybridRetriever) -> None:
    assert retriever.search("zzzz qqqq") == []


def test_tokenizer_keeps_product_codes() -> None:
    assert "nr-200" in tokenize("What is the NR-200 payload?")
    assert "the" not in tokenize("the payload")


def test_rrf_fuses_two_rankings() -> None:
    class FakeEmbedder:
        """Puts 'vacation' and 'pto' close together, like a real embedding model would."""

        def _vec(self, text: str) -> list[float]:
            t = text.lower()
            return [float("pto" in t or "vacation" in t), float("laptop" in t), 0.1]

        def embed(self, texts):  # type: ignore[no-untyped-def]
            return [self._vec(t) for t in texts]

        def query_embed(self, texts):  # type: ignore[no-untyped-def]
            return [self._vec(t) for t in texts]

    chunks = [
        Chunk("a#0", "a.md", "", "Employees get 20 PTO days."),
        Chunk("b#1", "b.md", "", "Laptop refresh every 3 years."),
    ]
    retriever = HybridRetriever(chunks, embedder=FakeEmbedder())
    assert retriever.mode == "hybrid"
    # No keyword overlap with "vacation", but the dense side still finds the PTO chunk.
    hits = retriever.search("how much vacation", top_k=1)
    assert hits[0].chunk.id == "a#0"
    assert hits[0].bm25_rank is None and hits[0].dense_rank == 1


def test_document_tool_formats_citations(retriever: HybridRetriever) -> None:
    tool = build_document_tool(retriever, max_chars=8000)
    out = tool.invoke({"query": "FleetOS ARR", "top_k": 2})
    assert out.startswith('<documents query="FleetOS ARR">')
    assert 'source="financials-fy2026.md' in out
    assert "No internal documents matched" in tool.invoke({"query": "zzzz qqqq"})


class KeywordReranker:
    """Stands in for a cross-encoder: scores passages by whether they contain a phrase."""

    def __init__(self, phrase: str) -> None:
        self.phrase = phrase
        self.calls: list[tuple[str, int]] = []

    def rerank(self, query: str, documents: Iterable[str]) -> Iterable[float]:
        docs = list(documents)
        self.calls.append((query, len(docs)))
        return [10.0 if self.phrase in d else 0.0 for d in docs]


def test_reranker_reorders_the_fused_candidates(retriever: HybridRetriever) -> None:
    reranker = KeywordReranker("Warranty and Support")
    reranked = HybridRetriever(retriever.chunks, reranker=reranker)
    assert reranked.mode == "bm25+rerank"
    query = "How long is the battery covered?"
    first_stage = retriever.search(query, top_k=3)
    assert "Warranty" not in first_stage[0].chunk.section  # keyword search ranks it 2nd
    assert any("Warranty" in h.chunk.section for h in first_stage)

    hit = reranked.search(query, top_k=1)[0]
    assert "Warranty and Support" in hit.chunk.section
    assert hit.rerank_score == 10.0
    assert hit.bm25_rank is not None and hit.bm25_rank > 1  # first-stage rank kept for debugging
    # Only the top fused candidates are re-scored, never the whole corpus.
    assert reranker.calls and reranker.calls[0][1] <= 20


def test_reranker_cannot_recover_what_the_first_stage_missed(
    retriever: HybridRetriever,
) -> None:
    # "new baby" shares no words with the Parental Leave section, so keyword search never
    # returns it and the reranker never sees it. Embeddings fix the recall, reranking the order.
    reranked = HybridRetriever(retriever.chunks, reranker=KeywordReranker("Parental Leave"))
    hits = reranked.search("time off for a new baby", top_k=5)
    assert all("Parental Leave" not in h.chunk.section for h in hits)


def test_retrieval_eval_labels_point_at_real_sections(retriever: HybridRetriever) -> None:
    from evals.retrieval_eval import evaluate, load_queries

    cases = load_queries()
    assert len(cases) >= 20
    sections = {(c.source, c.section.lower()) for c in retriever.chunks}
    for case in cases:
        assert any(
            source == case["source"] and any(s.lower() in sec for s in case["sections"])
            for source, sec in sections
        ), case["query"]
    scores = evaluate(retriever, cases)
    assert 0 <= scores["hit@1"] <= scores["hit@3"] <= 1
    assert 0 <= scores["mrr"] <= 1
