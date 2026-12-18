"""Tests for retrieval metrics, fidelity, and relative ratios (no model downloads needed)."""

import numpy as np
import pytest

from embedding_bench.metrics import FidelityComparator, Ranking, Reference
from embedding_bench.results import RelativeRatios, ResultRow


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class TestRankingFromEmbeddings:
    def test_orders_best_first(self):
        docs = _unit(np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]))
        queries = _unit(np.array([[1.0, 0.1]]))
        ranking = Ranking.from_embeddings(queries, docs, k=3)
        assert ranking.indices.tolist() == [[0, 2, 1]]

    def test_clamps_k_to_number_of_documents(self):
        docs = _unit(np.eye(3))
        assert Ranking.from_embeddings(docs, docs, k=10).indices.shape == (3, 3)


class TestRankingMetrics:
    def test_perfect_ranking(self):
        ranking = Ranking(np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1]]))  # gold is always at rank 1
        assert ranking.recall_at(1) == 1.0
        assert ranking.recall_at(5) == 1.0
        assert ranking.mean_reciprocal_rank() == 1.0

    def test_relevant_document_never_retrieved(self):
        ranking = Ranking(np.array([[1, 2], [0, 2]]))
        assert ranking.recall_at(1) == 0.0
        assert ranking.recall_at(10) == 0.0
        assert ranking.mean_reciprocal_rank() == 0.0

    def test_reciprocal_rank_is_averaged(self):
        ranking = Ranking(np.array([[0, 1], [0, 1]]))  # RR 1.0 for query 0, 0.5 for query 1
        assert ranking.mean_reciprocal_rank() == pytest.approx(0.75)
        assert ranking.recall_at(1) == pytest.approx(0.5)

    def test_top_k_overlap_is_order_insensitive(self):
        assert Ranking(np.array([[1, 0]])).top_k_overlap(Ranking(np.array([[0, 1]]))) == 1.0

    def test_top_k_overlap_partial(self):
        mine = Ranking(np.array([[0, 1], [0, 2]]))
        reference = Ranking(np.array([[0, 1], [0, 1]]))  # query 1 shares 1 of 2 documents
        assert mine.top_k_overlap(reference) == pytest.approx(0.75)


class TestFidelityComparator:
    def test_identical_embeddings_are_perfect(self):
        emb = _unit(np.random.default_rng(0).normal(size=(5, 8)))
        ranking = Ranking(np.tile(np.arange(5), (5, 1)))
        reference = Reference(doc_embeddings=emb, ranking=ranking)

        fidelity = FidelityComparator(reference).compare(emb, ranking)

        assert fidelity.cos_mean == pytest.approx(1.0)
        assert fidelity.cos_min == pytest.approx(1.0)
        assert fidelity.top10_overlap == pytest.approx(1.0)

    def test_reports_cosine_drop_and_overlap(self):
        ref_emb = np.eye(2)
        reference = Reference(doc_embeddings=ref_emb, ranking=Ranking(np.array([[0, 1], [0, 1]])))
        variant_emb = np.array([[1.0, 0.0], [0.0, 0.0]])  # second document lost its direction
        variant_ranking = Ranking(np.array([[0, 1], [0, 2]]))

        fidelity = FidelityComparator(reference).compare(variant_emb, variant_ranking)

        assert fidelity.cos_mean == pytest.approx(0.5)
        assert fidelity.cos_min == pytest.approx(0.0)
        assert fidelity.top10_overlap == pytest.approx(0.75)


class TestRelativeRatios:
    @staticmethod
    def _row(precision, size_mb, docs_per_sec, model="m"):
        row = ResultRow(model=model, precision=precision)
        row.size_mb = size_mb
        row.docs_per_sec = docs_per_sec
        return row

    def test_uses_fp32_baseline(self):
        rows = [self._row("fp32", 100.0, 10.0), self._row("int8", 25.0, 30.0)]
        RelativeRatios().apply(rows)
        assert rows[0].size_ratio == pytest.approx(1.0)
        assert rows[1].size_ratio == pytest.approx(0.25)
        assert rows[1].speedup == pytest.approx(3.0)

    def test_skips_rows_without_baseline_or_measurements(self):
        failed_baseline = ResultRow(model="m", precision="fp32")  # never measured
        partial = ResultRow(model="m", precision="int8")
        partial.size_mb = 25.0  # no throughput
        rows = [failed_baseline, partial]

        RelativeRatios().apply(rows)

        assert rows[0].size_ratio is None
        assert rows[1].speedup is None
        assert rows[1].size_ratio is None
