"""Tests for retrieval metrics (BEIR / MTEB definitions) and fidelity to the reference."""

import math

import numpy as np
import pytest

from embedding_bench.measurement import metrics
from embedding_bench.measurement.metrics import Ranking, Reference, fidelity


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _diagonal(n: int) -> list[dict[int, int]]:
    """Query i's only relevant document is document i."""
    return [{i: 1} for i in range(n)]


class TestRankingFromEmbeddings:
    def test_orders_best_first(self):
        docs = _unit(np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]))
        queries = _unit(np.array([[1.0, 0.1]]))
        ranking = Ranking.from_embeddings(queries, docs, [{0: 1}], k=3)
        assert ranking.indices.tolist() == [[0, 2, 1]]

    def test_clamps_k_to_number_of_documents(self):
        docs = _unit(np.eye(3))
        assert Ranking.from_embeddings(docs, docs, _diagonal(3), k=10).indices.shape == (3, 3)

    def test_excluded_document_is_never_ranked(self):
        docs = _unit(np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]))
        queries = _unit(np.array([[1.0, 0.0], [1.0, 0.0]]))
        ranking = Ranking.from_embeddings(queries, docs, [{1: 1}, {0: 1}], k=2, excluded=[0, -1])
        assert ranking.indices.tolist() == [[1, 2], [0, 1]]  # query 0 cannot retrieve its own text

    def test_blocks_of_queries_give_the_same_ranking(self, monkeypatch):
        rng = np.random.default_rng(0)
        queries, docs = _unit(rng.normal(size=(7, 4))), _unit(rng.normal(size=(5, 4)))
        whole = Ranking.from_embeddings(queries, docs, _diagonal(5) + [{0: 1}] * 2, k=3, excluded=[1] * 7)
        monkeypatch.setattr(metrics, "SIMILARITY_BLOCK", 10)  # two queries per block
        blocked = Ranking.from_embeddings(queries, docs, _diagonal(5) + [{0: 1}] * 2, k=3, excluded=[1] * 7)
        assert np.array_equal(whole.indices, blocked.indices)
        assert 1 not in whole.indices


class TestRankingMetrics:
    def test_perfect_ranking(self):
        ranking = Ranking(np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1]]), _diagonal(3))  # gold always first
        assert ranking.recall_at(1) == 1.0
        assert ranking.recall_at(5) == 1.0
        assert ranking.mean_reciprocal_rank() == 1.0
        assert ranking.ndcg_at(10) == pytest.approx(1.0)

    def test_relevant_document_never_retrieved(self):
        ranking = Ranking(np.array([[1, 2], [0, 2]]), _diagonal(2))
        assert ranking.recall_at(1) == 0.0
        assert ranking.recall_at(10) == 0.0
        assert ranking.mean_reciprocal_rank() == 0.0
        assert ranking.ndcg_at(10) == 0.0

    def test_reciprocal_rank_is_averaged(self):
        ranking = Ranking(np.array([[0, 1], [0, 1]]), _diagonal(2))  # RR 1.0 for query 0, 0.5 for query 1
        assert ranking.mean_reciprocal_rank() == pytest.approx(0.75)
        assert ranking.recall_at(1) == pytest.approx(0.5)

    def test_recall_is_the_fraction_of_relevant_documents_found(self):
        ranking = Ranking(np.array([[0, 5, 1]]), [{0: 1, 1: 1, 2: 1, 3: 1}])
        assert ranking.recall_at(2) == pytest.approx(1 / 4)
        assert ranking.recall_at(3) == pytest.approx(2 / 4)

    def test_mrr_uses_the_first_relevant_document(self):
        assert Ranking(np.array([[4, 2, 1]]), [{1: 1, 2: 1}]).mean_reciprocal_rank() == pytest.approx(0.5)

    def test_ndcg_uses_grades_as_gains(self):
        # Retrieved: the grade-1 document first, then the grade-2 one. Ideal: grade 2, then grade 1.
        ranking = Ranking(np.array([[1, 0, 7]]), [{0: 2, 1: 1}])
        dcg = 1 / math.log2(2) + 2 / math.log2(3)
        ideal = 2 / math.log2(2) + 1 / math.log2(3)
        assert ranking.ndcg_at(10) == pytest.approx(dcg / ideal)

    def test_ndcg_ideal_is_cut_at_k(self):
        ranking = Ranking(np.array([[0, 9]]), [{0: 1, 1: 1, 2: 1}])  # one of three relevant, at rank 1
        assert ranking.ndcg_at(1) == pytest.approx(1.0)
        assert ranking.ndcg_at(2) == pytest.approx(1 / (1 + 1 / math.log2(3)))

    def test_rejects_queries_without_relevant_documents(self):
        with pytest.raises(ValueError, match="relevant"):
            Ranking(np.array([[0]]), [{}])

    def test_top_k_overlap_is_order_insensitive(self):
        assert Ranking(np.array([[1, 0]]), [{0: 1}]).top_k_overlap(Ranking(np.array([[0, 1]]), [{0: 1}])) == 1.0

    def test_top_k_overlap_partial(self):
        mine = Ranking(np.array([[0, 1], [0, 2]]), _diagonal(2))
        reference = Ranking(np.array([[0, 1], [0, 1]]), _diagonal(2))  # query 1 shares 1 of 2 documents
        assert mine.top_k_overlap(reference) == pytest.approx(0.75)


class TestQualityMetrics:
    def _mixed_ranking(self):
        # Query 0 retrieves its relevant document first; query 1's relevant document is not in its top 10.
        return Ranking(np.array([[0, 1], [0, 1]]), [{0: 1}, {5: 1}])

    def test_means_match_the_individual_metrics(self):
        ranking = self._mixed_ranking()
        quality = ranking.quality(seed=0)
        assert quality.ndcg_at_10 == pytest.approx(ranking.ndcg_at(10))
        assert quality.recall_at_1 == pytest.approx(ranking.recall_at(1))
        assert quality.recall_at_5 == pytest.approx(ranking.recall_at(5))
        assert quality.recall_at_10 == pytest.approx(ranking.recall_at(10))
        assert quality.mrr_at_10 == pytest.approx(ranking.mean_reciprocal_rank())
        assert quality.recall_at_1 == pytest.approx(0.5) and quality.recall_at_10 == pytest.approx(0.5)

    def test_mixed_queries_have_a_positive_interval(self):
        quality = self._mixed_ranking().quality(seed=0)
        assert quality.ndcg_at_10_ci95 > 0
        assert quality.recall_at_10_ci95 > 0
        assert quality.mrr_at_10_ci95 > 0

    def test_a_perfect_ranking_has_an_empty_interval(self):
        ranking = Ranking(np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1]]), _diagonal(3))
        quality = ranking.quality(seed=0)
        assert quality.ndcg_at_10_ci95 == 0.0 and quality.recall_at_10_ci95 == 0.0 and quality.mrr_at_10_ci95 == 0.0

    def test_the_interval_is_reproducible_for_a_seed(self):
        ranking = self._mixed_ranking()
        assert ranking.quality(seed=7) == ranking.quality(seed=7)

    def test_a_single_query_has_no_spread(self):
        ranking = Ranking(np.array([[0, 1]]), [{0: 1}])
        assert ranking.quality(seed=0).ndcg_at_10_ci95 == 0.0

    def test_bootstrap_interval_brackets_the_mean(self):
        samples = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
        half_width = metrics.bootstrap_ci95(samples, seed=0, resamples=2000)
        assert 0 < half_width < 1
        assert samples.mean() - half_width < samples.mean() < samples.mean() + half_width


class TestFidelity:
    def test_identical_embeddings_are_perfect(self):
        emb = _unit(np.random.default_rng(0).normal(size=(5, 8)))
        ranking = Ranking(np.tile(np.arange(5), (5, 1)), _diagonal(5))
        reference = Reference(doc_embeddings=emb, ranking=ranking)

        result = fidelity(emb, ranking, reference)

        assert result.cos_mean == pytest.approx(1.0)
        assert result.cos_min == pytest.approx(1.0)
        assert result.top10_overlap == pytest.approx(1.0)

    def test_reports_cosine_drop_and_overlap(self):
        ref_emb = np.eye(2)
        reference = Reference(doc_embeddings=ref_emb, ranking=Ranking(np.array([[0, 1], [0, 1]]), _diagonal(2)))
        variant_emb = np.array([[1.0, 0.0], [0.0, 0.0]])  # second document lost its direction
        variant_ranking = Ranking(np.array([[0, 1], [0, 2]]), _diagonal(2))

        result = fidelity(variant_emb, variant_ranking, reference)

        assert result.cos_mean == pytest.approx(0.5)
        assert result.cos_min == pytest.approx(0.0)
        assert result.top10_overlap == pytest.approx(0.75)
