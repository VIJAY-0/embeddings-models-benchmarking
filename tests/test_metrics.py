"""Tests for retrieval metrics and fidelity to the reference."""

import numpy as np
import pytest

from embedding_bench.metrics import Ranking, Reference, fidelity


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


class TestFidelity:
    def test_identical_embeddings_are_perfect(self):
        emb = _unit(np.random.default_rng(0).normal(size=(5, 8)))
        ranking = Ranking(np.tile(np.arange(5), (5, 1)))
        reference = Reference(doc_embeddings=emb, ranking=ranking)

        result = fidelity(emb, ranking, reference)

        assert result.cos_mean == pytest.approx(1.0)
        assert result.cos_min == pytest.approx(1.0)
        assert result.top10_overlap == pytest.approx(1.0)

    def test_reports_cosine_drop_and_overlap(self):
        ref_emb = np.eye(2)
        reference = Reference(doc_embeddings=ref_emb, ranking=Ranking(np.array([[0, 1], [0, 1]])))
        variant_emb = np.array([[1.0, 0.0], [0.0, 0.0]])  # second document lost its direction
        variant_ranking = Ranking(np.array([[0, 1], [0, 2]]))

        result = fidelity(variant_emb, variant_ranking, reference)

        assert result.cos_mean == pytest.approx(0.5)
        assert result.cos_min == pytest.approx(0.0)
        assert result.top10_overlap == pytest.approx(0.75)
