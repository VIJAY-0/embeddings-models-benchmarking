"""Retrieval quality, fidelity to the fp32 reference, and confidence intervals over queries.

Quality follows the BEIR / MTEB definitions (as computed by trec_eval), so numbers are comparable in kind:
nDCG@10 with the relevance grade as the gain, recall@k as the fraction of a query's relevant documents
found in its top k, and MRR@10. With one relevant document per query, recall@k is the hit rate.

Every quality metric is a mean over queries. `Ranking.quality` also gives the half-width of a 95%
percentile bootstrap confidence interval, resampling queries with replacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

Relevance = Sequence[Mapping[int, int]]  # per query: {document index: grade >= 1}
SIMILARITY_BLOCK = 50_000_000  # query x document scores computed at once (200 MB of float32)
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CHUNK = 200  # resamples computed at once, to keep memory flat for large query sets
CI_LOW, CI_HIGH = 2.5, 97.5  # percentiles of a 95% interval


class Ranking:
    """For each query, the indices of its most similar documents, best first, and their relevance grades."""

    def __init__(self, indices: np.ndarray, relevant: Relevance) -> None:
        if len(indices) != len(relevant):
            raise ValueError(f"{len(indices)} rankings but {len(relevant)} relevance judgements")
        if not all(relevant):
            raise ValueError("every query needs at least one relevant document")
        self.indices = indices
        self._gains = np.array([[judged.get(doc, 0) for doc in row] for row, judged in zip(indices.tolist(), relevant)],
                               dtype=float).reshape(indices.shape)
        self._num_relevant = np.array([len(judged) for judged in relevant], dtype=float)
        self._ideal_gains = [sorted(judged.values(), reverse=True) for judged in relevant]

    @classmethod
    def from_embeddings(cls, query_emb: np.ndarray, doc_emb: np.ndarray, relevant: Relevance, k: int = 10,
                        excluded: Sequence[int] = ()) -> Ranking:
        """Rank documents by cosine similarity (embeddings are normalised). k is clamped to the document
        count. excluded[i] >= 0 is a document never ranked for query i."""
        k = min(k, doc_emb.shape[0])
        excluded_arr = np.asarray(excluded, dtype=np.int64) if len(excluded) else None
        step = max(1, SIMILARITY_BLOCK // max(1, doc_emb.shape[0]))
        blocks = []
        for start in range(0, len(query_emb), step):
            sims = query_emb[start:start + step] @ doc_emb.T
            if excluded_arr is not None:
                block = excluded_arr[start:start + step]
                rows = np.flatnonzero(block >= 0)
                sims[rows, block[rows]] = -np.inf
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            rows = np.arange(len(sims))[:, None]
            blocks.append(top[rows, np.argsort(-sims[rows, top], axis=1)])
        return cls(np.concatenate(blocks), relevant)

    def recall_at(self, k: int) -> float:
        """Mean fraction of each query's relevant documents that are in its top k."""
        return float(self._recall_per_query(k).mean())

    def mean_reciprocal_rank(self) -> float:
        """Mean of 1/rank of the first relevant document (0 when none is retrieved)."""
        return float(self._reciprocal_ranks().mean())

    def ndcg_at(self, k: int) -> float:
        """Mean normalised discounted cumulative gain of the top k, with the relevance grade as the gain."""
        return float(self._ndcg_per_query(k).mean())

    def quality(self, seed: int, resamples: int = BOOTSTRAP_RESAMPLES) -> QualityMetrics:
        """All headline quality metrics and 95% confidence intervals, using `seed` for the bootstrap."""
        ndcg = self._ndcg_per_query(10)
        recall_at_10 = self._recall_per_query(10)
        reciprocal_ranks = self._reciprocal_ranks()
        return QualityMetrics(
            ndcg_at_10=float(ndcg.mean()),
            ndcg_at_10_ci95=bootstrap_ci95(ndcg, seed, resamples),
            recall_at_1=float(self._recall_per_query(1).mean()),
            recall_at_5=float(self._recall_per_query(5).mean()),
            recall_at_10=float(recall_at_10.mean()),
            recall_at_10_ci95=bootstrap_ci95(recall_at_10, seed, resamples),
            mrr_at_10=float(reciprocal_ranks.mean()),
            mrr_at_10_ci95=bootstrap_ci95(reciprocal_ranks, seed, resamples),
        )

    def top_k_overlap(self, other: Ranking) -> float:
        """Mean fraction of this ranking's documents that the other ranking also retrieved, per query."""
        return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(self.indices, other.indices)]))

    def _recall_per_query(self, k: int) -> np.ndarray:
        return (self._gains[:, :k] > 0).sum(axis=1) / self._num_relevant

    def _reciprocal_ranks(self) -> np.ndarray:
        hits = self._gains > 0
        found = hits.any(axis=1)
        return np.where(found, 1.0 / (hits.argmax(axis=1) + 1), 0.0)

    def _ndcg_per_query(self, k: int) -> np.ndarray:
        discount = 1.0 / np.log2(np.arange(2, k + 2))
        gains = self._gains[:, :k]
        dcg = (gains * discount[:gains.shape[1]]).sum(axis=1)
        idcg = np.array([np.dot(ideal[:k], discount[:len(ideal[:k])]) for ideal in self._ideal_gains])
        return dcg / idcg


@dataclass(frozen=True)
class QualityMetrics:
    """Headline retrieval quality: the mean over queries and the half-width of its 95% interval."""

    ndcg_at_10: float
    ndcg_at_10_ci95: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    recall_at_10_ci95: float
    mrr_at_10: float
    mrr_at_10_ci95: float


def bootstrap_ci95(samples: np.ndarray, seed: int, resamples: int = BOOTSTRAP_RESAMPLES) -> float:
    """Half-width of a 95% percentile bootstrap confidence interval of the mean of `samples`.

    Each resample draws as many queries as the sample has, with replacement. With fewer than two
    queries the interval collapses to zero."""
    if len(samples) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, BOOTSTRAP_CHUNK):
        end = min(start + BOOTSTRAP_CHUNK, resamples)
        indices = rng.integers(0, len(samples), size=(end - start, len(samples)))
        means[start:end] = samples[indices].mean(axis=1)
    low, high = np.percentile(means, [CI_LOW, CI_HIGH])
    return float((high - low) / 2)


@dataclass(frozen=True)
class Reference:
    """The fp32 document embeddings and ranking that the other precisions are compared against."""

    doc_embeddings: np.ndarray
    ranking: Ranking


@dataclass(frozen=True)
class Fidelity:
    cos_mean: float
    cos_min: float
    top10_overlap: float


def fidelity(doc_embeddings: np.ndarray, ranking: Ranking, reference: Reference) -> Fidelity:
    """How closely a variant's embeddings and ranking match the reference."""
    cos = np.sum(doc_embeddings * reference.doc_embeddings, axis=1)
    return Fidelity(float(cos.mean()), float(cos.min()), ranking.top_k_overlap(reference.ranking))
