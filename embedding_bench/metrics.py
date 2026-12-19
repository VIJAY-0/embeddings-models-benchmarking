"""Retrieval quality, and fidelity to the fp32 reference. Query i's relevant document is document i."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class Ranking:
    """For each query, the indices of its most similar documents, best first."""

    def __init__(self, indices: np.ndarray) -> None:
        self.indices = indices
        self._hits = indices == np.arange(len(indices))[:, None]  # where the relevant document was retrieved

    @classmethod
    def from_embeddings(cls, query_emb: np.ndarray, doc_emb: np.ndarray, k: int = 10) -> Ranking:
        """Rank documents by cosine similarity (embeddings are normalised). k is clamped to the document count."""
        k = min(k, doc_emb.shape[0])
        sims = query_emb @ doc_emb.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        rows = np.arange(len(query_emb))[:, None]
        return cls(top[rows, np.argsort(-sims[rows, top], axis=1)])

    def recall_at(self, k: int) -> float:
        """Fraction of queries whose relevant document is in the top k."""
        return float(self._hits[:, :k].any(axis=1).mean())

    def mean_reciprocal_rank(self) -> float:
        """Mean of 1/rank of the relevant document (0 when it is not retrieved)."""
        found = self._hits.any(axis=1)
        return float(np.where(found, 1.0 / (self._hits.argmax(axis=1) + 1), 0.0).mean())

    def top_k_overlap(self, other: Ranking) -> float:
        """Mean fraction of this ranking's documents that the other ranking also retrieved, per query."""
        return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(self.indices, other.indices)]))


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
