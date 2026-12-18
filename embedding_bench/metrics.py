"""Retrieval quality and fidelity to the fp32 reference, as small value-holding classes.

Convention: query i's relevant document is document i.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_TOP_K = 10


class Ranking:
    """For each query, the indices of its most similar documents, best first."""

    def __init__(self, indices: np.ndarray) -> None:
        self._indices = indices
        gold = np.arange(len(indices))[:, None]
        self._hits = indices == gold  # True where the relevant document was retrieved

    @classmethod
    def from_embeddings(
        cls,
        query_emb: np.ndarray,
        doc_emb: np.ndarray,
        k: int = DEFAULT_TOP_K,
    ) -> Ranking:
        """Rank documents by cosine similarity. k is clamped to the number of documents."""
        k = min(k, doc_emb.shape[0])
        sims = query_emb @ doc_emb.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        rows = np.arange(len(query_emb))[:, None]
        order = np.argsort(-sims[rows, top], axis=1)
        return cls(top[rows, order])

    @property
    def indices(self) -> np.ndarray:
        return self._indices

    def recall_at(self, k: int) -> float:
        """Fraction of queries whose relevant document appears in the top k."""
        return float(self._hits[:, :k].any(axis=1).mean())

    def mean_reciprocal_rank(self) -> float:
        """Mean of 1/rank of the relevant document (0 when it is not retrieved)."""
        found = self._hits.any(axis=1)
        first_hit = self._hits.argmax(axis=1)
        reciprocal = np.where(found, 1.0 / (first_hit + 1), 0.0)
        return float(reciprocal.mean())

    def top_k_overlap(self, other: Ranking) -> float:
        """Mean fraction of this ranking's documents that also appear in the other, per query."""
        overlaps = [
            len(set(mine) & set(theirs)) / len(mine)
            for mine, theirs in zip(self._indices, other._indices)
        ]
        return float(np.mean(overlaps))


@dataclass(frozen=True)
class Reference:
    """The fp32 document embeddings and ranking that other precisions are compared against."""

    doc_embeddings: np.ndarray
    ranking: Ranking


@dataclass(frozen=True)
class Fidelity:
    cos_mean: float
    cos_min: float
    top10_overlap: float


class FidelityComparator:
    """Measures how closely a variant's output matches the reference."""

    def __init__(self, reference: Reference) -> None:
        self._reference = reference

    def compare(self, doc_embeddings: np.ndarray, ranking: Ranking) -> Fidelity:
        cos = np.sum(doc_embeddings * self._reference.doc_embeddings, axis=1)
        return Fidelity(
            cos_mean=float(cos.mean()),
            cos_min=float(cos.min()),
            top10_overlap=ranking.top_k_overlap(self._reference.ranking),
        )
