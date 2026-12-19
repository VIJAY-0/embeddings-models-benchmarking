"""Retrieval quality, and fidelity to the fp32 reference.

Quality follows the BEIR / MTEB definitions (as computed by trec_eval), so numbers are comparable in kind:
nDCG@10 with the relevance grade as the gain, recall@k as the fraction of a query's relevant documents
found in its top k, and MRR@10. With one relevant document per query, recall@k is the hit rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

Relevance = Sequence[Mapping[int, int]]  # per query: {document index: grade >= 1}
SIMILARITY_BLOCK = 50_000_000  # query x document scores computed at once (200 MB of float32)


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
        return float(((self._gains[:, :k] > 0).sum(axis=1) / self._num_relevant).mean())

    def mean_reciprocal_rank(self) -> float:
        """Mean of 1/rank of the first relevant document (0 when none is retrieved)."""
        hits = self._gains > 0
        found = hits.any(axis=1)
        return float(np.where(found, 1.0 / (hits.argmax(axis=1) + 1), 0.0).mean())

    def ndcg_at(self, k: int) -> float:
        """Mean normalised discounted cumulative gain of the top k, with the relevance grade as the gain."""
        discount = 1.0 / np.log2(np.arange(2, k + 2))
        gains = self._gains[:, :k]
        dcg = (gains * discount[:gains.shape[1]]).sum(axis=1)
        idcg = np.array([np.dot(ideal[:k], discount[:len(ideal[:k])]) for ideal in self._ideal_gains])
        return float((dcg / idcg).mean())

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
