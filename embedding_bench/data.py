"""Evaluation data: where (query, document) pairs come from and how they are validated."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .config import DEFAULT_DATASET, BenchmarkConfig

Pair = tuple[str, str]


@dataclass(frozen=True)
class EvaluationSet:
    """Aligned queries and documents. documents[i] is the relevant document for queries[i]."""

    queries: list[str]
    documents: list[str]

    def __post_init__(self) -> None:
        if len(self.queries) != len(self.documents):
            raise ValueError(
                f"queries and documents must align: {len(self.queries)} != {len(self.documents)}"
            )
        if not self.queries:
            raise ValueError("evaluation set is empty")

    def __len__(self) -> int:
        return len(self.queries)

    @classmethod
    def from_pairs(cls, pairs: Sequence[Pair]) -> EvaluationSet:
        return cls(
            queries=[query for query, _ in pairs],
            documents=[document for _, document in pairs],
        )


class DataSource(ABC):
    """A place that yields (query, document) pairs."""

    @abstractmethod
    def read_pairs(self, limit: int) -> list[Pair]:
        """Return at most `limit` pairs."""

    def load(self, num_pairs: int) -> EvaluationSet:
        return EvaluationSet.from_pairs(self.read_pairs(num_pairs)[:num_pairs])


class JsonlDataSource(DataSource):
    """One JSON object per line with 'query' and 'document' keys."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def read_pairs(self, limit: int) -> list[Pair]:
        pairs: list[Pair] = []
        # utf-8-sig tolerates a byte-order mark, which Windows tools often add.
        with self._path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                try:
                    pairs.append((record["query"], record["document"]))
                except KeyError as missing:
                    raise ValueError(f"{self._path}:{line_no}: missing key {missing}") from None
                if len(pairs) >= limit:
                    break
        return pairs


class NaturalQuestionsDataSource(DataSource):
    """Deterministic random sample of the sentence-transformers Natural Questions dataset."""

    def __init__(self, seed: int, dataset_name: str = DEFAULT_DATASET) -> None:
        self._seed = seed
        self._dataset_name = dataset_name

    def read_pairs(self, limit: int) -> list[Pair]:
        from datasets import load_dataset  # heavy import, needed only for this source

        ds = load_dataset(self._dataset_name, split="train")
        ds = ds.shuffle(seed=self._seed).select(range(min(limit, len(ds))))
        return list(zip(ds["query"], ds["answer"]))


def data_source_for(config: BenchmarkConfig) -> DataSource:
    """Pick the source the configuration asks for: a user JSONL file, or the default dataset."""
    if config.data is not None:
        return JsonlDataSource(config.data)
    return NaturalQuestionsDataSource(config.seed)
