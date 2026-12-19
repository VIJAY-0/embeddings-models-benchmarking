"""Evaluation data: aligned (query, document) pairs from a JSONL file or the Natural Questions dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import Config

NATURAL_QUESTIONS = "sentence-transformers/natural-questions"


@dataclass(frozen=True)
class EvaluationSet:
    """documents[i] is the relevant document for queries[i]; the other documents are distractors."""

    queries: list[str]
    documents: list[str]

    def __post_init__(self) -> None:
        if len(self.queries) != len(self.documents):
            raise ValueError(f"queries and documents must align: {len(self.queries)} != {len(self.documents)}")
        if not self.queries:
            raise ValueError("evaluation set is empty")

    def __len__(self) -> int:
        return len(self.queries)

    @classmethod
    def from_pairs(cls, pairs: list[tuple[str, str]]) -> EvaluationSet:
        return cls(queries=[q for q, _ in pairs], documents=[d for _, d in pairs])


def load_evaluation_set(config: Config) -> EvaluationSet:
    """The pairs the configuration asks for: the user's JSONL file, or a sample of Natural Questions."""
    if config.data is not None:
        pairs = read_jsonl(config.data, config.num_pairs)
    else:
        pairs = read_natural_questions(config.num_pairs, config.seed)
    return EvaluationSet.from_pairs(pairs)


def read_jsonl(path: Path, limit: int) -> list[tuple[str, str]]:
    """At most `limit` pairs from one {"query": ..., "document": ...} object per line."""
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8-sig") as f:  # utf-8-sig tolerates the byte-order mark Windows tools add
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                pairs.append((record["query"], record["document"]))
            except KeyError as missing:
                raise ValueError(f"{path}:{line_no}: missing key {missing}") from None
            if len(pairs) >= limit:
                break
    return pairs


def read_natural_questions(limit: int, seed: int) -> list[tuple[str, str]]:
    """A deterministic random sample of the dataset, downloaded and cached by Hugging Face."""
    from datasets import load_dataset  # heavy import, needed only here

    ds = load_dataset(NATURAL_QUESTIONS, split="train")
    ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
    return list(zip(ds["query"], ds["answer"]))
