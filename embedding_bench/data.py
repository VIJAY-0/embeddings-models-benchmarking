"""Evaluation data: queries, a corpus, and which documents are relevant to each query.

Sources: the published retrieval benchmarks in dataset_catalog.py (BEIR collections with graded qrels, and
Natural Questions as question-answer pairs), and your own JSONL file of pairs.

Large collections are sampled so a run stays tractable: up to `max_queries` judged queries (a seeded random
sample), and a corpus of every document relevant to them plus random distractors up to `max_docs`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .config import Config
from .dataset_catalog import DatasetSpec, find_dataset
from .runlog import log


@dataclass(frozen=True)
class EvaluationSet:
    """relevant[i] maps the index of each document relevant to queries[i] to its grade (>= 1); every other
    document is not relevant. excluded[i] is a document never retrieved for queries[i] (the query's own
    text, in corpora that contain it), or -1. An empty `excluded` excludes nothing."""

    name: str
    queries: list[str]
    documents: list[str]
    relevant: list[dict[int, int]]
    excluded: list[int] = field(default_factory=list)
    source: str = ""  # where the data came from, recorded with the results
    corpus_size: int | None = None  # documents in the full corpus, before sampling

    def __post_init__(self) -> None:
        if not self.queries or not self.documents:
            raise ValueError(f"{self.name}: evaluation set is empty")
        if len(self.relevant) != len(self.queries):
            raise ValueError(f"{self.name}: queries and relevance judgements must align: "
                             f"{len(self.queries)} != {len(self.relevant)}")
        if self.excluded and len(self.excluded) != len(self.queries):
            raise ValueError(f"{self.name}: queries and excluded documents must align")
        for i, judgements in enumerate(self.relevant):
            if not judgements:
                raise ValueError(f"{self.name}: query {i} has no relevant document")
            if not all(0 <= doc < len(self.documents) and grade >= 1 for doc, grade in judgements.items()):
                raise ValueError(f"{self.name}: query {i} has an invalid judgement {judgements}")

    def __len__(self) -> int:
        return len(self.queries)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "source": self.source, "queries": len(self.queries),
                "documents": len(self.documents), "full_corpus_documents": self.corpus_size}

    @classmethod
    def from_pairs(cls, name: str, pairs: Sequence[tuple[str, str]], num_queries: int | None = None,
                   source: str = "", corpus_size: int | None = None) -> EvaluationSet:
        """The first `num_queries` pairs (default: all) give the queries. Every pair's document is in the
        corpus, so the documents of the other pairs are distractors. Identical documents are merged, so a
        document shared by two queries is relevant to both."""
        index: dict[str, int] = {}
        for _, document in pairs:
            index.setdefault(document, len(index))
        queried = pairs[:num_queries]
        return cls(name, queries=[q for q, _ in queried], documents=list(index),
                   relevant=[{index[d]: 1} for _, d in queried], source=source, corpus_size=corpus_size)


def load_evaluation_sets(config: Config) -> list[EvaluationSet]:
    """The datasets the configuration asks for, then the user's own file. Downloads on first use."""
    sets = []
    for key in config.run_datasets:
        spec = find_dataset(key)
        log(f"Loading {key} ({spec.hf_id}, {spec.split}) ...")
        sets.append(load_catalog_set(spec, config))
    if config.data is not None:
        pairs = read_jsonl(config.data, pair_limit(config))
        sets.append(EvaluationSet.from_pairs(config.data.name, pairs, config.max_queries, source=str(config.data)))
    return sets


def load_catalog_set(spec: DatasetSpec, config: Config) -> EvaluationSet:
    source = f"{spec.hf_id}@{spec.revision[:12]}, {spec.split} split"
    if spec.kind == "pairs":
        pairs = read_hf_pairs(spec, pair_limit(config), config.seed)
        return EvaluationSet.from_pairs(spec.key, pairs, config.max_queries, source, corpus_size=spec.corpus)
    return read_beir(spec, config.max_queries, config.max_docs, config.seed, source)


def pair_limit(config: Config) -> int | None:
    """Pairs to read: one per query, and enough for `max_docs` documents in the corpus (None: all)."""
    return None if config.max_docs is None else max(config.max_queries, config.max_docs)


def read_jsonl(path: Path, limit: int | None) -> list[tuple[str, str]]:
    """At most `limit` pairs (None: all) from one {"query": ..., "document": ...} object per line."""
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
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def read_hf_pairs(spec: DatasetSpec, limit: int | None, seed: int) -> list[tuple[str, str]]:
    """A seeded random sample of a (query, answer) dataset, downloaded and cached by Hugging Face."""
    from datasets import load_dataset as hf_load  # heavy import, needed only here

    ds = hf_load(spec.hf_id, split=spec.split, revision=spec.revision).shuffle(seed=seed)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return list(zip(ds["query"], ds["answer"]))


def read_beir(spec: DatasetSpec, max_queries: int, max_docs: int | None, seed: int, source: str) -> EvaluationSet:
    """A sample of a BEIR collection in MTEB's layout: configs 'corpus' (_id, title, text),
    'queries' (_id, text) and 'default' (qrels: query-id, corpus-id, score; one split per qrels file)."""
    from datasets import load_dataset as hf_load  # heavy import, needed only here

    def part(config_name: str, split: str):
        return hf_load(spec.hf_id, config_name, split=split, revision=spec.revision)

    qrels = part("default", spec.split)
    judged = parse_qrels(qrels["query-id"], qrels["corpus-id"], qrels["score"])
    queries = part("queries", "queries")
    query_text = {str(q): text for q, text in zip(queries["_id"], queries["text"]) if str(q) in judged}
    corpus = part("corpus", "corpus")

    def read_documents(positions: list[int]) -> list[str]:
        rows = corpus.select(positions)
        titles = rows["title"] if "title" in rows.column_names else [""] * len(rows)
        return [f"{title or ''} {text or ''}".strip() for title, text in zip(titles, rows["text"])]  # as MTEB

    return sample_retrieval_set(spec.key, query_text, [str(i) for i in corpus["_id"]], read_documents, judged,
                                max_queries, max_docs, seed, exclude_self=spec.exclude_self, source=source)


def parse_qrels(query_ids: Iterable[Any], doc_ids: Iterable[Any], scores: Iterable[float]) -> dict[str, dict[str, int]]:
    """{query id: {document id: grade}} for the positive judgements; a grade of 0 means judged not relevant."""
    judged: dict[str, dict[str, int]] = {}
    for query_id, doc_id, score in zip(query_ids, doc_ids, scores):
        if score > 0:
            judged.setdefault(str(query_id), {})[str(doc_id)] = int(score)
    return judged


def sample_retrieval_set(name: str, query_text: Mapping[str, str], corpus_ids: Sequence[str],
                         read_documents: Callable[[list[int]], list[str]],
                         judged: Mapping[str, Mapping[str, int]], max_queries: int, max_docs: int | None,
                         seed: int, exclude_self: bool = False, source: str = "") -> EvaluationSet:
    """Sample queries and a corpus from a judged collection.

    Queries: a seeded random sample of up to `max_queries` of those that have text and at least one
    relevant document in the corpus; judgements of documents missing from the corpus are dropped.
    Corpus: every document relevant to the sampled queries, plus distractors drawn at random from the rest
    up to `max_docs` in total (None: the whole corpus), shuffled so any prefix is a fair sample.
    `read_documents` returns the texts of the given corpus positions, in that order.
    """
    wanted = {doc for docs in judged.values() for doc in docs} | (set(judged) if exclude_self else set())
    position = {doc: i for i, doc in enumerate(corpus_ids) if doc in wanted}

    candidates: dict[str, dict[str, int]] = {}
    for query in sorted(judged):  # sorted, so the sample does not depend on the order of the qrels file
        docs = {doc: grade for doc, grade in judged[query].items() if doc in position}
        if docs and query in query_text:
            candidates[query] = docs
    if not candidates:
        raise ValueError(f"{name}: no judged query has a relevant document in the corpus")
    rng = np.random.default_rng(seed)
    order = list(candidates)
    picked = [order[i] for i in rng.permutation(len(order))[:max_queries]]

    gold = np.array(sorted({position[doc] for query in picked for doc in candidates[query]}), dtype=np.int64)
    if max_docs is None or max_docs >= len(corpus_ids):
        chosen = rng.permutation(len(corpus_ids))
    else:
        pool = np.ones(len(corpus_ids), dtype=bool)
        pool[gold] = False
        distractors = rng.choice(np.flatnonzero(pool), size=max(0, max_docs - len(gold)), replace=False)
        chosen = rng.permutation(np.concatenate([gold, distractors]))
    chosen_list = [int(i) for i in chosen]
    new_index = {corpus_position: i for i, corpus_position in enumerate(chosen_list)}

    relevant = [{new_index[position[doc]]: grade for doc, grade in candidates[query].items()} for query in picked]
    excluded = [new_index.get(position.get(query, -1), -1) for query in picked] if exclude_self else []
    return EvaluationSet(name, [query_text[q] for q in picked], read_documents(chosen_list), relevant,
                         excluded, source, corpus_size=len(corpus_ids))
