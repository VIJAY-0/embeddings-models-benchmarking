"""Timing benchmarks: document throughput, query latency percentiles and concurrent serving load.

Every benchmark is a class taking its settings once and measuring a model. All report rates or latencies
derived from wall-clock durations; the clock can be replaced in tests.
"""

from __future__ import annotations

import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

THROUGHPUT_WARMUP_DOCS = 32
QUERY_WARMUP = 5
Clock = Callable[[], float]


class Encoder(Protocol):
    """What the timing benchmarks need from a model."""

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_documents(self, texts: list[str]) -> np.ndarray: ...
    def count_tokens(self, texts: list[str]) -> int: ...


@dataclass(frozen=True)
class ThroughputResult:
    """Document encoding speed and the embeddings of the last timed repeat."""

    docs_per_sec: float
    docs_per_sec_std: float | None  # standard deviation over the repeats; None with a single repeat
    tokens_per_sec: float | None  # None when the documents hold no tokens
    embeddings: np.ndarray


@dataclass(frozen=True)
class LatencySummary:
    """Distribution of query latencies in milliseconds."""

    p50_ms: float
    p95_ms: float
    samples: int

    @classmethod
    def from_durations(cls, durations_s: Sequence[float]) -> LatencySummary:
        milliseconds = np.asarray(durations_s, dtype=float) * 1000.0
        return cls(p50_ms=float(np.percentile(milliseconds, 50)),
                   p95_ms=float(np.percentile(milliseconds, 95)),
                   samples=len(milliseconds))


@dataclass(frozen=True)
class ServingResult:
    """Queries per second and per-request latency when several clients query the model at once."""

    concurrency: int  # clients that actually ran (capped at the number of requests)
    qps: float
    latency: LatencySummary


class DocumentThroughput:
    """Times full encodes of a document sample `repeats` times; reports the median rate and its spread."""

    def __init__(self, repeats: int, warmup_docs: int = THROUGHPUT_WARMUP_DOCS,
                 clock: Clock = time.perf_counter) -> None:
        self._repeats = repeats
        self._warmup_docs = warmup_docs
        self._clock = clock

    def measure(self, model: Encoder, docs: Sequence[str]) -> ThroughputResult:
        docs = list(docs)
        model.encode_documents(docs[:self._warmup_docs])  # warm-up, not timed
        durations: list[float] = []
        embeddings: np.ndarray | None = None
        for _ in range(self._repeats):
            start = self._clock()
            embeddings = model.encode_documents(docs)
            durations.append(max(self._clock() - start, 1e-9))
        median = statistics.median(durations)
        rates = [len(docs) / duration for duration in durations]
        tokens = model.count_tokens(docs)
        return ThroughputResult(
            docs_per_sec=len(docs) / median,
            docs_per_sec_std=statistics.stdev(rates) if len(rates) > 1 else None,
            tokens_per_sec=tokens / median if tokens else None,
            embeddings=embeddings,
        )


class SingleQueryLatency:
    """Latency of encoding one query at a time, summarized as p50 and p95 over a sample of queries."""

    def __init__(self, sample_size: int, warmup_queries: int = QUERY_WARMUP,
                 clock: Clock = time.perf_counter) -> None:
        self._sample_size = sample_size
        self._warmup_queries = warmup_queries
        self._clock = clock

    def measure(self, model: Encoder, queries: Sequence[str]) -> LatencySummary:
        sample = list(queries[:self._sample_size])
        warmup = sample[:self._warmup_queries]
        if warmup:
            model.encode_queries(warmup)  # warm-up, not timed
        durations = []
        for query in sample:
            start = self._clock()
            model.encode_queries([query])
            durations.append(self._clock() - start)
        return LatencySummary.from_durations(durations)


class ConcurrentServing:
    """Loads the model with `concurrency` clients each sending one query at a time (closed loop).

    Reports the achieved queries per second over the whole load test and the per-request latency
    distribution. `concurrency` is capped at the number of requests, since idle clients measure nothing.
    """

    def __init__(self, concurrency: int, requests: int, warmup_queries: int = QUERY_WARMUP,
                 clock: Clock = time.perf_counter) -> None:
        self._concurrency = concurrency
        self._requests = requests
        self._warmup_queries = warmup_queries
        self._clock = clock

    def measure(self, model: Encoder, queries: Sequence[str]) -> ServingResult:
        sample = list(queries[:self._requests])
        if not sample:
            raise ValueError("at least one query is required")
        warmup = sample[:self._warmup_queries]
        if warmup:
            model.encode_queries(warmup)  # warm-up, not timed
        workers = min(self._concurrency, len(sample))
        batches = [sample[i::workers] for i in range(workers)]  # round-robin, so all clients are busy
        start = self._clock()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            durations = [d for batch in pool.map(lambda texts: self._serve(model, texts), batches) for d in batch]
        wall = max(self._clock() - start, 1e-9)
        return ServingResult(concurrency=workers, qps=len(sample) / wall,
                             latency=LatencySummary.from_durations(durations))

    def _serve(self, model: Encoder, queries: list[str]) -> list[float]:
        durations = []
        for query in queries:
            start = self._clock()
            model.encode_queries([query])
            durations.append(self._clock() - start)
        return durations
