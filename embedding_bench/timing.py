"""Throughput and single-query latency measurement."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:  # avoid importing torch just to type-check
    from .models import EmbeddingModel


class EncodingBenchmark:
    """Times encoding for one model. The clock is injectable so timing logic can be tested."""

    THROUGHPUT_WARMUP_DOCS = 32
    LATENCY_WARMUP_QUERIES = 5

    def __init__(self, model: EmbeddingModel, clock: Callable[[], float] = time.perf_counter) -> None:
        self._model = model
        self._clock = clock

    def throughput(self, docs: list[str], repeats: int) -> tuple[float, np.ndarray]:
        """Median documents per second over `repeats` full encodes.

        Returns the rate and the embeddings from the last timed run.
        """
        self._model.encode(docs[: self.THROUGHPUT_WARMUP_DOCS])  # warm-up, not timed

        durations: list[float] = []
        embeddings: np.ndarray | None = None
        for _ in range(repeats):
            start = self._clock()
            embeddings = self._model.encode(docs)
            durations.append(self._clock() - start)

        return len(docs) / statistics.median(durations), embeddings  # type: ignore[return-value]

    def latency_ms(self, queries: list[str], sample_size: int) -> float:
        """Median milliseconds to encode one query at a time, over the first `sample_size` queries."""
        sample = queries[:sample_size]
        self._model.encode(sample[: self.LATENCY_WARMUP_QUERIES])  # warm-up, not timed

        durations: list[float] = []
        for query in sample:
            start = self._clock()
            self._model.encode([query])
            durations.append(self._clock() - start)

        return statistics.median(durations) * 1000
