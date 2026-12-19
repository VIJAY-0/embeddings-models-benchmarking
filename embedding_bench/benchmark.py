"""Running the benchmark: timing, and evaluating every model at every precision."""

from __future__ import annotations

import gc
import statistics
import time
from typing import TYPE_CHECKING, Callable, Protocol

import numpy as np

from .config import REFERENCE_PRECISION, Config
from .data import EvaluationSet
from .metrics import Ranking, Reference, fidelity
from .results import Result, add_ratios

if TYPE_CHECKING:
    from .model import EmbeddingModel

THROUGHPUT_WARMUP_DOCS = 32
LATENCY_WARMUP_QUERIES = 5
Clock = Callable[[], float]


class Encoder(Protocol):
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_documents(self, texts: list[str]) -> np.ndarray: ...


def throughput(model: Encoder, docs: list[str], repeats: int, clock: Clock = time.perf_counter) -> tuple[float, np.ndarray]:
    """Median documents per second over `repeats` full encodes, and the embeddings of the last one."""
    model.encode_documents(docs[:THROUGHPUT_WARMUP_DOCS])  # warm-up, not timed
    durations = []
    for _ in range(repeats):
        start = clock()
        embeddings = model.encode_documents(docs)
        durations.append(clock() - start)
    return len(docs) / statistics.median(durations), embeddings


def latency_ms(model: Encoder, queries: list[str], sample_size: int, clock: Clock = time.perf_counter) -> float:
    """Median milliseconds to encode one query at a time, over the first `sample_size` queries."""
    sample = queries[:sample_size]
    model.encode_queries(sample[:LATENCY_WARMUP_QUERIES])  # warm-up, not timed
    durations = []
    for query in sample:
        start = clock()
        model.encode_queries([query])
        durations.append(clock() - start)
    return statistics.median(durations) * 1000


def measure(model: Encoder, result: Result, evaluation: EvaluationSet, config: Config,
            reference: Reference | None) -> Reference:
    """Fill `result` with speed, retrieval quality and fidelity to `reference` (the fp32 variant is its own
    reference). Returns this variant's embeddings and ranking, which become the reference for fp32."""
    result.docs_per_sec, doc_emb = throughput(model, evaluation.documents, config.repeats)
    result.latency_ms = latency_ms(model, evaluation.queries, config.latency_queries)
    result.dim = int(doc_emb.shape[1])

    ranking = Ranking.from_embeddings(model.encode_queries(evaluation.queries), doc_emb)
    result.recall_at_1, result.recall_at_5, result.recall_at_10 = (ranking.recall_at(k) for k in (1, 5, 10))
    result.mrr_at_10 = ranking.mean_reciprocal_rank()

    own = Reference(doc_emb, ranking)
    baseline = own if result.precision == REFERENCE_PRECISION else reference
    if baseline is not None:
        f = fidelity(doc_emb, ranking, baseline)
        result.cos_mean_vs_fp32, result.cos_min_vs_fp32, result.top10_overlap_vs_fp32 = f.cos_mean, f.cos_min, f.top10_overlap
    return own


def run_benchmark(config: Config, evaluation: EvaluationSet,
                  on_result: Callable[[list[Result]], None] | None = None) -> list[Result]:
    """Evaluate every model at every precision. A failing variant records its error and the run continues.

    `on_result` gets the results so far after each variant (used to save partial results, so a crash
    late in a long run keeps the finished rows).
    """
    from .device import free_memory
    from .model import EmbeddingModel

    results: list[Result] = []
    for model_name in config.models:
        reference: Reference | None = None  # the fp32 reference is per model
        for precision in config.run_precisions:
            print(f"\n== {model_name} [{precision}] ==", flush=True)
            result = Result(model_name, precision, config.device)
            model: EmbeddingModel | None = None
            try:
                model = EmbeddingModel.load(model_name, precision, config)
                result.size_mb = model.size_mb()
                own = measure(model, result, evaluation, config, reference)
                if precision == REFERENCE_PRECISION:
                    reference = own
            except Exception as exc:  # deliberate catch-all: record it and continue with the next variant
                result.error = f"{type(exc).__name__}: {exc}"
                print(f"  FAILED: {result.error}")
            finally:
                del model
                gc.collect()
                free_memory(config.device)
            results.append(result)
            add_ratios(results)
            if on_result is not None:
                on_result(results)
    return results
