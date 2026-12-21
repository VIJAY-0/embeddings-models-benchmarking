"""Running the benchmark: measuring speed, serving, memory, quality and fidelity on every dataset."""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from ..config import REFERENCE_PRECISION, Config
from ..data.evaluation_sets import EvaluationSet
from ..measurement.cost import add_costs
from ..measurement.metrics import QualityMetrics, Ranking, Reference, fidelity
from ..measurement.timing import (ConcurrentServing, DocumentThroughput, Encoder, LatencySummary, ServingResult,
                     SingleQueryLatency, ThroughputResult)
from .log import duration, log
from .results import Result, add_ratios

if TYPE_CHECKING:
    from .checkpoint import ReferenceStore
    from ..models.embedding_model import EmbeddingModel

PROGRESS_CHUNK = 256  # texts encoded per call when progress is logged
PROGRESS_SECONDS = 30  # at most one progress line this often
Clock = Callable[[], float]


def encode_with_progress(encode: Callable[[list[str]], np.ndarray], texts: list[str], label: str,
                         clock: Clock = time.perf_counter) -> np.ndarray:
    """`encode(texts)` in chunks, logging progress, rate and time left about every PROGRESS_SECONDS.

    The texts are encoded longest first, as sentence-transformers does within one call, so each batch holds
    texts of similar length and little padding is computed; the embeddings come back in the given order.
    Time left is estimated from the characters still to encode, as later (shorter) texts go faster."""
    if len(texts) <= PROGRESS_CHUNK:
        return encode(texts)
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    in_order = [texts[i] for i in order]
    total_chars, done_chars = sum(map(len, texts)), 0
    parts, start = [], clock()
    last_report = start
    for begin in range(0, len(in_order), PROGRESS_CHUNK):
        chunk = in_order[begin:begin + PROGRESS_CHUNK]
        parts.append(encode(chunk))
        done, done_chars, now = begin + len(chunk), done_chars + sum(map(len, chunk)), clock()
        if now - last_report >= PROGRESS_SECONDS or done == len(texts):
            elapsed = max(now - start, 1e-9)
            left = (f", {duration((total_chars - done_chars) * elapsed / max(done_chars, 1))} left"
                    if done < len(texts) else "")
            log(f"    {label}: {done:,}/{len(texts):,} ({done / elapsed:.1f}/s{left})")
            last_report = now
    sorted_emb = np.concatenate(parts)
    embeddings = np.empty_like(sorted_emb)
    embeddings[order] = sorted_emb
    return embeddings


def measure(model: Encoder, result: Result, evaluation: EvaluationSet, config: Config,
            reference: Reference | None) -> Reference:
    """Fill `result` with speed, serving, retrieval quality and fidelity to `reference` (the fp32 variant is
    its own reference). Returns this variant's embeddings and ranking, which become the reference for fp32.

    Speed is timed on the first `timing_docs` documents (a random sample, as the corpus is shuffled), so
    it costs the same for every dataset; quality is measured on the whole corpus. The timed documents'
    embeddings are kept, so only the rest of the corpus is encoded again."""
    sample, rest = evaluation.documents[:config.timing_docs], evaluation.documents[config.timing_docs:]
    log(f"    timing: {len(sample):,} documents x {config.repeats}, "
        f"{min(len(evaluation.queries), config.latency_queries)} queries per serving test ...")
    throughput = DocumentThroughput(config.repeats).measure(model, sample)
    latency = SingleQueryLatency(config.latency_queries).measure(model, evaluation.queries)
    serving = ConcurrentServing(config.concurrency, config.latency_queries).measure(model, evaluation.queries)
    _apply_timing(result, throughput, latency, serving)
    log(f"    {_speed_text(result)}")
    doc_emb = throughput.embeddings
    if rest:
        doc_emb = np.concatenate([throughput.embeddings,
                                  encode_with_progress(model.encode_documents, rest, "other documents")])
    result.dim = int(doc_emb.shape[1])

    query_emb = encode_with_progress(model.encode_queries, evaluation.queries, "queries")
    ranking = Ranking.from_embeddings(query_emb, doc_emb, evaluation.relevant, excluded=evaluation.excluded)
    _apply_quality(result, ranking.quality(seed=config.seed))

    own = Reference(doc_emb, ranking)
    baseline = own if result.precision == REFERENCE_PRECISION else reference
    if baseline is not None:
        f = fidelity(doc_emb, ranking, baseline)
        result.cos_mean_vs_fp32, result.cos_min_vs_fp32, result.top10_overlap_vs_fp32 = f.cos_mean, f.cos_min, f.top10_overlap
    return own


def _apply_timing(result: Result, throughput: ThroughputResult, latency: LatencySummary,
                  serving: ServingResult) -> None:
    result.docs_per_sec = throughput.docs_per_sec
    result.docs_per_sec_std = throughput.docs_per_sec_std
    result.tokens_per_sec = throughput.tokens_per_sec
    result.latency_p50_ms = latency.p50_ms
    result.latency_p95_ms = latency.p95_ms
    result.qps = serving.qps
    result.concurrency = serving.concurrency


def _apply_quality(result: Result, quality: QualityMetrics) -> None:
    result.ndcg_at_10 = quality.ndcg_at_10
    result.ndcg_at_10_ci95 = quality.ndcg_at_10_ci95
    result.recall_at_1 = quality.recall_at_1
    result.recall_at_5 = quality.recall_at_5
    result.recall_at_10 = quality.recall_at_10
    result.recall_at_10_ci95 = quality.recall_at_10_ci95
    result.mrr_at_10 = quality.mrr_at_10
    result.mrr_at_10_ci95 = quality.mrr_at_10_ci95


def _speed_text(result: Result) -> str:
    tokens = f", {result.tokens_per_sec:,.0f} tokens/s" if result.tokens_per_sec is not None else ""
    return (f"{result.docs_per_sec:.1f} docs/s{tokens}, latency {result.latency_p50_ms:.1f} ms p50 / "
            f"{result.latency_p95_ms:.1f} ms p95, {result.qps:.1f} qps at {result.concurrency} concurrent queries")


def run_benchmark(config: Config, evaluations: Sequence[EvaluationSet],
                  on_result: Callable[[list[Result]], None] | None = None, finished: Sequence[Result] = (),
                  references: ReferenceStore | None = None) -> list[Result]:
    """Evaluate every model at every precision on every dataset, one result row each. Each variant is loaded
    once for all datasets. A failure is recorded in its rows and the run continues.

    `on_result` gets the results so far after each row (used to save them, so a crash late in a long run
    keeps the finished rows). `finished` are rows of an earlier session of this run: they are kept and not
    measured again. `references` keeps the fp32 references on disk, so a later session can still compare
    with them; a model's are deleted once all its rows have succeeded. A failed save is logged and tried
    again after the next row, so a locked or briefly unavailable results file does not stop the run.
    """
    from ..system.device import free_memory, peak_memory_mb, reset_peak_memory
    from ..models.embedding_model import EmbeddingModel

    order = {key: i for i, key in enumerate((m, p, e.name) for m in config.models for p in config.run_precisions
                                            for e in evaluations)}
    results = [r for r in finished if r.key in order]
    done = {r.key for r in results}
    total, started = len(order), time.monotonic()
    if done:
        log(f"Continuing the run: {len(done)} of {total} rows already done")

    def record(result: Result, seconds: float | None = None) -> None:
        results.append(result)
        results.sort(key=lambda r: order[r.key])
        add_ratios(results)
        add_costs(results, config.hourly_cost)
        if on_result is not None:
            try:
                on_result(results)
            except OSError as exc:  # e.g. the CSV open in Excel, or a Drive hiccup: not worth hours of work
                log(f"  WARNING: could not save the results ({type(exc).__name__}: {exc}); "
                    "trying again after the next row")
        took = f" in {duration(seconds)}" if seconds is not None else ""
        log(f"  [{len(results)}/{total} rows done{took}, {duration(time.monotonic() - started)} elapsed]")

    for model_name in config.models:
        in_memory: dict[str, Reference] = {}  # per dataset: the fp32 reference of this model
        for precision in config.run_precisions:
            pending = [e for e in evaluations if (model_name, precision, e.name) not in done]
            if not pending:
                continue
            log(f"== {model_name} [{precision}]: loading ({len(pending)} dataset(s) to measure) ...")
            model: EmbeddingModel | None = None
            load_start = time.monotonic()
            try:
                model = EmbeddingModel.load(model_name, precision, config)
                size_mb = model.size_mb()
            except Exception as exc:  # deliberate catch-all: record it and continue with the next variant
                error = f"{type(exc).__name__}: {exc}"
                log(f"  FAILED to load: {error}")
                for evaluation in pending:
                    record(Result(model_name, precision, evaluation.name, config.device, error=error))
            else:
                log(f"  loaded in {duration(time.monotonic() - load_start)}, {size_mb:,.0f} MB")
                for evaluation in pending:
                    log(f"  {evaluation.name} ({len(evaluation):,} queries, {len(evaluation.documents):,} documents)")
                    result = Result(model_name, precision, evaluation.name, config.device, size_mb=size_mb)
                    row_start = time.monotonic()
                    try:
                        reference = in_memory.get(evaluation.name)
                        if reference is None and precision != REFERENCE_PRECISION and references is not None:
                            reference = references.load(model_name, evaluation)
                        reset_peak_memory(config.device)
                        own = measure(model, result, evaluation, config, reference)
                        result.peak_vram_mb = peak_memory_mb(config.device)
                        if precision == REFERENCE_PRECISION:
                            in_memory[evaluation.name] = own
                            if references is not None:
                                references.save(model_name, evaluation, own)
                        fid = (f", top-10 overlap with fp32 {result.top10_overlap_vs_fp32:.4f}"
                               if precision != REFERENCE_PRECISION and result.top10_overlap_vs_fp32 is not None else "")
                        log(f"  {evaluation.name}: nDCG@10 {result.ndcg_at_10:.4f} "
                            f"+/- {result.ndcg_at_10_ci95:.4f} (95% CI), recall@10 {result.recall_at_10:.4f}{fid}")
                    except Exception as exc:  # e.g. out of GPU memory on long documents; try the next dataset
                        result.error = f"{type(exc).__name__}: {exc}"
                        log(f"  {evaluation.name}: FAILED: {result.error}")
                        free_memory(config.device)
                    record(result, time.monotonic() - row_start)
            finally:
                del model
                gc.collect()
                free_memory(config.device)
        if references is not None:
            if any(r.error is not None for r in results if r.model == model_name):
                log(f"  keeping {model_name}'s fp32 references, so its failed rows still get fidelity columns "
                    "when --resume runs them again")
            else:
                references.drop(model_name)
    return results
