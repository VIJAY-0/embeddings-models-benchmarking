"""Running the benchmark: one variant at a time, and the full models x precisions loop."""

from __future__ import annotations

import gc

import numpy as np

from .config import REFERENCE_PRECISION, BenchmarkConfig
from .data import EvaluationSet
from .metrics import FidelityComparator, Ranking, Reference
from .models import EmbeddingModel
from .precision import get_precision
from .results import RelativeRatios, ResultRow
from .timing import EncodingBenchmark


class VariantEvaluator:
    """Measures one model at one precision and compares it to the fp32 reference."""

    def __init__(self, config: BenchmarkConfig, evaluation: EvaluationSet) -> None:
        self._config = config
        self._evaluation = evaluation

    def evaluate(
        self,
        model_name: str,
        precision_name: str,
        reference: Reference | None,
    ) -> tuple[ResultRow, Reference | None]:
        """Return the result row and the reference, which the fp32 variant establishes.

        A failure is recorded in the row's `error` field so one bad variant does not abort the run.
        """
        row = ResultRow(model=model_name, precision=precision_name)
        model: EmbeddingModel | None = None
        try:
            model = EmbeddingModel.load(model_name, get_precision(precision_name), self._config)
            row.size_mb = model.size_mb()
            doc_emb = self._measure_speed(model, row)
            ranking = self._measure_retrieval(model, doc_emb, row)

            if precision_name == REFERENCE_PRECISION:
                reference = Reference(doc_embeddings=doc_emb, ranking=ranking)
            if reference is not None:
                self._measure_fidelity(reference, doc_emb, ranking, row)
        except Exception as exc:  # deliberate catch-all: record it and continue with the next variant
            row.error = f"{type(exc).__name__}: {exc}"
            print(f"  FAILED: {row.error}")
        finally:
            del model
            gc.collect()

        return row, reference

    def _measure_speed(self, model: EmbeddingModel, row: ResultRow) -> np.ndarray:
        """Record throughput, latency and dimension. Returns the document embeddings."""
        bench = EncodingBenchmark(model)
        row.docs_per_sec, doc_emb = bench.throughput(self._evaluation.documents, self._config.repeats)
        row.latency_ms = bench.latency_ms(self._evaluation.queries, self._config.latency_queries)
        row.dim = int(doc_emb.shape[1])
        return doc_emb

    def _measure_retrieval(self, model: EmbeddingModel, doc_emb: np.ndarray, row: ResultRow) -> Ranking:
        ranking = Ranking.from_embeddings(model.encode(self._evaluation.queries), doc_emb)
        row.recall_at_1 = ranking.recall_at(1)
        row.recall_at_5 = ranking.recall_at(5)
        row.recall_at_10 = ranking.recall_at(10)
        row.mrr_at_10 = ranking.mean_reciprocal_rank()
        return ranking

    def _measure_fidelity(
        self,
        reference: Reference,
        doc_emb: np.ndarray,
        ranking: Ranking,
        row: ResultRow,
    ) -> None:
        fidelity = FidelityComparator(reference).compare(doc_emb, ranking)
        row.cos_mean_vs_fp32 = fidelity.cos_mean
        row.cos_min_vs_fp32 = fidelity.cos_min
        row.top10_overlap_vs_fp32 = fidelity.top10_overlap


class BenchmarkRunner:
    """Runs every configured model at every precision, carrying the fp32 reference across them."""

    def __init__(self, config: BenchmarkConfig, evaluation: EvaluationSet, evaluator: VariantEvaluator | None = None) -> None:
        self._config = config
        self._evaluator = evaluator or VariantEvaluator(config, evaluation)

    def run(self) -> list[ResultRow]:
        rows: list[ResultRow] = []
        for model_name in self._config.models:
            reference: Reference | None = None  # the fp32 reference is per model
            for precision_name in self._config.run_precisions:
                print(f"\n== {model_name} [{precision_name}] ==", flush=True)
                row, reference = self._evaluator.evaluate(model_name, precision_name, reference)
                rows.append(row)

        RelativeRatios().apply(rows)
        return rows
