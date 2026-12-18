"""The result record for one model x precision, its column layout, and derived ratios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .config import REFERENCE_PRECISION


@dataclass(frozen=True)
class Column:
    """One output column: the attribute on ResultRow, its CSV/JSON name, and its console label."""

    attribute: str
    name: str
    label: str


COLUMNS: tuple[Column, ...] = (
    Column("model", "model", "model"),
    Column("precision", "precision", "precision"),
    Column("dim", "dim", "dim"),
    Column("size_mb", "size_mb", "size_mb"),
    Column("size_ratio", "size_ratio", "size_ratio"),
    Column("docs_per_sec", "docs_per_sec", "docs_per_sec"),
    Column("speedup", "speedup", "speedup"),
    Column("latency_ms", "latency_ms", "latency_ms"),
    Column("recall_at_1", "recall@1", "recall@1"),
    Column("recall_at_5", "recall@5", "recall@5"),
    Column("recall_at_10", "recall@10", "recall@10"),
    Column("mrr_at_10", "mrr@10", "mrr@10"),
    Column("cos_mean_vs_fp32", "cos_mean_vs_fp32", "cos_mean"),
    Column("cos_min_vs_fp32", "cos_min_vs_fp32", "cos_min"),
    Column("top10_overlap_vs_fp32", "top10_overlap_vs_fp32", "top10_ovl"),
    Column("error", "error", "error"),
)


class ResultRow:
    """Measurements for one model at one precision. Fields are None until measured."""

    def __init__(self, model: str, precision: str) -> None:
        self.model = model
        self.precision = precision
        self.dim: int | None = None
        self.size_mb: float | None = None
        self.size_ratio: float | None = None
        self.docs_per_sec: float | None = None
        self.speedup: float | None = None
        self.latency_ms: float | None = None
        self.recall_at_1: float | None = None
        self.recall_at_5: float | None = None
        self.recall_at_10: float | None = None
        self.mrr_at_10: float | None = None
        self.cos_mean_vs_fp32: float | None = None
        self.cos_min_vs_fp32: float | None = None
        self.top10_overlap_vs_fp32: float | None = None
        self.error: str | None = None

    @property
    def is_measured(self) -> bool:
        """True when the size and throughput needed for relative ratios exist."""
        return self.size_mb is not None and self.docs_per_sec is not None

    def as_record(self) -> dict[str, object]:
        """Values keyed by CSV/JSON column name, in column order."""
        return {column.name: getattr(self, column.attribute) for column in COLUMNS}


class RelativeRatios:
    """Fills size_ratio and speedup relative to each model's fp32 row."""

    def apply(self, rows: Sequence[ResultRow]) -> None:
        baselines: dict[str, ResultRow] = {}
        for row in rows:
            if row.precision == REFERENCE_PRECISION and row.is_measured:
                baselines.setdefault(row.model, row)

        for row in rows:
            base = baselines.get(row.model)
            if base is None or not row.is_measured:
                continue
            row.size_ratio = row.size_mb / base.size_mb
            row.speedup = row.docs_per_sec / base.docs_per_sec
