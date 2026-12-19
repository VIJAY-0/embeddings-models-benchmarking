"""One result row per model, precision and dataset; a summary over datasets; writing tables, CSV and JSON.

The fields of `Result` are the output columns, in order. A field's CSV/JSON name and its shorter
console label default to the field name and can be overridden with `column(...)`.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .config import REFERENCE_PRECISION, Config


def column(name: str | None = None, label: str | None = None) -> Any:
    return field(default=None, metadata={"name": name, "label": label})


@dataclass
class Result:
    """Measurements for one model at one precision on one dataset. Fields are None until measured."""

    model: str
    precision: str
    dataset: str
    device: str
    dim: int | None = None
    size_mb: float | None = None
    size_ratio: float | None = None
    docs_per_sec: float | None = None
    speedup: float | None = None
    latency_ms: float | None = None
    ndcg_at_10: float | None = column("ndcg@10")
    recall_at_1: float | None = column("recall@1")
    recall_at_5: float | None = column("recall@5")
    recall_at_10: float | None = column("recall@10")
    mrr_at_10: float | None = column("mrr@10")
    cos_mean_vs_fp32: float | None = column(label="cos_mean")
    cos_min_vs_fp32: float | None = column(label="cos_min")
    top10_overlap_vs_fp32: float | None = column(label="top10_ovl")
    error: str | None = None

    def record(self) -> dict[str, Any]:
        """Values keyed by CSV/JSON column name, in column order."""
        return {f.metadata.get("name") or f.name: getattr(self, f.name) for f in fields(self)}


# Averaged over datasets in the summary: quality, fidelity and the speedup over fp32.
SUMMARY_FIELDS = ("ndcg_at_10", "recall_at_10", "mrr_at_10", "speedup", "cos_mean_vs_fp32", "top10_overlap_vs_fp32")


def add_ratios(results: Sequence[Result]) -> None:
    """Fill size_ratio and speedup relative to the fp32 result of the same model on the same dataset."""
    def measured(r: Result) -> bool:
        return r.size_mb is not None and r.docs_per_sec is not None

    baselines = {(r.model, r.dataset): r for r in reversed(results) if r.precision == REFERENCE_PRECISION and measured(r)}
    for r in results:
        if (base := baselines.get((r.model, r.dataset))) is not None and measured(r):
            r.size_ratio = r.size_mb / base.size_mb
            r.speedup = r.docs_per_sec / base.docs_per_sec


def summarize(results: Sequence[Result]) -> list[dict[str, Any]]:
    """Per model and precision, the mean of each summary metric over the datasets where it was measured.
    `datasets` counts them ("7/9"): a mean over fewer datasets is not comparable with the others."""
    groups: dict[tuple[str, str], list[Result]] = {}
    for r in results:
        groups.setdefault((r.model, r.precision), []).append(r)
    rows = []
    for (model, precision), group in groups.items():
        measured = [r for r in group if r.ndcg_at_10 is not None]
        row: dict[str, Any] = {"model": model, "precision": precision, "datasets": f"{len(measured)}/{len(group)}"}
        for name in SUMMARY_FIELDS:
            values = [getattr(r, name) for r in measured if getattr(r, name) is not None]
            row[_column_name(name)] = statistics.fmean(values) if values else None
        rows.append(row)
    return rows


def render_table(results: Sequence[Result]) -> str:
    """An aligned plain-text table; unmeasured values show as '-'."""
    columns = fields(Result)
    header = [f.metadata.get("label") or f.metadata.get("name") or f.name for f in columns]
    return _table(header, [[getattr(r, f.name) for f in columns] for r in results])


def render_summary(summary: Sequence[dict[str, Any]]) -> str:
    if not summary:
        return ""
    labels = {_column_name(f.name): f.metadata.get("label") or _column_name(f.name) for f in fields(Result)}
    header = list(summary[0])
    return _table([labels.get(h, h) for h in header], [[row[h] for h in header] for row in summary])


def _column_name(field_name: str) -> str:
    f = next(f for f in fields(Result) if f.name == field_name)
    return f.metadata.get("name") or f.name


def _table(header: list[str], rows: list[list[Any]]) -> str:
    body = [[_format(value) for value in row] for row in rows]
    widths = [max([len(h)] + [len(line[i]) for line in body]) for i, h in enumerate(header)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join(["", fmt.format(*header), "  ".join("-" * w for w in widths)]
                     + [fmt.format(*line) for line in body])


def _format(value: object) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
    return str(value)


def write_results(results: Sequence[Result], config: Config, environment: dict[str, Any], out_dir: Path,
                  started: datetime, datasets: Sequence[dict[str, Any]] = ()) -> tuple[Path, Path]:
    """Write `benchmark_<started>.csv` (one row per model, precision and dataset) and `.json` (also the
    configuration, the machine, what each dataset held, and the summary over datasets)."""
    stem = out_dir / f"benchmark_{started:%Y%m%d-%H%M%S}"
    csv_path, json_path = stem.with_suffix(".csv"), stem.with_suffix(".json")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(Result("", "", "", "").record()))
        writer.writeheader()
        writer.writerows(r.record() for r in results)
    payload = {"args": asdict(config), "environment": environment, "datasets": list(datasets),
               "summary": summarize(results), "results": [r.record() for r in results]}
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return csv_path, json_path
