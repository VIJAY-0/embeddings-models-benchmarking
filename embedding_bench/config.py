"""Static defaults and the validated run configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

DEFAULT_MODELS: tuple[str, ...] = (
    # "sentence-transformers/all-MiniLM-L6-v2",
    # "BAAI/bge-small-en-v1.5",
    # "BAAI/bge-base-en-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
)


ALL_PRECISIONS: tuple[str, ...] = ("fp32", "bf16", "int8")
REFERENCE_PRECISION = "fp32"
DEFAULT_DATASET = "sentence-transformers/natural-questions"

# Column order for the printed table and the CSV export.
RESULT_COLUMNS: tuple[str, ...] = (
    "model", "precision", "dim", "size_mb", "size_ratio", "docs_per_sec", "speedup",
    "latency_ms", "recall@1", "recall@5", "recall@10", "mrr@10",
    "cos_mean_vs_fp32", "cos_min_vs_fp32", "top10_overlap_vs_fp32", "error",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Everything a benchmark run needs. Constructed once, then passed down read-only."""

    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    precisions: list[str] = field(default_factory=lambda: list(ALL_PRECISIONS))
    data: Path | None = None
    num_pairs: int = 1000
    max_seq_length: int = 256
    batch_size: int = 32
    repeats: int = 3
    latency_queries: int = 100
    threads: int | None = None
    cache_dir: Path = PROJECT_ROOT / "models"
    out_dir: Path = PROJECT_ROOT / "results"
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("at least one model is required")
        unknown = [p for p in self.precisions if p not in ALL_PRECISIONS]
        if unknown:
            raise ValueError(f"unknown precision(s): {unknown}; choose from {list(ALL_PRECISIONS)}")
        positive = {
            "num_pairs": self.num_pairs,
            "max_seq_length": self.max_seq_length,
            "batch_size": self.batch_size,
            "repeats": self.repeats,
            "latency_queries": self.latency_queries,
        }
        for field_name, value in positive.items():
            if value < 1:
                raise ValueError(f"{field_name} must be >= 1, got {value}")
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")

    @property
    def run_precisions(self) -> list[str]:
        """Precisions to evaluate, with the fp32 reference always first and never duplicated."""
        return [REFERENCE_PRECISION] + [p for p in self.precisions if p != REFERENCE_PRECISION]
