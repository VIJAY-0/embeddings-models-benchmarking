"""The run configuration: one frozen dataclass, validated when it is built. Imports nothing heavy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .catalog import CATALOG

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRECISIONS = ("fp32", "fp16", "bf16", "int8")
REFERENCE_PRECISION = "fp32"  # always run first; the other precisions are compared against it
# int8 (dynamic quantization) runs only on CPU; fp16 is the usual GPU precision but slow on most CPUs.
CPU_DEFAULT_PRECISIONS = ("fp32", "bf16", "int8")
GPU_DEFAULT_PRECISIONS = ("fp32", "fp16", "bf16")

DEFAULT_MODELS = tuple(spec.hf_id for spec in CATALOG)
_DEVICE = re.compile(r"^(auto|cpu|mps|cuda(:\d+)?)$")


def is_gpu(device: str) -> bool:
    """True for CUDA and MPS devices; 'auto' is not yet known, so False."""
    return device.split(":")[0] in ("cuda", "mps")


@dataclass(frozen=True)
class Config:
    models: tuple[str, ...] = DEFAULT_MODELS
    precisions: tuple[str, ...] | None = None  # None: the default for the device
    device: str = "auto"  # auto, cpu, mps, cuda or cuda:N; 'auto' is resolved before the run
    data: Path | None = None  # JSONL of {"query", "document"}; None: Natural Questions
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
        unknown = [p for p in self.precisions or () if p not in PRECISIONS]
        if unknown:
            raise ValueError(f"unknown precision(s): {unknown}; choose from {list(PRECISIONS)}")
        if not _DEVICE.match(self.device):
            raise ValueError(f"unknown device {self.device!r}; use auto, cpu, cuda, cuda:N or mps")
        for name in ("num_pairs", "max_seq_length", "batch_size", "repeats", "latency_queries"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")

    @property
    def run_precisions(self) -> list[str]:
        """Precisions to evaluate: the fp32 reference first, then the rest, without repeats."""
        requested = self.precisions
        if requested is None:
            requested = GPU_DEFAULT_PRECISIONS if is_gpu(self.device) else CPU_DEFAULT_PRECISIONS
        return [REFERENCE_PRECISION] + [p for p in requested if p != REFERENCE_PRECISION]
