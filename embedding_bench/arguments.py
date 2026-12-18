"""Command-line parsing: turns argv into a validated BenchmarkConfig.

Kept free of torch and ML imports so --help and argument errors work without the ML stack.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import ALL_PRECISIONS, DEFAULT_MODELS, PROJECT_ROOT, BenchmarkConfig

DESCRIPTION = """\
Benchmark sentence-embedding models under different precisions (all on CPU).

  fp32  baseline and reference for fidelity metrics
  bf16  bfloat16 weights (faster only if the CPU has native bf16 support)
  int8  PyTorch dynamic quantization of every nn.Linear layer

Reports speed, size, retrieval quality (recall@k, MRR@10) and fidelity to fp32.
"""

EPILOG = """\
examples:
  python -m embedding_bench
  python -m embedding_bench --num-pairs 200 --repeats 1
  python -m embedding_bench --models BAAI/bge-small-en-v1.5 --precisions int8
  python -m embedding_bench --data my_pairs.jsonl   # {"query": ..., "document": ...} per line
"""


class CommandLineParser:
    """Owns the argparse definition and converts its namespace into a BenchmarkConfig."""

    def __init__(self) -> None:
        self._parser = self._build()

    def parse(self, argv: Sequence[str] | None = None) -> BenchmarkConfig:
        """Parse argv. Exits with a usage message on invalid values."""
        args = self._parser.parse_args(argv)
        try:
            return BenchmarkConfig(
                models=args.models,
                precisions=args.precisions,
                data=args.data,
                num_pairs=args.num_pairs,
                max_seq_length=args.max_seq_length,
                batch_size=args.batch_size,
                repeats=args.repeats,
                latency_queries=args.latency_queries,
                threads=args.threads,
                cache_dir=args.cache_dir,
                out_dir=args.out_dir,
                seed=args.seed,
            )
        except ValueError as exc:
            self._parser.error(str(exc))  # prints usage and exits with status 2

    @staticmethod
    def _build() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(
            prog="embedding_bench",
            description=DESCRIPTION,
            epilog=EPILOG,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), metavar="MODEL",
                       help="Hugging Face model ids or local model folders")
        p.add_argument("--precisions", nargs="+", default=list(ALL_PRECISIONS), choices=ALL_PRECISIONS,
                       help="fp32 is always run as the reference")
        p.add_argument("--data", type=Path, default=None,
                       help="JSONL file with 'query' and 'document' keys "
                            "(default: sentence-transformers/natural-questions)")
        p.add_argument("--num-pairs", type=int, default=1000,
                       help="number of (query, document) pairs to evaluate")
        p.add_argument("--max-seq-length", type=int, default=256, help="truncate inputs to this many tokens")
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--repeats", type=int, default=3,
                       help="timing repeats for document encoding (median is reported)")
        p.add_argument("--latency-queries", type=int, default=100,
                       help="queries used for single-item latency")
        p.add_argument("--threads", type=int, default=None,
                       help="torch CPU thread count (default: torch's choice)")
        p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "models",
                       help="where downloaded models are stored")
        p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results",
                       help="where CSV/JSON results are written")
        p.add_argument("--seed", type=int, default=42)
        return p
