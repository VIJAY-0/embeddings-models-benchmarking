"""Command line: parse arguments, download the models and datasets, run the benchmark, show and save the results.

Parsing imports nothing heavy, so --help, --list-models, --list-datasets and argument errors work without torch.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from .config import DEFAULT_MODELS, PRECISIONS, PROJECT_ROOT, Config
from .data.catalog import DATASETS, expand_datasets
from .models.catalog import CATALOG, expand_models

DESCRIPTION = """\
Benchmark sentence-embedding models under different precisions, on CPU or GPU.

  fp32  baseline and reference for fidelity metrics
  fp16  float16 weights (the usual GPU precision; slow on most CPUs)
  bf16  bfloat16 weights (fast on CPUs with native bf16, and on Ampere or newer GPUs)
  int8  PyTorch dynamic quantization of every nn.Linear layer (CPU only)

Default precisions: fp32 bf16 int8 on CPU, fp32 fp16 bf16 on GPU.
Default models: every model in the catalog (see --list-models), downloaded from Hugging Face into models/.
Default datasets: every dataset in the catalog (see --list-datasets): MS MARCO, Natural Questions,
HotpotQA, FiQA, SciFact, NFCorpus, SCIDOCS, ArguAna and Quora, downloaded from Hugging Face on first use.
Each is sampled to at most --max-queries queries and --max-docs documents.
Queries and documents are encoded with each model's own "query" / "document" prompts.
Reports size, speed (documents/s and tokens/s), serving (p50/p95 single-query latency, QPS at --concurrency),
peak GPU memory, cost (with --hourly-cost), retrieval quality (nDCG@10, recall@k, MRR@10, each with a 95%
confidence interval over queries) and fidelity to fp32, per dataset, and the mean over datasets.
"""

EPILOG = """\
examples:
  python -m embedding_bench
  python -m embedding_bench --datasets scifact nfcorpus --max-queries 200 --repeats 1
  python -m embedding_bench --models qwen3-0.6b nemotron-1b
  python -m embedding_bench --device cuda --precisions fp16 bf16
  python -m embedding_bench --device cuda --hourly-cost 1.86 --concurrency 16
  python -m embedding_bench --device cpu --models BAAI/bge-small-en-v1.5 --precisions int8
  python -m embedding_bench --data my_pairs.jsonl   # {"query": ..., "document": ...} per line
  python -m embedding_bench --datasets all --data my_pairs.jsonl   # the catalog datasets and your own
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="embedding_bench", description=DESCRIPTION, epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), metavar="MODEL",
                   help="catalog aliases, 'all', Hugging Face ids or local folders (default: all catalog models)")
    p.add_argument("--list-models", action="store_true", help="show the model catalog and exit")
    p.add_argument("--precisions", nargs="+", default=None, choices=PRECISIONS,
                   help="fp32 is always run as the reference (default: depends on the device, see above)")
    p.add_argument("--device", default="auto",
                   help="auto (first CUDA GPU, then Apple MPS, else CPU), cpu, cuda, cuda:N or mps (default: auto)")
    p.add_argument("--datasets", nargs="+", default=None, metavar="DATASET",
                   help="dataset keys or 'all' (default: all, or none when --data is given; see --list-datasets)")
    p.add_argument("--list-datasets", action="store_true", help="show the evaluation datasets and exit")
    p.add_argument("--data", type=Path, default=None,
                   help="your own JSONL file with 'query' and 'document' keys, one pair per line")
    p.add_argument("--max-queries", "--num-pairs", dest="max_queries", type=int, default=1000,
                   help="queries per dataset; a seeded random sample when it has more (default: 1000)")
    p.add_argument("--max-docs", type=int, default=10_000,
                   help="documents per dataset: every relevant document plus random distractors up to this "
                        "many; 0 for the whole corpus, realistic only for the small ones (default: 10000)")
    p.add_argument("--timing-docs", type=int, default=1000,
                   help="documents per dataset whose encoding is timed for docs/s and tokens/s (default: 1000)")
    p.add_argument("--max-seq-length", type=int, default=256, help="truncate inputs to this many tokens")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3, help="timing repeats for document encoding (median reported)")
    p.add_argument("--latency-queries", type=int, default=100,
                   help="queries used for p50/p95 latency and the concurrent serving test (default: 100)")
    p.add_argument("--concurrency", type=int, default=8,
                   help="concurrent query clients for the QPS measurement (default: 8)")
    p.add_argument("--hourly-cost", type=float, default=None, metavar="USD",
                   help="hourly price of the machine in USD, to fill the cost columns "
                        "(for example 1.86 for g6e.xlarge; default: no cost columns)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU thread count (default: torch's choice)")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "models",
                   help="where models are downloaded, one folder per model (default: models/)")
    p.add_argument("--download-only", action="store_true", help="download the models, then exit")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results",
                   help="where results and the log are written (results are saved after every row)")
    p.add_argument("--resume", nargs="?", const="latest", default=None, metavar="RESULTS",
                   help="continue a run that stopped: the latest benchmark_*.json in --out-dir, or the given "
                        "results file. Finished rows are kept, the rest (and failed rows) are run. Starts a new "
                        "run when --out-dir has none, so the same command works for the first run and every restart")
    p.add_argument("--seed", type=int, default=42)
    return p


def parse_config(argv: Sequence[str] | None = None) -> tuple[Config, argparse.Namespace]:
    """Parse argv into a validated Config (plus the raw arguments). Exits with a usage message on errors."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = Config(
            models=expand_models(args.models), precisions=tuple(args.precisions) if args.precisions else None,
            device=args.device, datasets=expand_datasets(args.datasets) if args.datasets else None,
            data=args.data, max_queries=args.max_queries, max_docs=args.max_docs or None,
            timing_docs=args.timing_docs, max_seq_length=args.max_seq_length,
            batch_size=args.batch_size, repeats=args.repeats, latency_queries=args.latency_queries,
            concurrency=args.concurrency, hourly_cost=args.hourly_cost,
            threads=args.threads, cache_dir=args.cache_dir, out_dir=args.out_dir, seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))  # prints usage and exits with status 2
    return config, args


def main(argv: Sequence[str] | None = None) -> int:
    config, args = parse_config(argv)
    if args.list_models:
        print(catalog_table())
        return 0
    if args.list_datasets:
        print(dataset_table())
        return 0
    if args.download_only:
        if (status := download(config)) != 0:
            return status
        from .data.evaluation_sets import load_evaluation_sets

        load_evaluation_sets(config)  # downloads and caches the datasets
        return 0

    # Heavy imports only now that a run is certain.
    import torch

    from .run.checkpoint import find_previous, load_previous, settings_differences
    from .system.device import resolve_device
    from .run.results import run_stem
    from .run.log import tee_output

    try:
        device = resolve_device(config.device)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    config = concrete(config, device)
    if config.threads is not None:
        torch.set_num_threads(config.threads)

    previous = None
    if args.resume:
        try:
            path = find_previous(args.resume, config.out_dir)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if path is None:
            print(f"--resume: no earlier run in {config.out_dir}; starting a new one")
        else:
            previous = load_previous(path)
            if differences := settings_differences(config, previous):
                print(f"error: cannot continue {path}: it was run with other settings:\n  "
                      + "\n  ".join(differences)
                      + "\nUse the same options, another --out-dir, or no --resume for a new run.", file=sys.stderr)
                return 2

    if unmounted_drive(config.out_dir):
        print(f"error: {config.out_dir} is on Google Drive, but Drive is not mounted: the results would go to this "
              "machine's own disk and be lost with the session. Mount it first, in a notebook cell:\n"
              "  from google.colab import drive; drive.mount('/content/drive')", file=sys.stderr)
        return 2
    stem = previous.stem if previous else run_stem(config.out_dir, datetime.now())
    stem.parent.mkdir(parents=True, exist_ok=True)
    with tee_output(stem.with_suffix(".log")):
        return _run(config, stem, previous)


def _run(config: Config, stem: Path, previous) -> int:
    """Download, load the datasets, run (continuing `previous` if given) and save to `stem`.csv/.json."""
    import torch

    from .run.benchmark import run_benchmark
    from .run.checkpoint import ReferenceStore
    from .data.evaluation_sets import load_evaluation_sets
    from .system.device import describe_device
    from .system.environment import describe_environment
    from .run.results import render_summary, render_table, summarize, write_results

    print(f"torch {torch.__version__}, threads: {torch.get_num_threads()}")
    print(f"device: {describe_device(config.device)}")
    print(f"models: {' '.join(config.models)}")
    print(f"precisions: {' '.join(config.precisions)}")
    print(f"datasets: {' '.join(config.run_datasets + ([str(config.data)] if config.data else []))}")
    if config.hourly_cost is not None:
        print(f"hourly cost: ${config.hourly_cost:g}/h, concurrency for QPS: {config.concurrency}")
    print(f"results: {stem}.csv / .json (saved after every row), log: {stem}.log", flush=True)

    if (status := download(config)) != 0:  # after the device check, so a bad --device fails first
        return status
    evaluations = load_evaluation_sets(config)
    for evaluation in evaluations:
        print(f"  {evaluation.name:<16} {len(evaluation):>6,} queries  {len(evaluation.documents):>7,} documents"
              + (f" (of {evaluation.corpus_size:,})" if evaluation.corpus_size else ""))
    datasets = [evaluation.describe() for evaluation in evaluations]

    environment = describe_environment()
    if previous is None:
        started_on, resumed = environment, []
    else:
        started_on, resumed = previous.environment, [*previous.resumed_sessions, environment]
        if previous.environment.get("gpus") != environment.get("gpus"):
            print(f"WARNING: this session's GPU {environment.get('gpus')} is not the one the run started on "
                  f"{previous.environment.get('gpus')}; speeds from the two sessions are not comparable.")

    def save(results):
        return write_results(results, config, started_on, stem, datasets, resumed)

    results = run_benchmark(config, evaluations, on_result=save,  # saved after every row
                            finished=previous.finished if previous else (),
                            references=ReferenceStore(stem.with_name(stem.name + "_references")))
    print(render_table(results))
    print("\nMean over datasets:" + render_summary(summarize(results)))
    csv_path, json_path = save(results)
    print(f"\nSaved: {csv_path}\n       {json_path}")
    return 0


def concrete(config: Config, device: str) -> Config:
    """`config` on the resolved `device`, with its precisions and datasets written out, so a resumed run can
    be checked against them. The device is set first: the default precisions depend on it ('auto' is not
    a GPU, so deriving them before would give a GPU run the CPU defaults)."""
    from dataclasses import replace

    config = replace(config, device=device)
    return replace(config, precisions=tuple(config.run_precisions), datasets=tuple(config.run_datasets))


COLAB_DRIVE = "/content/drive"  # where Colab mounts Google Drive


def unmounted_drive(out_dir: Path, is_mount: Callable[[str], bool] = os.path.ismount) -> bool:
    """True when `out_dir` is under Colab's Drive folder but Drive is not mounted there."""
    paths = {Path(out_dir).as_posix(), Path(os.path.abspath(out_dir)).as_posix()}
    return any(p.startswith(COLAB_DRIVE + "/") for p in paths) and not is_mount(COLAB_DRIVE)


def download(config: Config) -> int:
    from .models.hub import DownloadError, download_models

    print("Checking models on Hugging Face ...", flush=True)
    try:
        download_models(config.models, config.cache_dir)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def dataset_table() -> str:
    lines = ["Evaluation datasets (use the key, or 'all'):", ""]
    for spec in DATASETS:
        lines.append(f"  {spec.key:<9} {spec.paper:<52} {spec.domain}")
        lines.append(f"  {'':<9} {spec.hf_id} ({spec.split}): {spec.queries:,} queries, {spec.corpus:,} documents")
    return "\n".join(lines)


def catalog_table() -> str:
    lines = ["Known models (use the alias, the Hugging Face id, or 'all'):", ""]
    for spec in CATALOG:
        notes = ["runs model code from its repo, pinned to a reviewed commit"] if spec.trust_remote_code else []
        if spec.fix_bidirectional_attention:
            notes.append("attention fixed to be bidirectional")
        suffix = f"  ({'; '.join(notes)})" if notes else ""
        lines.append(f"  {spec.alias:<12} {spec.hf_id:<36} ~{spec.params_billion:g}B params{suffix}")
    return "\n".join(lines)
