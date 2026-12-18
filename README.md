# Embedding model benchmark

Benchmarks sentence-embedding models at fp32, bf16 and int8 precision on CPU.
For each model and precision it reports:

- **Speed:** documents per second and single-query latency
- **Size:** serialized state_dict size, and the ratio to fp32
- **Retrieval quality:** recall@1/5/10 and MRR@10
- **Fidelity:** cosine similarity of document embeddings to fp32, and top-10 overlap with fp32

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place model folders under `models/` (for example `models/Qwen3-Embedding-0.6B/`), or pass a Hugging Face model id and let it download.

## Run on any machine (one command)

```
python scripts/run_benchmark.py
```

This creates `.venv` if needed, installs the pinned requirements, runs the benchmark, and writes a `machine_<time>.json` report next to the results. The report records the CPU, memory, GPU, OS, library versions, git commit and the exact command, so runs from different machines can be compared.

Any `embedding_bench` option can be added, for example `python scripts/run_benchmark.py --num-pairs 200 --precisions fp32 int8`. Use `--model Qwen/Qwen3-Embedding-0.6B` to download the model from Hugging Face instead of using `models/`, and `--skip-install` to reuse an existing `.venv`.

## Usage

```powershell
# Quick check: small sample, one repeat, fp32 and int8 only
.\.venv\Scripts\python.exe -m embedding_bench --models models/Qwen3-Embedding-0.6B --num-pairs 200 --repeats 1 --precisions fp32 int8

# Full default run (1000 Natural Questions pairs, all precisions)
.\.venv\Scripts\python.exe -m embedding_bench --models models/Qwen3-Embedding-0.6B

# Your own evaluation data: one {"query": ..., "document": ...} object per line
.\.venv\Scripts\python.exe -m embedding_bench --models models/Qwen3-Embedding-0.6B --data pairs.jsonl

.\.venv\Scripts\python.exe -m embedding_bench --help
```

Results are written to `results/` as a timestamped CSV and JSON.

## Data

By default, queries and relevant answers come from the Natural Questions dataset
(`sentence-transformers/natural-questions`), downloaded on first use and cached by Hugging Face.
Each query's relevant document is its own answer, and the other sampled answers are distractors.

## Layout

```
embedding_bench/   the package, one module per responsibility (see embedding_bench/__init__.py)
tests/             unit tests for metrics, config, parsing, data and output (no model needed)
benchmark_embeddings.py   thin wrapper kept for the old command
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
