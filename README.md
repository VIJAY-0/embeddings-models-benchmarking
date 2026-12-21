# Embedding model benchmark

Benchmarks sentence-embedding models at fp32, fp16, bf16 and int8 precision, on CPU or on an NVIDIA GPU.
For each model, precision and dataset it reports:

- **Speed:** documents per second (median of repeats, with its standard deviation) and tokens per second
- **Serving:** single-query latency p50 and p95, and queries per second at `--concurrency` concurrent clients
- **Memory:** peak GPU memory used while measuring the dataset
- **Size:** serialized state_dict size, and the ratio to fp32
- **Cost:** USD per million documents and per thousand queries, with `--hourly-cost`
- **Retrieval quality:** nDCG@10, recall@1/5/10 and MRR@10 with 95% bootstrap confidence intervals over queries, on nine published retrieval benchmarks (see [Datasets](#datasets))
- **Fidelity:** cosine similarity of document embeddings to fp32, and top-10 overlap with fp32

It also reports the mean over datasets for each model and precision.

## Models

By default every model in the catalog is benchmarked. Pick some with `--models <alias> ...`:

| Alias | Hugging Face id | Parameters |
|---|---|---|
| `qwen3-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | 0.6B |
| `qwen3-4b` | `Qwen/Qwen3-Embedding-4B` | 4B |
| `qwen3-8b` | `Qwen/Qwen3-Embedding-8B` | 7.6B |
| `nemotron-1b` | `nvidia/llama-nemotron-embed-1b-v2` | 1.2B |
| `nemotron-8b` | `nvidia/llama-embed-nemotron-8b` | 7.5B |

- All models come from Hugging Face. Before benchmarking, each requested model is downloaded into its own folder, for example `models/Qwen3-Embedding-8B/`; any other Hugging Face model goes into `models/<org>--<name>/`, so two repos with the same name never share a folder. If Hugging Face cannot be reached, an existing copy is used; if it refuses the model (unknown id or revision, gated, private), the run stops and says why. The step shows each download's size and checks free disk space first. About 42 GB for all five, since duplicate `.bin` weights are skipped in any folder that has safetensors.
- A model that is already complete is only checked, not downloaded again, and an interrupted download resumes. If Hugging Face cannot be reached, existing copies are used. With `HF_HUB_OFFLINE=1`, nothing is checked online.
- `--download-only` downloads the models and the datasets, then exits, for example to fetch everything before a long GPU session. All five models are public, so no Hugging Face token is needed.
- Any other Hugging Face id or local folder also works with `--models`.
- Queries and documents are encoded with each model's own `query` / `document` prompts, as the model cards prescribe for retrieval.
- Every catalog model is pinned to the commit whose files were reviewed, in [embedding_bench/models/catalog.py](embedding_bench/models/catalog.py). The two NVIDIA models run code from their Hugging Face repos (`trust_remote_code`).
- `nemotron-8b`'s own code no longer makes attention bidirectional with transformers 4.53 or newer, so it would silently produce wrong embeddings. The benchmark replaces its forward pass with a fixed one ([embedding_bench/models/bidirectional.py](embedding_bench/models/bidirectional.py)). The fix is tested to match NVIDIA's own implementation in `nemotron-1b`.
- The NVIDIA models have their own licenses. Check them before using the models for anything beyond benchmarking.

## Run on any machine (one command)

```
python scripts/run_benchmark.py
```

This does the following:

1. Creates `.venv` if needed.
2. Installs torch: the CUDA build if an NVIDIA GPU is found (`nvidia-smi` works), otherwise the CPU build. Then it installs the pinned requirements.
3. Downloads every catalog model from Hugging Face into `models/` and every dataset into the Hugging Face cache, if not already there. Then it benchmarks them on the GPU if there is one.
4. Writes `results/benchmark_<time>.csv` and `.json`, rewritten after every row so finished rows survive a crash. The JSON also records the machine (CPU, GPU, driver, memory, OS, AWS instance type), library versions, the git commit and the exact command. It also records what each dataset held, and the mean over datasets.

Options:

- `--models qwen3-0.6b nemotron-1b`: run only some models. `--list-models` shows the catalog.
- `--datasets scifact fiqa`: run only some datasets. `--list-datasets` shows them.
- `--device cpu` or `--device cuda:1`: choose the device. The default, `auto`, uses the first CUDA GPU, then Apple MPS, else CPU.
- `--hourly-cost 1.86`: hourly price of the machine in USD, to fill the cost columns ($/1M documents and $/1k queries). Default: no cost columns.
- `--concurrency 8`: concurrent query clients for the QPS measurement (default: 8).
- `--skip-install`: reuse an existing `.venv` as it is.
- `--torch-index https://download.pytorch.org/whl/cu134`: use a different CUDA build of torch. The default is cu132.
- Any `embedding_bench` option is passed through, for example `--max-queries 200 --precisions fp16`.

## Running on an AWS GPU instance

1. Launch a GPU instance (see the table below) with an Ubuntu 24.04 image that has the NVIDIA driver, for example an AWS Deep Learning Base GPU AMI. `nvidia-smi` must work and report `CUDA Version: 13.0` or newer. Use a root volume of at least 100 GB. The five models are about 42 GB, and torch with CUDA is several GB more. The datasets need about 11 GB: 5.4 GB to download, mostly MS MARCO and HotpotQA, plus the cache `datasets` builds from it.
2. Copy or clone this project, then run:

   ```bash
   sudo apt-get install -y python3.12-venv      # if venv creation fails
   cd embeddings-models-benchmarking
   python3 scripts/run_benchmark.py --download-only          # optional: install and fetch the models and datasets first
   nohup python3 scripts/run_benchmark.py --hourly-cost 1.86 > run.log 2>&1 &  # keeps running if SSH disconnects
   tail -f run.log
   ```

3. Copy `results/` back when it finishes.

GPU memory needed for the weights alone. Activations add a little at the default batch size of 32 and 256 tokens:

| Model | fp16 / bf16 | fp32 |
|---|---|---|
| Qwen3 0.6B | 1.2 GB | 2.4 GB |
| Nemotron 1B | 2.5 GB | 5 GB |
| Qwen3 4B | 8 GB | 16 GB |
| Qwen3 8B / Nemotron 8B | 15 GB | 30 GB |

| Instance | GPU | What fits |
|---|---|---|
| g6e.xlarge | L40S 48 GB | everything, including the fp32 reference of the 8B models (recommended) |
| p4d / p5 | A100 40 GB / H100 80 GB | everything |
| g5.xlarge, g6.xlarge | A10G / L4 24 GB | everything except fp32 of the 8B models |
| g4dn.xlarge | T4 16 GB | models up to 4B; the 8B models do not fit. bf16 is emulated (slow) on T4 |

When a variant, or one of its datasets, runs out of GPU memory, the affected rows record the error and the run continues. If a model's fp32 reference fails on a dataset, that model's other precisions have no fidelity columns for that dataset.

On GPU the default precisions are fp32 (the reference), fp16 and bf16. int8 here is PyTorch dynamic quantization, which only runs on CPU. Use `--device cpu --precisions int8` to measure it.

## Long runs, Google Colab and restarts

The run writes three files under `--out-dir`, all named `benchmark_<start time>`:

- `.log`: a copy of everything printed. Each line has a timestamp, and long encodes report progress and time left about every 30 seconds.
- `.csv` and `.json`: the results, rewritten after every row (one model, precision and dataset). Each is replaced in one step, so a run killed while saving still leaves the previous complete file. The JSON is written first. If a save fails (for example while the CSV is open in Excel), the run logs a warning and saves again after the next row.

`--resume` continues the latest run in `--out-dir`. Finished rows are kept. Missing rows, and rows that failed, are run again. If `--out-dir` has no run yet, `--resume` starts a new one, so you can use the same command for the first run and every restart. A run is only continued with the same settings (models, precisions, datasets, sampling, device); otherwise the command stops with exit code 2 and says what differs. While a model is being measured, its fp32 reference is kept in `benchmark_<start time>_references/`, so precisions measured after a restart still get fidelity columns. The folder is deleted once all of the model's rows have succeeded; while any row failed, it is kept, so the rows `--resume` runs again also get fidelity columns.

On Colab, all of `/content` is erased when the session ends, so put the results on Google Drive. First mount it from a notebook cell:

```python
from google.colab import drive; drive.mount('/content/drive')
```

Then, in the terminal:

```bash
cd /content && git clone -b beir-retrieval-datasets <this repository> && cd embeddings-models-benchmarking
nohup python3 scripts/run_benchmark.py --out-dir /content/drive/MyDrive/embedding-bench --resume \
    --models qwen3-0.6b nemotron-1b --precisions fp32 fp16 > run.log 2>&1 &
tail -f run.log
```

After a lost session, mount Drive again and run the same lines. The venv, models and datasets are downloaded again, and the run continues from the rows already on Drive.

## Setup by hand

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of torch. For a GPU, install the CUDA build first; `requirements.txt` then keeps it:

```bash
.venv/bin/python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
.venv/bin/python -m pip install -r requirements.txt
```

## Usage

```powershell
# Quick check: one small model, two small datasets, one repeat
.\.venv\Scripts\python.exe -m embedding_bench --models qwen3-0.6b --datasets scifact nfcorpus --max-queries 200 --repeats 1

# CPU run with int8
.\.venv\Scripts\python.exe -m embedding_bench --device cpu --models qwen3-0.6b --precisions int8

# Your own evaluation data: one {"query": ..., "document": ...} object per line. Alone it replaces the
# datasets; add --datasets all (or some keys) to evaluate it next to them.
.\.venv\Scripts\python.exe -m embedding_bench --models qwen3-0.6b --data pairs.jsonl

.\.venv\Scripts\python.exe -m embedding_bench --list-models
.\.venv\Scripts\python.exe -m embedding_bench --list-datasets
.\.venv\Scripts\python.exe -m embedding_bench --help
```

Results are written to `results/` as a timestamped CSV and JSON, one row per model, precision and dataset. The `device` column shows where each row ran. The console and the JSON also show, for each model and precision, the mean over datasets. Its `datasets` column, for example `9/9`, counts the datasets that were measured. A mean over fewer datasets cannot be compared with the others.

## Datasets

By default every dataset below is evaluated. Pick some with `--datasets <key> ...`. Except for `nq`, they are the test collections of BEIR (Thakur et al., NeurIPS 2021), the retrieval suite that the MTEB leaderboard also uses (Muennighoff et al., EACL 2023). Each comes with a corpus, queries and relevance judgements made by people. They are loaded from MTEB's copies on Hugging Face, each pinned to the commit that was checked, in [embedding_bench/data/catalog.py](embedding_bench/data/catalog.py).

| Key | Dataset (paper) | Domain | Split | Queries | Corpus |
|---|---|---|---|---|---|
| `nq` | Natural Questions (Kwiatkowski et al., TACL 2019) | open-domain QA over Wikipedia | train pairs | 100,231 | 100,231 answers |
| `msmarco` | MS MARCO (Nguyen et al., 2016) | web search, real Bing queries | dev | 6,980 | 8,841,823 |
| `hotpotqa` | HotpotQA (Yang et al., EMNLP 2018) | multi-hop QA over Wikipedia | test | 7,405 | 5,233,329 |
| `fiqa` | FiQA-2018 (Maia et al., WWW 2018) | financial opinion QA | test | 648 | 57,638 |
| `scifact` | SciFact (Wadden et al., EMNLP 2020) | scientific claim verification | test | 300 | 5,183 |
| `nfcorpus` | NFCorpus (Boteva et al., ECIR 2016) | medical / nutrition, graded relevance | test | 323 | 3,633 |
| `scidocs` | SCIDOCS (Cohan et al., ACL 2020) | scientific citation prediction | test | 1,000 | 25,657 |
| `arguana` | ArguAna (Wachsmuth et al., ACL 2018) | counter-argument retrieval | test | 1,406 | 8,674 |
| `quora` | Quora Question Pairs (Iyer et al., 2017) | duplicate-question retrieval | test | 10,000 | 522,931 |

How they are evaluated:

- **Sampling.** Up to `--max-queries` judged queries (default 1,000) are drawn at random with `--seed`. The corpus holds every document relevant to them, plus distractors drawn at random from the rest, up to `--max-docs` documents (default 10,000). SciFact, NFCorpus and ArguAna fit whole. `--max-docs 0` uses the whole corpus, which is realistic only for the smaller collections. For `nq`, the answers of 10,000 sampled pairs form the corpus, with identical answers merged, and 1,000 of those pairs give the queries.
- **Metrics** follow BEIR and MTEB (as trec_eval computes them). nDCG@10 is the headline number on the MTEB leaderboard; it uses the relevance grade as the gain. recall@k is the fraction of a query's relevant documents that are in its top k, so it stays below 1 when a query has more than k relevant documents (NFCorpus has about 38 per query). MRR@10 is also reported. With one relevant document per query, as in `nq`, recall@k is the hit rate.
- **ArguAna** queries are arguments that are also in its corpus. As in BEIR, a query's own text is never retrieved for it.
- **Speed** is timed on `--timing-docs` documents of each corpus (default 1,000; a random sample), `--repeats` times. The throughput is the median rate over the repeats, and its standard deviation is reported; tokens per second counts the tokens the tokenizer produces after truncation. Quality uses one encode of the whole sampled corpus.
- **Serving.** Single-query latency is measured one query at a time over up to `--latency-queries` queries (default 100) and reported as p50 and p95. QPS is measured with `--concurrency` clients (default 8) sending one query each in a closed loop; the reported latency percentiles are from the single-client run.
- **Confidence intervals** are 95% percentile bootstrap intervals over queries (1,000 resamples, seeded with `--seed`): the half-width that should be added and subtracted around the mean.
- **Cost** is derived from speed and `--hourly-cost`: cost per million documents from the measured document throughput, and cost per thousand queries from the p50 single-query latency. Values are in USD.
- **Peak GPU memory** is the highest CUDA allocation during the dataset's measurement (weights and activations); empty on CPU and MPS.
- **These are not leaderboard numbers.** They compare models and precisions on identical data. They can be higher than on the MTEB leaderboard, because 10,000 documents with random distractors are easier than the full corpus. They can also be lower, because inputs are cut at 256 tokens (`--max-seq-length`), and every dataset uses the model's generic query prompt rather than a task-specific instruction.
- **Cost.** The first run downloads about 5.4 GB of datasets, mostly MS MARCO (3.4 GB) and HotpotQA (1.8 GB). Preparing MS MARCO the first time takes several minutes; later runs read the cache. With the defaults, each model and precision encodes about 77,000 documents and 7,300 queries, plus 27,000 documents for timing. That is about 20 times the work of the earlier single-dataset benchmark. `--datasets`, `--max-docs` and `--repeats` make a run shorter.

## Layout

```
scripts/run_benchmark.py   one-command setup (venv, torch build, requirements) and run; standard library only
embedding_bench/
  cli.py                  arguments -> Config; download, run, show and save results
  config.py               Config dataclass and precision defaults
  models/                 what is benchmarked
    catalog.py            the known models and the settings each needs
    hub.py                model folders under models/ and downloading them from Hugging Face
    embedding_model.py    loading a model at a precision on a device; encoding; size
    bidirectional.py      fix for nemotron-8b's attention
  data/                   what it is evaluated on
    catalog.py            the evaluation datasets (BEIR / MTEB, Natural Questions), pinned to commits
    evaluation_sets.py    loading, qrels, sampling queries and corpus; your own JSONL pairs
  measurement/            how each row is measured
    timing.py             DocumentThroughput, SingleQueryLatency (p50/p95) and ConcurrentServing (QPS)
    metrics.py            nDCG@10, recall@k, MRR (BEIR definitions) with bootstrap CIs; fidelity to fp32
    cost.py               cost per million documents and per thousand queries from speed and an hourly price
  run/                    running a benchmark and what it writes
    benchmark.py          measuring every variant on every dataset; the models x precisions x datasets loop
    results.py            result rows, ratios, summary over datasets (means and peaks), tables, CSV / JSON
    checkpoint.py         --resume: continuing a stopped run; fp32 references kept on disk meanwhile
    log.py                timestamped progress lines and the run's .log file
  system/                 the machine
    device.py             choosing CUDA / MPS / CPU, freeing GPU memory
    environment.py        machine and software details stored with the results
tests/             one test file per module; no model download or GPU needed
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
