# Embedding model benchmark

Benchmarks sentence-embedding models at fp32, fp16, bf16 and int8 precision, on CPU or on an NVIDIA GPU.
For each model and precision it reports:

- **Speed:** documents per second and single-query latency
- **Size:** serialized state_dict size, and the ratio to fp32
- **Retrieval quality:** recall@1/5/10 and MRR@10
- **Fidelity:** cosine similarity of document embeddings to fp32, and top-10 overlap with fp32

## Models

By default every model in the catalog is benchmarked. Pick some with `--models <alias> ...`:

| Alias | Hugging Face id | Parameters |
|---|---|---|
| `qwen3-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | 0.6B |
| `qwen3-4b` | `Qwen/Qwen3-Embedding-4B` | 4B |
| `qwen3-8b` | `Qwen/Qwen3-Embedding-8B` | 7.6B |
| `nemotron-1b` | `nvidia/llama-nemotron-embed-1b-v2` | 1.2B |
| `nemotron-8b` | `nvidia/llama-embed-nemotron-8b` | 7.5B |

- All models come from Hugging Face. Before benchmarking, each requested model is downloaded into its own folder, for example `models/Qwen3-Embedding-8B/`. The step shows each download's size and checks free disk space first. About 42 GB for all five, since duplicate `.bin` weights are skipped when safetensors exist.
- A model that is already complete is only checked, not downloaded again, and an interrupted download resumes. If Hugging Face cannot be reached, existing copies are used. With `HF_HUB_OFFLINE=1`, nothing is checked online.
- `--download-only` downloads the models and exits, for example to fetch everything before a long GPU session. All five models are public, so no Hugging Face token is needed.
- Any other Hugging Face id or local folder also works with `--models`.
- Queries and documents are encoded with each model's own `query` / `document` prompts, as the model cards prescribe for retrieval.
- The two NVIDIA models run code from their Hugging Face repos (`trust_remote_code`). Both are pinned to the commit whose code was reviewed, in [embedding_bench/catalog.py](embedding_bench/catalog.py).
- `nemotron-8b`'s own code no longer makes attention bidirectional with transformers 4.53 or newer, so it would silently produce wrong embeddings. The benchmark replaces its forward pass with a fixed one ([embedding_bench/bidirectional.py](embedding_bench/bidirectional.py)). The fix is tested to match NVIDIA's own implementation in `nemotron-1b`.
- The NVIDIA models have their own licenses. Check them before using the models for anything beyond benchmarking.

## Run on any machine (one command)

```
python scripts/run_benchmark.py
```

This does the following:

1. Creates `.venv` if needed.
2. Installs torch: the CUDA build if an NVIDIA GPU is found (`nvidia-smi` works), otherwise the CPU build. Then it installs the pinned requirements.
3. Downloads every catalog model from Hugging Face into `models/` if not already there, then benchmarks them on the GPU if there is one.
4. Writes `results/benchmark_<time>.csv` and `.json`, rewritten after every model and precision so finished rows survive a crash. The JSON also records the machine: CPU, GPU, driver, memory, OS, AWS instance type, library versions, git commit and the exact command.

Options:

- `--models qwen3-0.6b nemotron-1b`: run only some models. `--list-models` shows the catalog.
- `--device cpu` or `--device cuda:1`: choose the device. The default, `auto`, uses the first CUDA GPU, then Apple MPS, else CPU.
- `--skip-install`: reuse an existing `.venv` as it is.
- `--torch-index https://download.pytorch.org/whl/cu134`: use a different CUDA build of torch. The default is cu132.
- Any `embedding_bench` option is passed through, for example `--num-pairs 200 --precisions fp16`.

## Running on an AWS GPU instance

1. Launch a GPU instance (see the table below) with an Ubuntu 24.04 image that has the NVIDIA driver, for example an AWS Deep Learning Base GPU AMI. `nvidia-smi` must work and report `CUDA Version: 13.0` or newer. Use a root volume of at least 100 GB: the five models are about 42 GB, and torch with CUDA is several GB more.
2. Copy or clone this project, then run:

   ```bash
   sudo apt-get install -y python3.12-venv      # if venv creation fails
   cd embeddings-models-benchmarking
   python3 scripts/run_benchmark.py --download-only          # optional: install and fetch the ~42 GB of models first
   nohup python3 scripts/run_benchmark.py > run.log 2>&1 &   # keeps running if SSH disconnects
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

When a variant runs out of GPU memory, its row records the error and the run continues. If the fp32 reference of a model fails, that model's other rows have no fidelity columns.

On GPU the default precisions are fp32 (the reference), fp16 and bf16. int8 here is PyTorch dynamic quantization, which only runs on CPU. Use `--device cpu --precisions int8` to measure it.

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
# Quick check: one small model, small sample, one repeat
.\.venv\Scripts\python.exe -m embedding_bench --models qwen3-0.6b --num-pairs 200 --repeats 1

# CPU run with int8
.\.venv\Scripts\python.exe -m embedding_bench --device cpu --models qwen3-0.6b --precisions int8

# Your own evaluation data: one {"query": ..., "document": ...} object per line
.\.venv\Scripts\python.exe -m embedding_bench --models qwen3-0.6b --data pairs.jsonl

.\.venv\Scripts\python.exe -m embedding_bench --list-models
.\.venv\Scripts\python.exe -m embedding_bench --help
```

Results are written to `results/` as a timestamped CSV and JSON. The `device` column shows where each row ran.

## Data

By default, queries and relevant answers come from the Natural Questions dataset
(`sentence-transformers/natural-questions`), downloaded on first use and cached by Hugging Face.
Each query's relevant document is its own answer, and the other sampled answers are distractors.

## Layout

```
scripts/run_benchmark.py   one-command setup (venv, torch build, requirements) and run; standard library only
embedding_bench/
  cli.py           arguments -> Config; download, run, show and save results
  config.py        Config dataclass and precision defaults
  catalog.py       the known models and the settings each needs
  hub.py           model folders under models/ and downloading them from Hugging Face
  device.py        choosing CUDA / MPS / CPU
  model.py         loading a model at a precision on a device; encoding; size
  bidirectional.py fix for nemotron-8b's attention
  data.py          evaluation pairs
  metrics.py       recall@k, MRR, fidelity to fp32
  benchmark.py     timing and the models x precisions loop
  results.py       result rows, ratios, table, CSV / JSON
  environment.py   machine details stored with the results
tests/             one test file per module; no model download or GPU needed
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
