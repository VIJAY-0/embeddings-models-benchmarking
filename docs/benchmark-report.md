# Benchmark: Qwen3-Embedding-0.6B at three precisions

**Written for:** team members who need the results, not the code.

## What I tested

I ran the [Qwen3-Embedding-0.6B model](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) at three precisions. Lower precision means a smaller file, but it can change the results.

- **fp32** (32-bit): the reference
- **bf16** (16-bit)
- **int8** (8-bit)

I used 1000 real questions and answers from the [Natural Questions dataset](https://huggingface.co/datasets/sentence-transformers/natural-questions). For each question, the model had to find its answer among the 1000 answers. Everything ran on a CPU, not a GPU.

## Results

| Precision | Size | Speed | Finds the right answer in top 10 | How close to fp32 |
|---|---|---|---|---|
| fp32 | 2.4 GB | 1.55 docs/sec | 99.2% | reference |
| bf16 | 1.2 GB (half) | 0.29 docs/sec (5x slower) | 99.0% | 98% of top-10 results match |
| int8 | 1.1 GB (less than half) | 2.50 docs/sec (faster) | 91.3% | 37% of top-10 results match |

"Finds the right answer in top 10" is recall@10. "How close to fp32" is the share of the top 10 results that match the fp32 model's results.

## Key findings

- **bf16 keeps the quality.** It halves the size and loses almost nothing in accuracy. The cost is speed on this CPU.
- **int8 loses quality.** It is the smallest and fastest, but it returns different results for most questions. Accuracy falls from 99% to 91%, and the closeness to fp32 falls to 37%.
- **Pick the format on accuracy first.** Test any reduced format on your own data before using it.

## Why it is slow

- **Long documents.** The answers average 152 tokens. Some are cut at the 256-token limit. Longer input takes more time.
- **No bf16 support on this CPU.** The i5-12400F cannot do bf16 maths directly, so bf16 runs slower than fp32.
- **Low free memory.** About 2.5 GB of RAM was free during the run, which may have slowed it. I have not confirmed this.

## Why int8 is smaller than bf16 but faster

- **Size:** int8 stores the main weights in one byte each. But the large word-lookup table stays at full size, so int8 is not a quarter of fp32.
- **Speed:** this CPU handles int8 maths well, so the layers that use int8 run faster. Only some parts of the model use int8, so the gain is about 1.6x.

## Limits of this test

- It uses a sample of 1000 questions, with a small pool of answers. The scores are not comparable to published results.
- It uses one model and one CPU. Results on other hardware will differ.
- The speed numbers apply to this CPU and these document lengths only.

## Next steps

1. Run the speed test on a CPU with bf16 support, or on a GPU.
2. Run the test on your own questions and documents, using `--data`.

## Machine specs

| Item | Value |
|---|---|
| Operating system | Windows 11 Pro (build 10.0.26300) |
| CPU | Intel Core i5-12400F |
| CPU instructions | AVX2, with no bf16 support |
| Memory | 15.8 GB total. About 2.5 GB free when checked after the run |
| GPU | NVIDIA GeForce GT 610. Not used, because PyTorch cannot use CUDA on it |
| Python | 3.12.4 |
| Libraries | torch 2.16.0 (CPU build), transformers 4.57.6, sentence-transformers 5.7.0 |

All runs were on the CPU.

## How to run it

```powershell
.\.venv\Scripts\python.exe -m embedding_bench --models models/Qwen3-Embedding-0.6B
```

Results are written to `results/` (not in git).
