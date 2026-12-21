# Benchmark: three embedding models at three precisions on a GPU

## What was tested

Three models — [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) and [Nemotron 1B](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2) — at fp32 (reference), fp16 and bf16.

Nine retrieval datasets: Natural Questions, plus BEIR/MTEB MS MARCO, HotpotQA, FiQA, SciFact, NFCorpus, SCIDocs, ArguAna and Quora. Each used up to 1,000 queries and 10,000 documents (7,271 queries and 76,995 documents in total), with 256-token inputs, on one NVIDIA L40S. Scores are not comparable to published results; speeds and costs are specific to this setup and in-process serving.

## Results

| Model | Precision | Size | Speed | nDCG@10 | Top-10 match vs fp32 |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | fp32 | 2.4 GB | 216.4 docs/s | 0.7097 | reference |
| Qwen3-Embedding-0.6B | fp16 | 1.2 GB | 508.0 docs/s (2.3x) | 0.7097 | 99.7% |
| Qwen3-Embedding-0.6B | bf16 | 1.2 GB | 513.2 docs/s (2.4x) | 0.7099 | 98.1% |
| Qwen3-Embedding-8B | fp32 | 30.3 GB | 19.9 docs/s | 0.7690 | reference |
| Qwen3-Embedding-8B | fp16 | 15.1 GB | 100.1 docs/s (5.0x) | 0.7690 | 99.8% |
| Qwen3-Embedding-8B | bf16 | 15.1 GB | 100.5 docs/s (5.1x) | 0.7688 | 98.6% |
| Nemotron 1B | fp32 | 4.9 GB | 126.9 docs/s | 0.7276 | reference |
| Nemotron 1B | fp16 | 2.5 GB | 605.2 docs/s (4.8x) | 0.7277 | 99.8% |
| Nemotron 1B | bf16 | 2.5 GB | 617.7 docs/s (4.9x) | 0.7278 | 98.8% |

Serving and cost:

| Model | Precision | Peak GPU memory | Query p50 | QPS at 8 clients | Cost per 1M docs | Cost per 1k queries |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | fp32 | 4.7 GB | 29.0 ms | 15.1 | $3.56 | $0.0150 |
| Qwen3-Embedding-0.6B | fp16 | 2.4 GB | 32.1 ms | 14.6 | $1.13 | $0.0166 |
| Qwen3-Embedding-0.6B | bf16 | 2.4 GB | 31.7 ms | 14.6 | $1.12 | $0.0164 |
| Qwen3-Embedding-8B | fp32 | 34.6 GB | 68.4 ms | 11.3 | $41.85 | $0.0353 |
| Qwen3-Embedding-8B | fp16 | 17.3 GB | 41.1 ms | 11.5 | $8.70 | $0.0212 |
| Qwen3-Embedding-8B | bf16 | 17.3 GB | 41.4 ms | 11.4 | $8.50 | $0.0214 |
| Nemotron 1B | fp32 | 6.1 GB | 15.5 ms | 31.9 | $6.39 | $0.0080 |
| Nemotron 1B | fp16 | 3.1 GB | 15.6 ms | 31.4 | $1.24 | $0.0080 |
| Nemotron 1B | bf16 | 3.1 GB | 15.4 ms | 31.4 | $1.20 | $0.0079 |

## Metrics

**nDCG@10** measures top-10 ranking quality, from 0 to 1. **Top-10 match** is overlap with the fp32 top 10. Speed, quality, latency, throughput and cost are averaged over the 9 datasets; peak GPU memory is the maximum. Cost uses $1.86/hour, with documents from encoding speed and queries from p50 latency.

## Key findings

- **16-bit preserves quality:** mean nDCG@10 is within 0.0003 of fp32, with 98.1-99.8% top-10 overlap.
- **16-bit is faster and smaller:** about half the weights and memory, and 2.3-5.1x encoding speed. fp16 and bf16 run at similar speeds.
- **Qwen3-8B has the best quality (0.769);** Nemotron 1B is best for serving (15.5 ms, 31 QPS, $0.008 per 1k queries) at 0.728.

## Conclusions

**Nemotron 1B at fp16 or bf16 is the best value.** It is within 0.04 nDCG@10 of Qwen3-8B (0.728 vs 0.769), costs $1.20-1.24 per 1M documents, and is fastest and cheapest for serving.

- **Qwen3-Embedding-8B:** highest quality (0.769), at about 7x the document cost and 17.3 GB of GPU memory.
- **Qwen3-Embedding-0.6B:** lowest document cost ($1.12-1.13 per 1M) and memory (2.4 GB), at 0.710 quality.
- **Precision:** use fp16 or bf16 for all three models — half the memory, much faster, no meaningful quality loss.

## GPU usage and consumption

| Metric | Mean | Median | Peak |
|---|---|---|---|
| GPU utilization | 96.1% | 100% | 100% |
| GPU memory used | 26.0 GB | 34.6 GB | 35.4 GB of 46.1 GB |
| GPU power draw | 336.4 W | 348.0 W | 388.0 W |
| GPU temperature | 74.9 °C | 76 °C | 87 °C |

The GPU was active 99% of the time and consumed about 1.14 kWh. CPU usage averaged 27%; memory use averaged 5.4 GB (peak 7.1 GB).

## Process insights

- **Serving is overhead-bound.** Single-query p50 is flat across precisions for Qwen3-0.6B (29-32 ms) and Nemotron 1B (~15.5 ms); only Qwen3-8B improves (68 to 41 ms). With 8 clients, requests wait 250-700 ms each (10-18x the single-query p50) and total throughput is 11-32 QPS. On 16-bit 8B and 1B models, GPU utilization falls to 19-36% and CPU rises to ~60%, versus 96% GPU during document encoding: concurrency adds waiting, not batching.
- **VRAM is not the constraint.** Peak use is 35.4 GB of 46.1 GB (77%), only during 8B fp32; 16-bit 8B peaks at 17.3 GB and 1B at 3.1-6.1 GB.
- **Document encoding dominates runtime.** 8B fp32 takes about 2h9m, over half the benchmark time; query encoding and ranking are about 3%. Model loading takes 1-33 s, except 8B fp32 at 2m18s.

## Machine specs

| Item | Value |
|---|---|
| Operating system | Amazon Linux 2023 (kernel 6.12.120-145.220.amzn2023.x86_64) |
| Cloud instance | AWS EC2 g6e.xlarge, us-east-1, $1.86/hour |
| CPU | AMD EPYC 7R13, 4 cores, AVX2 |
| Memory | 30.9 GB total |
| GPU | NVIDIA L40S, 46 GB (44.4 GB usable), driver 595.112.13, CUDA 13.2 |
| Python | 3.12.16 |
| Libraries | torch 2.16.0+cu132, transformers 4.57.6, sentence-transformers 5.7.0, accelerate 1.16.0, huggingface_hub 0.36.2 |

## How to run it

```bash
python -m embedding_bench --device cuda \
  --models qwen3-0.6b qwen3-8b nemotron-1b \
  --precisions fp32 fp16 bf16 --hourly-cost 1.86 --concurrency 8
```
