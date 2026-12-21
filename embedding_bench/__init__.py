"""Benchmark sentence-embedding models at fp32 / fp16 / bf16 / int8 on CPU or GPU.

Run with:  python -m embedding_bench --help

  cli                         arguments -> Config; download, run, show and save results
  config                      Config dataclass and precision defaults

  models/                     what is benchmarked
    catalog                   the known models (Qwen3, Nemotron) and the settings each needs
    hub                       model folders under models/ and downloading them from Hugging Face
    embedding_model           EmbeddingModel: load at a precision on a device, encode, size
    bidirectional             fix for Llama embedding models whose own code no longer attends bidirectionally
  data/                       what it is evaluated on
    catalog                   the evaluation datasets (BEIR / MTEB collections, Natural Questions), pinned
    evaluation_sets           evaluation sets: loading, qrels, sampling; your own JSONL pairs
  measurement/                how each row is measured
    timing                    DocumentThroughput, SingleQueryLatency (p50/p95) and ConcurrentServing (QPS)
    metrics                   nDCG@10, recall@k, MRR (BEIR definitions) with bootstrap CIs; fidelity to fp32
    cost                      cost per million documents and per thousand queries from speed and an hourly price
  run/                        running a benchmark and what it writes
    benchmark                 measuring every variant on every dataset; the models x precisions x datasets loop
    results                   Result rows, ratios, summary over datasets, tables, CSV / JSON (rewritten after every row)
    checkpoint                --resume: continuing a stopped run, fp32 references kept on disk meanwhile
    log                       timestamped progress lines and the run's .log file
  system/                     the machine
    device                    choosing CUDA / MPS / CPU, freeing GPU memory
    environment               machine and software details stored with the results

config, models.catalog, models.hub, data.catalog and cli import nothing heavy, so --help and argument errors
work without torch.
"""
