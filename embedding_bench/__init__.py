"""Benchmark sentence-embedding models at fp32 / fp16 / bf16 / int8 on CPU or GPU.

Run with:  python -m embedding_bench --help

  cli            arguments -> Config; download, run, show and save results
  config         Config dataclass and precision defaults
  catalog        the known models (Qwen3, Nemotron) and the settings each needs
  hub            model folders under models/ and downloading them from Hugging Face
  device         choosing CUDA / MPS / CPU, freeing GPU memory
  model          EmbeddingModel: load at a precision on a device, encode, size
  bidirectional  fix for Llama embedding models whose own code no longer attends bidirectionally
  dataset_catalog the evaluation datasets (BEIR / MTEB collections, Natural Questions), pinned
  data           evaluation sets: loading, qrels, sampling; your own JSONL pairs
  metrics        nDCG@10, recall@k, MRR (BEIR definitions) with bootstrap CIs; fidelity to fp32
  timing         DocumentThroughput, SingleQueryLatency (p50/p95) and ConcurrentServing (QPS)
  cost           cost per million documents and per thousand queries from speed and an hourly price
  benchmark      measuring every variant on every dataset; the models x precisions x datasets loop
  results        Result rows, ratios, summary over datasets, tables, CSV / JSON (rewritten after every row)
  checkpoint     --resume: continuing a stopped run, fp32 references kept on disk meanwhile
  runlog         timestamped progress lines and the run's .log file
  environment    machine and software details stored with the results

config, catalog, dataset_catalog, hub and cli import nothing heavy, so --help and argument errors work without torch.
"""
