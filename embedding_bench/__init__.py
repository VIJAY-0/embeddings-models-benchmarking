"""Benchmark sentence-embedding models at fp32 / fp16 / bf16 / int8 on CPU or GPU.

Run with:  python -m embedding_bench --help

  cli            arguments -> Config; download, run, show and save results
  config         Config dataclass and precision defaults
  catalog        the known models (Qwen3, Nemotron) and the settings each needs
  hub            model folders under models/ and downloading them from Hugging Face
  device         choosing CUDA / MPS / CPU, freeing GPU memory
  model          EmbeddingModel: load at a precision on a device, encode, size
  bidirectional  fix for Llama embedding models whose own code no longer attends bidirectionally
  data           evaluation pairs (JSONL or Natural Questions)
  metrics        recall@k, MRR, fidelity to the fp32 reference
  benchmark      timing and the models x precisions loop
  results        Result rows, ratios, table, CSV / JSON
  environment    machine and software details stored with the results

config, catalog, hub and cli import nothing heavy, so --help and argument errors work without torch.
"""
