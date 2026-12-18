"""Benchmark sentence-embedding models across fp32 / bf16 / int8 on CPU.

Layers (each module has one responsibility):
  config      BenchmarkConfig dataclass and defaults
  arguments   CommandLineParser: argv -> BenchmarkConfig
  data        DataSource (JSONL, Natural Questions) -> EvaluationSet
  precision   Precision strategies: Fp32Precision, Bf16Precision, Int8Precision
  models      EmbeddingModel: load, encode, size
  timing      EncodingBenchmark: throughput and latency
  metrics     Ranking (recall, MRR), FidelityComparator (vs fp32 reference)
  results     ResultRow, COLUMNS, RelativeRatios
  runner      VariantEvaluator and BenchmarkRunner
  reporting   TableRenderer and ResultWriter
  cli         BenchmarkApp and main()

Run with:  python -m embedding_bench --help

This __init__ imports nothing, so the lightweight modules can be used without
the heavy ML dependencies.
"""
