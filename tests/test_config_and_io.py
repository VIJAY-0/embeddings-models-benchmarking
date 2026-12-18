"""Tests for configuration, argument parsing, data sources, timing, and output formatting."""

import json
from datetime import datetime

import numpy as np
import pytest

from embedding_bench.arguments import CommandLineParser
from embedding_bench.config import ALL_PRECISIONS, DEFAULT_MODELS, BenchmarkConfig
from embedding_bench.data import EvaluationSet, JsonlDataSource
from embedding_bench.reporting import ResultWriter, TableRenderer
from embedding_bench.results import ResultRow
from embedding_bench.timing import EncodingBenchmark


class TestBenchmarkConfig:
    def test_defaults_are_valid_and_run_fp32_first(self):
        cfg = BenchmarkConfig()
        assert cfg.models == list(DEFAULT_MODELS)
        assert cfg.run_precisions[0] == "fp32"
        assert sorted(cfg.run_precisions) == sorted(ALL_PRECISIONS)

    def test_fp32_is_not_duplicated_when_requested_explicitly(self):
        assert BenchmarkConfig(precisions=["fp32", "int8"]).run_precisions == ["fp32", "int8"]

    def test_rejects_unknown_precision(self):
        with pytest.raises(ValueError, match="unknown precision"):
            BenchmarkConfig(precisions=["fp16"])

    @pytest.mark.parametrize("field", ["num_pairs", "batch_size", "repeats", "latency_queries", "max_seq_length"])
    def test_rejects_non_positive_sizes(self, field):
        with pytest.raises(ValueError, match=field):
            BenchmarkConfig(**{field: 0})

    def test_rejects_empty_model_list(self):
        with pytest.raises(ValueError, match="model"):
            BenchmarkConfig(models=[])


class TestCommandLineParser:
    def test_maps_flags_to_config(self, tmp_path):
        cfg = CommandLineParser().parse([
            "--models", "a/b", "--precisions", "int8",
            "--num-pairs", "7", "--out-dir", str(tmp_path),
        ])
        assert cfg.models == ["a/b"]
        assert cfg.precisions == ["int8"]
        assert cfg.num_pairs == 7
        assert cfg.out_dir == tmp_path

    def test_invalid_value_exits_with_usage_error(self):
        with pytest.raises(SystemExit):
            CommandLineParser().parse(["--threads", "0"])


class TestEvaluationSet:
    def test_rejects_misaligned_lists(self):
        with pytest.raises(ValueError, match="must align"):
            EvaluationSet(queries=["q1", "q2"], documents=["d1"])

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="empty"):
            EvaluationSet(queries=[], documents=[])

    def test_from_pairs_splits_columns(self):
        evaluation = EvaluationSet.from_pairs([("q1", "d1"), ("q2", "d2")])
        assert evaluation.queries == ["q1", "q2"]
        assert evaluation.documents == ["d1", "d2"]
        assert len(evaluation) == 2


class TestJsonlDataSource:
    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "pairs.jsonl"
        path.write_text('{"query": "q1", "document": "d1"}\n\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
        assert JsonlDataSource(path).read_pairs(limit=10) == [("q1", "d1"), ("q2", "d2")]

    def test_stops_at_limit(self, tmp_path):
        path = tmp_path / "pairs.jsonl"
        path.write_text('{"query": "q1", "document": "d1"}\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
        assert JsonlDataSource(path).read_pairs(limit=1) == [("q1", "d1")]

    def test_accepts_byte_order_mark(self, tmp_path):
        path = tmp_path / "bom.jsonl"
        path.write_bytes('{"query": "q1", "document": "d1"}\n'.encode("utf-8-sig"))
        assert JsonlDataSource(path).read_pairs(limit=10) == [("q1", "d1")]

    def test_reports_missing_key_with_location(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"query": "q1"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"bad\.jsonl:1: missing key"):
            JsonlDataSource(path).read_pairs(limit=10)


class _FakeModel:
    """Stands in for EmbeddingModel: returns one-row embeddings and records nothing else."""

    def encode(self, texts):
        return np.ones((len(texts), 4))


class _FakeClock:
    """Advances by a fixed step on every call, so every timed section lasts exactly `step` seconds."""

    def __init__(self, step: float) -> None:
        self._now = 0.0
        self._step = step

    def __call__(self) -> float:
        self._now += self._step
        return self._now


class TestEncodingBenchmark:
    def test_throughput_is_documents_over_median_duration(self):
        bench = EncodingBenchmark(_FakeModel(), clock=_FakeClock(step=0.5))
        docs = [f"doc {i}" for i in range(10)]
        rate, embeddings = bench.throughput(docs, repeats=3)
        assert rate == pytest.approx(10 / 0.5)
        assert embeddings.shape == (10, 4)

    def test_latency_is_median_milliseconds(self):
        bench = EncodingBenchmark(_FakeModel(), clock=_FakeClock(step=0.5))
        assert bench.latency_ms(["q1", "q2", "q3"], sample_size=3) == pytest.approx(500.0)


class TestTableRenderer:
    def test_has_header_placeholders_and_formatting(self):
        row = ResultRow(model="m", precision="fp32")
        row.docs_per_sec = 12.345
        lines = TableRenderer().render([row]).splitlines()
        assert "docs_per_sec" in lines[1]
        assert "12.3" in lines[3]  # values of 10 or more use one decimal place
        assert "-" in lines[3]     # unmeasured values are shown as a dash


class TestResultWriter:
    def test_writes_csv_and_json(self, tmp_path):
        cfg = BenchmarkConfig(out_dir=tmp_path, cache_dir=tmp_path)
        row = ResultRow(model="m", precision="fp32")
        row.recall_at_1 = 0.5

        csv_path, json_path = ResultWriter(tmp_path).write([row], cfg, datetime(2026, 1, 2, 3, 4, 5))

        assert csv_path.name == "benchmark_20260102-030405.csv"
        assert "recall@1" in csv_path.read_text(encoding="utf-8").splitlines()[0]
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["results"][0]["recall@1"] == 0.5
        assert payload["args"]["num_pairs"] == cfg.num_pairs
