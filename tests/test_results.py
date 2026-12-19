"""Tests for result rows, relative ratios, the console table and the CSV/JSON files."""

import json
from dataclasses import fields
from datetime import datetime

import pytest

from embedding_bench.config import Config
from embedding_bench.results import Result, add_ratios, render_table, write_results

EXPECTED_COLUMNS = [
    "model", "precision", "device", "dim", "size_mb", "size_ratio", "docs_per_sec", "speedup", "latency_ms",
    "recall@1", "recall@5", "recall@10", "mrr@10", "cos_mean_vs_fp32", "cos_min_vs_fp32",
    "top10_overlap_vs_fp32", "error",
]


def _result(precision, size_mb=None, docs_per_sec=None, model="m"):
    result = Result(model, precision, "cpu")
    result.size_mb, result.docs_per_sec = size_mb, docs_per_sec
    return result


def test_csv_columns_are_unchanged():
    assert list(Result("m", "fp32", "cpu").record()) == EXPECTED_COLUMNS
    assert len(fields(Result)) == len(EXPECTED_COLUMNS)


class TestAddRatios:
    def test_uses_the_fp32_baseline(self):
        results = [_result("fp32", 100.0, 10.0), _result("int8", 25.0, 30.0)]
        add_ratios(results)
        assert results[0].size_ratio == pytest.approx(1.0)
        assert results[1].size_ratio == pytest.approx(0.25)
        assert results[1].speedup == pytest.approx(3.0)

    def test_baselines_are_per_model(self):
        results = [_result("fp32", 100.0, 10.0, "a"), _result("fp32", 50.0, 5.0, "b"), _result("bf16", 25.0, 10.0, "b")]
        add_ratios(results)
        assert results[2].size_ratio == pytest.approx(0.5)
        assert results[2].speedup == pytest.approx(2.0)

    def test_skips_rows_without_baseline_or_measurements(self):
        results = [_result("fp32"), _result("int8", size_mb=25.0)]  # failed baseline, partial variant
        add_ratios(results)
        assert results[0].size_ratio is None
        assert results[1].size_ratio is None and results[1].speedup is None


def test_table_has_labels_dashes_and_formatting():
    result = _result("fp32", docs_per_sec=12.345)
    lines = render_table([result]).splitlines()
    assert "docs_per_sec" in lines[1] and "recall@1" in lines[1] and "cos_mean" in lines[1]
    assert "12.3" in lines[3]  # values of 10 or more use one decimal place
    assert "-" in lines[3]     # unmeasured values show as a dash


def test_writes_csv_and_json(tmp_path):
    config = Config(out_dir=tmp_path, cache_dir=tmp_path)
    result = _result("fp32")
    result.recall_at_1 = 0.5

    csv_path, json_path = write_results([result], config, {"cpu": "test"}, tmp_path, datetime(2026, 1, 2, 3, 4, 5))

    assert csv_path.name == "benchmark_20260102-030405.csv"
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == ",".join(EXPECTED_COLUMNS)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["results"][0]["recall@1"] == 0.5
    assert payload["args"]["num_pairs"] == config.num_pairs
    assert payload["environment"] == {"cpu": "test"}
