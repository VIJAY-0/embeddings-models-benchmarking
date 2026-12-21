"""Tests for result rows, relative ratios, the summary, the console tables and the CSV/JSON files."""

import json
from dataclasses import fields
from datetime import datetime

import pytest

from embedding_bench.config import Config
from embedding_bench.run.results import (Result, add_ratios, render_summary, render_table, run_stem, summarize,
                                     write_results)

EXPECTED_COLUMNS = [
    "model", "precision", "dataset", "device", "dim", "size_mb", "size_ratio", "docs_per_sec", "docs_per_sec_std",
    "tokens_per_sec", "speedup", "latency_p50_ms", "latency_p95_ms", "qps", "concurrency", "peak_vram_mb",
    "cost_per_1m_docs_usd", "cost_per_1k_queries_usd", "ndcg@10", "ndcg@10_ci95", "recall@1", "recall@5",
    "recall@10", "recall@10_ci95", "mrr@10", "mrr@10_ci95", "cos_mean_vs_fp32", "cos_min_vs_fp32",
    "top10_overlap_vs_fp32", "error",
]


def _result(precision, size_mb=None, docs_per_sec=None, model="m", dataset="d"):
    result = Result(model, precision, dataset, "cpu")
    result.size_mb, result.docs_per_sec = size_mb, docs_per_sec
    return result


def test_csv_columns():
    assert list(Result("m", "fp32", "d", "cpu").record()) == EXPECTED_COLUMNS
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

    def test_baselines_are_per_dataset(self):
        results = [_result("fp32", 100.0, 10.0, dataset="x"), _result("fp32", 100.0, 40.0, dataset="y"),
                   _result("bf16", 50.0, 20.0, dataset="x"), _result("bf16", 50.0, 20.0, dataset="y")]
        add_ratios(results)
        assert results[2].speedup == pytest.approx(2.0)
        assert results[3].speedup == pytest.approx(0.5)

    def test_skips_rows_without_baseline_or_measurements(self):
        results = [_result("fp32"), _result("int8", size_mb=25.0)]  # failed baseline, partial variant
        add_ratios(results)
        assert results[0].size_ratio is None
        assert results[1].size_ratio is None and results[1].speedup is None


class TestSummary:
    def test_means_over_measured_datasets(self):
        results = [_result("fp32", dataset="x"), _result("fp32", dataset="y"), _result("fp32", dataset="z")]
        results[0].ndcg_at_10, results[1].ndcg_at_10 = 0.4, 0.6
        results[2].error = "OutOfMemoryError: ..."
        [row] = summarize(results)
        assert row["model"] == "m" and row["precision"] == "fp32"
        assert row["datasets"] == "2/3"
        assert row["ndcg@10"] == pytest.approx(0.5)
        assert row["speedup"] is None

    def test_serving_and_cost_are_averaged_and_peak_memory_is_maxed(self):
        results = [_result("fp32", dataset="x"), _result("fp32", dataset="y")]
        for result, qps, latency, cost, vram in zip(results, (10.0, 20.0), (4.0, 8.0), (0.2, 0.4), (1000.0, 3000.0)):
            result.ndcg_at_10, result.qps, result.latency_p95_ms = 0.5, qps, latency
            result.cost_per_1m_docs_usd, result.peak_vram_mb = cost, vram
        [row] = summarize(results)
        assert row["qps"] == pytest.approx(15.0)
        assert row["latency_p95_ms"] == pytest.approx(6.0)
        assert row["cost_per_1m_docs_usd"] == pytest.approx(0.3)
        assert row["peak_vram_mb"] == 3000.0  # the peak over datasets, not the mean

    def test_one_row_per_model_and_precision_in_order(self):
        results = [_result(p, model=m, dataset=d) for m in ("a", "b") for p in ("fp32", "bf16") for d in ("x", "y")]
        assert [(r["model"], r["precision"]) for r in summarize(results)] == [
            ("a", "fp32"), ("a", "bf16"), ("b", "fp32"), ("b", "bf16")]

    def test_table_uses_short_labels(self):
        results = [_result("fp32")]
        results[0].ndcg_at_10 = 0.5
        header = render_summary(summarize(results)).splitlines()[1]
        assert "ndcg@10" in header and "top10_ovl" in header and "datasets" in header


def test_table_has_labels_dashes_and_formatting():
    result = _result("fp32", docs_per_sec=12.345)
    lines = render_table([result]).splitlines()
    assert "docs_per_sec" in lines[1] and "ndcg@10" in lines[1] and "cos_mean" in lines[1]
    assert "12.3" in lines[3]  # values of 10 or more use one decimal place
    assert "-" in lines[3]     # unmeasured values show as a dash


def test_writes_csv_and_json(tmp_path):
    config = Config(out_dir=tmp_path, cache_dir=tmp_path)
    result = _result("fp32")
    result.recall_at_1, result.ndcg_at_10 = 0.5, 0.25
    datasets = [{"name": "d", "queries": 1, "documents": 2}]
    stem = run_stem(tmp_path, datetime(2026, 1, 2, 3, 4, 5))

    csv_path, json_path = write_results([result], config, {"cpu": "test"}, stem, datasets, [{"cpu": "later"}])

    assert csv_path.name == "benchmark_20260102-030405.csv"
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == ",".join(EXPECTED_COLUMNS)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["results"][0]["recall@1"] == 0.5
    assert payload["args"]["max_queries"] == config.max_queries
    assert payload["environment"] == {"cpu": "test"}
    assert payload["resumed_sessions"] == [{"cpu": "later"}]
    assert payload["datasets"] == datasets
    assert payload["summary"][0]["ndcg@10"] == 0.25
    assert sorted(p.name for p in tmp_path.iterdir()) == [csv_path.name, json_path.name]  # no temporary files left


def test_rewriting_replaces_the_files(tmp_path):
    stem, config = tmp_path / "run", Config(out_dir=tmp_path, cache_dir=tmp_path)
    write_results([_result("fp32")], config, {}, stem)
    _, json_path = write_results([_result("fp32"), _result("bf16")], config, {}, stem)
    assert len(json.loads(json_path.read_text(encoding="utf-8"))["results"]) == 2


def test_rows_read_back_from_json_are_equal():
    result = _result("fp32", 100.0, 10.0)
    result.ndcg_at_10, result.error = 0.5, None
    assert Result.from_record(json.loads(json.dumps(result.record()))) == result
