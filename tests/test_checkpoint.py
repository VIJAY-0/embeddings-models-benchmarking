"""Tests for continuing a stopped run: finding it, checking its settings, and the fp32 references on disk."""

import json
from dataclasses import replace

import numpy as np
import pytest

from embedding_bench.config import Config
from embedding_bench.data.evaluation_sets import EvaluationSet
from embedding_bench.measurement.metrics import Ranking, Reference
from embedding_bench.run.checkpoint import ReferenceStore, find_previous, load_previous, settings_differences
from embedding_bench.run.results import Result, write_results

CONFIG = Config(models=("m",), precisions=("fp32", "fp16"), device="cuda:0", datasets=("scifact",))


def _save_run(path_stem, config=CONFIG, rows=()):
    write_results(list(rows), config, {"gpus": ["T4"]}, path_stem)
    return path_stem.with_suffix(".json")


def test_latest_is_the_most_recent_run(tmp_path):
    for name in ("benchmark_20261219-090000", "benchmark_20261219-100000"):
        _save_run(tmp_path / name)
    assert find_previous("latest", tmp_path).name == "benchmark_20261219-100000.json"
    assert find_previous("latest", tmp_path / "empty") is None


def test_a_named_run_may_be_given_by_its_csv(tmp_path):
    json_path = _save_run(tmp_path / "benchmark_20261219-090000")
    assert find_previous(str(json_path.with_suffix(".csv")), tmp_path) == json_path
    with pytest.raises(ValueError, match="no results file"):
        find_previous(str(tmp_path / "missing.json"), tmp_path)


def test_a_previous_run_gives_back_its_finished_rows(tmp_path):
    done, failed = Result("m", "fp32", "scifact", "cuda:0", ndcg_at_10=0.7), Result("m", "fp16", "scifact", "cuda:0",
                                                                                    error="OutOfMemoryError: ...")
    previous = load_previous(_save_run(tmp_path / "run", rows=[done, failed]))
    assert previous.finished == [done]  # failed rows are run again
    assert previous.stem == tmp_path / "run"
    assert settings_differences(CONFIG, previous) == []


def test_other_settings_are_reported(tmp_path):
    previous = load_previous(_save_run(tmp_path / "run"))
    differences = settings_differences(replace(CONFIG, max_docs=5000, device="cpu"), previous)
    assert differences == ["device: 'cuda:0' -> 'cpu'", "max_docs: 10000 -> 5000"]
    assert settings_differences(replace(CONFIG, cache_dir=tmp_path, threads=2), previous) == []  # not run settings


def test_serving_and_cost_settings_are_reported(tmp_path):
    previous = load_previous(_save_run(tmp_path / "run"))
    differences = settings_differences(replace(CONFIG, concurrency=4, hourly_cost=1.86), previous)
    assert differences == ["concurrency: 8 -> 4", "hourly_cost: None -> 1.86"]


class TestReferenceStore:
    def _evaluation(self, documents=("d0", "d1", "d2")):
        return EvaluationSet("scifact", queries=["q0", "q1"], documents=list(documents), relevant=[{0: 1}, {1: 2}])

    def _reference(self, evaluation):
        embeddings = np.eye(3, dtype=np.float32)
        return Reference(embeddings, Ranking(np.array([[0, 1], [1, 2]]), evaluation.relevant))

    def test_saves_and_loads(self, tmp_path):
        store, evaluation = ReferenceStore(tmp_path / "refs"), self._evaluation()
        store.save("Org/Model-1B", evaluation, self._reference(evaluation))
        loaded = store.load("Org/Model-1B", evaluation)
        np.testing.assert_array_equal(loaded.doc_embeddings, np.eye(3))
        np.testing.assert_array_equal(loaded.ranking.indices, [[0, 1], [1, 2]])
        assert store.load("Other/Model", evaluation) is None

    def test_ignores_a_reference_made_from_other_data(self, tmp_path):
        store = ReferenceStore(tmp_path / "refs")
        store.save("m", self._evaluation(), self._reference(self._evaluation()))
        assert store.load("m", self._evaluation(documents=("d0", "d1", "changed"))) is None

    def test_drop_removes_one_models_references(self, tmp_path):
        store, evaluation = ReferenceStore(tmp_path / "refs"), self._evaluation()
        for model in ("a", "b"):
            store.save(model, evaluation, self._reference(evaluation))
        store.drop("a")
        assert store.load("a", evaluation) is None and store.load("b", evaluation) is not None
        store.drop("b")
        assert not (tmp_path / "refs").exists()


def test_settings_round_trip_through_the_json(tmp_path):
    """What the CLI records (concrete precisions and datasets) compares equal after being saved."""
    config = replace(CONFIG, data=tmp_path / "pairs.jsonl", max_docs=None)
    payload = json.loads(_save_run(tmp_path / "run", config).read_text(encoding="utf-8"))
    assert payload["args"]["datasets"] == ["scifact"]
    assert settings_differences(config, load_previous(tmp_path / "run.json")) == []
