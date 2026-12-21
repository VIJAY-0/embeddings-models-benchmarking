"""Tests for timing, per-dataset measurement and the benchmark loop, with a fake model and clock."""

import numpy as np
import pytest

from embedding_bench.config import Config
from embedding_bench.data.evaluation_sets import EvaluationSet
from embedding_bench.models.embedding_model import EmbeddingModel
from embedding_bench.run import benchmark
from embedding_bench.run.benchmark import encode_with_progress, measure, run_benchmark
from embedding_bench.run.checkpoint import ReferenceStore
from embedding_bench.run.results import Result


class FakeModel:
    """Embeds "q3" and "d3" alike, as the 3rd unit vector, so query i retrieves document i.
    Records the size of every document batch it encodes."""

    def __init__(self, noise: float = 0.0) -> None:
        self.noise = noise
        self.document_batches: list[int] = []

    def _embed(self, texts):
        emb = np.zeros((len(texts), 16))
        emb[np.arange(len(texts)), [int(t[1:]) for t in texts]] = 1.0
        emb[:, -1] += self.noise
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    def encode_documents(self, texts):
        self.document_batches.append(len(texts))
        return self._embed(texts)

    def encode_queries(self, texts):
        return self._embed(texts)

    def count_tokens(self, texts):
        return sum(len(text) for text in texts)

    def size_mb(self):
        return 100.0 if self.noise == 0 else 50.0


class FakeClock:
    """Advances by a fixed step on every call, so every timed section lasts exactly `step` seconds."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _evaluation(name="s", n=4, extra_docs=0):
    pairs = [(f"q{i}", f"d{i}") for i in range(n + extra_docs)]
    return EvaluationSet.from_pairs(name, pairs, num_queries=n)


CONFIG = Config(repeats=1, latency_queries=2)


def test_fp32_measures_quality_serving_and_is_its_own_reference():
    result = Result("m", "fp32", "s", "cpu")
    reference = measure(FakeModel(), result, _evaluation(), CONFIG, reference=None)
    assert result.dim == 16
    assert result.ndcg_at_10 == pytest.approx(1.0)
    assert result.ndcg_at_10_ci95 == 0.0  # every query scores 1.0, so the interval is empty
    assert result.recall_at_1 == 1.0 and result.mrr_at_10 == 1.0
    assert result.cos_mean_vs_fp32 == pytest.approx(1.0) and result.top10_overlap_vs_fp32 == 1.0
    assert result.docs_per_sec > 0 and result.docs_per_sec_std is None  # repeats=1
    assert result.tokens_per_sec > 0  # FakeModel: 2 tokens per document
    assert result.latency_p50_ms > 0 and result.latency_p95_ms >= result.latency_p50_ms
    assert result.qps > 0 and result.concurrency == 2  # min(8 clients, 2 requests)
    assert reference.doc_embeddings.shape == (4, 16)


def test_other_precisions_are_compared_with_the_reference():
    reference = measure(FakeModel(), Result("m", "fp32", "s", "cpu"), _evaluation(), CONFIG, reference=None)
    result = Result("m", "bf16", "s", "cpu")
    measure(FakeModel(noise=0.5), result, _evaluation(), CONFIG, reference)
    assert result.cos_mean_vs_fp32 < 1.0


def test_without_a_reference_there_is_no_fidelity():
    result = Result("m", "bf16", "s", "cpu")
    measure(FakeModel(), result, _evaluation(), CONFIG, reference=None)
    assert result.cos_mean_vs_fp32 is None and result.recall_at_1 == 1.0


def test_speed_is_timed_on_a_sample_and_quality_uses_the_whole_corpus():
    model, result = FakeModel(), Result("m", "fp32", "s", "cpu")
    reference = measure(model, result, _evaluation(n=4, extra_docs=6), Config(repeats=2, timing_docs=3), None)
    assert model.document_batches == [3, 3, 3, 7]  # warm-up, two timed repeats, then the documents not timed
    np.testing.assert_array_equal(reference.doc_embeddings, FakeModel().encode_documents([f"d{i}" for i in range(10)]))
    assert result.recall_at_1 == 1.0


def test_a_small_corpus_is_encoded_only_for_the_timing():
    model = FakeModel()
    measure(model, Result("m", "fp32", "s", "cpu"), _evaluation(n=4), Config(repeats=2, timing_docs=10), None)
    assert model.document_batches == [4, 4, 4]


def test_encoding_with_progress_goes_longest_first_and_keeps_order(monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "PROGRESS_CHUNK", 3)
    encoded, model = [], FakeModel()
    texts = [f"d{i}" for i in range(12)]  # "d10" and "d11" are the longest

    def encode(batch):
        encoded.extend(batch)
        return model.encode_documents(batch)
    embeddings = encode_with_progress(encode, texts, "documents", clock=FakeClock(60.0))

    assert model.document_batches == [3, 3, 3, 3]
    assert encoded[:2] == ["d10", "d11"]
    np.testing.assert_array_equal(embeddings, FakeModel().encode_documents(texts))  # given order
    assert "documents: 12/12" in capsys.readouterr().out


class TestRunBenchmark:
    CONFIG = Config(models=("good", "broken"), precisions=("bf16",), device="cpu", repeats=1, latency_queries=2)

    @pytest.fixture(autouse=True)
    def fake_loading(self, monkeypatch):
        def load(name, precision, config):
            if name == "broken":
                raise RuntimeError("cannot load")
            return FakeModel(noise=0.0 if precision == "fp32" else 0.5)
        monkeypatch.setattr(EmbeddingModel, "load", staticmethod(load))

    def test_one_row_per_model_precision_and_dataset(self):
        saved = []
        results = run_benchmark(self.CONFIG, [_evaluation("x"), _evaluation("y")], on_result=lambda r: saved.append(len(r)))
        assert [(r.model, r.precision, r.dataset) for r in results] == [
            (m, p, d) for m in ("good", "broken") for p in ("fp32", "bf16") for d in ("x", "y")]
        assert saved == list(range(1, 9))  # saved after every row

        good_bf16 = results[2]
        assert good_bf16.error is None and good_bf16.size_ratio == pytest.approx(0.5)
        assert good_bf16.cos_mean_vs_fp32 < 1.0  # compared with the fp32 reference on the same dataset
        assert good_bf16.peak_vram_mb is None  # CPU device
        assert all(r.error == "RuntimeError: cannot load" and r.ndcg_at_10 is None for r in results[4:])

    def test_costs_are_filled_when_an_hourly_price_is_given(self):
        config = Config(models=("good",), precisions=("fp32",), device="cpu", repeats=1, latency_queries=2,
                        concurrency=2, hourly_cost=1.80)
        [result] = run_benchmark(config, [_evaluation("x")])
        assert result.cost_per_1m_docs_usd > 0 and result.cost_per_1k_queries_usd > 0

    def test_continuing_skips_finished_rows_and_reruns_the_rest(self, monkeypatch):
        loads = []
        monkeypatch.setattr(EmbeddingModel, "load", staticmethod(
            lambda name, precision, config: loads.append((name, precision)) or FakeModel()))
        config = Config(models=("good",), precisions=("bf16",), device="cpu", repeats=1, latency_queries=2)
        evaluations = [_evaluation("x"), _evaluation("y")]
        first = run_benchmark(config, evaluations)

        loads.clear()
        finished = [first[0], first[1], first[2]]  # the session stopped before ("good", "bf16", "y")
        results = run_benchmark(config, evaluations, finished=finished)

        assert loads == [("good", "bf16")]  # fp32 is complete, so it is not even loaded
        assert [r.key for r in results] == [r.key for r in first]  # in run order
        assert results[:3] == finished

    def test_a_later_session_compares_with_the_fp32_reference_kept_on_disk(self, tmp_path):
        config = Config(models=("good",), precisions=("bf16",), device="cpu", repeats=1, latency_queries=2)
        store = ReferenceStore(tmp_path / "refs")
        stop = RuntimeError("session lost")

        def save_until_fp32_is_done(results):
            if len(results) == 1:
                raise stop
        with pytest.raises(RuntimeError):
            run_benchmark(config, [_evaluation("x")], on_result=save_until_fp32_is_done, references=store)
        fp32 = Result("good", "fp32", "x", "cpu", size_mb=100.0, docs_per_sec=1.0)

        [_, bf16] = run_benchmark(config, [_evaluation("x")], finished=[fp32], references=store)

        assert bf16.cos_mean_vs_fp32 < 1.0 and bf16.top10_overlap_vs_fp32 == 1.0
        assert not (tmp_path / "refs").exists()  # deleted once the model is done

    def test_references_are_kept_while_a_row_failed_so_a_rerun_still_gets_fidelity(self, tmp_path, monkeypatch):
        config = Config(models=("good",), precisions=("bf16",), device="cpu", repeats=1, latency_queries=2)
        store = ReferenceStore(tmp_path / "refs")

        def load_only_fp32(name, precision, config):
            if precision != "fp32":
                raise RuntimeError("out of memory")
            return FakeModel()
        monkeypatch.setattr(EmbeddingModel, "load", staticmethod(load_only_fp32))
        first = run_benchmark(config, [_evaluation("x")], references=store)
        assert first[1].error == "RuntimeError: out of memory"
        assert (tmp_path / "refs").exists()

        monkeypatch.setattr(EmbeddingModel, "load", staticmethod(lambda name, precision, config: FakeModel(noise=0.5)))
        [_, bf16] = run_benchmark(config, [_evaluation("x")], finished=[first[0]], references=store)

        assert bf16.error is None and bf16.cos_mean_vs_fp32 < 1.0
        assert not (tmp_path / "refs").exists()  # every row has succeeded now

    def test_an_unreadable_reference_only_costs_the_fidelity_columns(self, tmp_path):
        config = Config(models=("good",), precisions=("bf16",), device="cpu", repeats=1, latency_queries=2)
        store = ReferenceStore(tmp_path / "refs")
        store.directory.mkdir()
        store._path("good", "x").write_bytes(b"PK\x03\x04 cut off by a lost session")
        fp32 = Result("good", "fp32", "x", "cpu", size_mb=100.0, docs_per_sec=1.0)

        [_, bf16] = run_benchmark(config, [_evaluation("x")], finished=[fp32], references=store)

        assert bf16.error is None and bf16.ndcg_at_10 is not None and bf16.cos_mean_vs_fp32 is None

    def test_a_failed_save_is_retried_after_the_next_row_and_does_not_stop_the_run(self, capsys):
        saved = []

        def save(results):
            if len(results) == 2:
                raise PermissionError("benchmark.csv is open in another program")
            saved.append(len(results))
        results = run_benchmark(self.CONFIG, [_evaluation("x"), _evaluation("y")], on_result=save)

        assert len(results) == 8 and saved == [1, 3, 4, 5, 6, 7, 8]
        assert "could not save the results (PermissionError" in capsys.readouterr().out

    def test_a_failing_dataset_does_not_stop_the_others(self):
        bad = EvaluationSet("bad", queries=["q99"], documents=["d0"], relevant=[{0: 1}])  # "q99" cannot be embedded
        results = run_benchmark(Config(models=("good",), precisions=("fp32",), device="cpu", repeats=1),
                                [bad, _evaluation("ok")])
        assert results[0].dataset == "bad" and results[0].error.startswith("IndexError")
        assert results[1].dataset == "ok" and results[1].error is None and results[1].ndcg_at_10 == pytest.approx(1.0)
