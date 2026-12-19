"""Tests for timing and per-variant measurement, with a fake model and clock."""

import numpy as np
import pytest

from embedding_bench.benchmark import latency_ms, measure, throughput
from embedding_bench.config import Config
from embedding_bench.data import EvaluationSet
from embedding_bench.results import Result


class FakeModel:
    """Embeds text i of a list as the i-th unit vector, so query i retrieves document i."""

    def __init__(self, noise: float = 0.0) -> None:
        self.noise = noise

    def encode_documents(self, texts):
        emb = np.eye(len(texts), 8)
        emb[:, -1] += self.noise
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    encode_queries = encode_documents


class FakeClock:
    """Advances by a fixed step on every call, so every timed section lasts exactly `step` seconds."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_throughput_is_documents_over_median_duration():
    rate, embeddings = throughput(FakeModel(), [f"doc {i}" for i in range(4)], repeats=3, clock=FakeClock(0.5))
    assert rate == pytest.approx(4 / 0.5)
    assert embeddings.shape == (4, 8)


def test_latency_is_median_milliseconds():
    assert latency_ms(FakeModel(), ["q1", "q2", "q3"], sample_size=3, clock=FakeClock(0.5)) == pytest.approx(500.0)


EVALUATION = EvaluationSet.from_pairs([(f"q{i}", f"d{i}") for i in range(4)])
CONFIG = Config(repeats=1, latency_queries=2)


def test_fp32_measures_quality_and_is_its_own_reference():
    result = Result("m", "fp32", "cpu")
    reference = measure(FakeModel(), result, EVALUATION, CONFIG, reference=None)
    assert result.dim == 8
    assert result.recall_at_1 == 1.0 and result.mrr_at_10 == 1.0
    assert result.cos_mean_vs_fp32 == pytest.approx(1.0) and result.top10_overlap_vs_fp32 == 1.0
    assert reference.doc_embeddings.shape == (4, 8)


def test_other_precisions_are_compared_with_the_reference():
    reference = measure(FakeModel(), Result("m", "fp32", "cpu"), EVALUATION, CONFIG, reference=None)
    result = Result("m", "bf16", "cpu")
    measure(FakeModel(noise=0.5), result, EVALUATION, CONFIG, reference)
    assert result.cos_mean_vs_fp32 < 1.0


def test_without_a_reference_there_is_no_fidelity():
    result = Result("m", "bf16", "cpu")
    measure(FakeModel(), result, EVALUATION, CONFIG, reference=None)
    assert result.cos_mean_vs_fp32 is None and result.recall_at_1 == 1.0
