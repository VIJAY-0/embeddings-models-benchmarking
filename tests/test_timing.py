"""Tests for the timing benchmarks: document throughput, query latency percentiles and concurrent load."""

import threading

import numpy as np
import pytest

from embedding_bench.measurement.timing import (ConcurrentServing, DocumentThroughput, LatencySummary, ServingResult,
                                    SingleQueryLatency)


class FakeEncoder:
    """Returns unit embeddings and counts the tokens of every text as 3."""

    def __init__(self) -> None:
        self.document_batches: list[int] = []
        self.query_calls: list[list[str]] = []

    def encode_documents(self, texts):
        self.document_batches.append(len(texts))
        return self._embed(texts)

    def encode_queries(self, texts):
        self.query_calls.append(list(texts))
        return self._embed(texts)

    def count_tokens(self, texts):
        return 3 * len(texts)

    @staticmethod
    def _embed(texts):
        return np.ones((len(texts), 4), dtype=np.float32) / 2


class StepClock:
    """Advances by a fixed step on every call, so every timed section lasts exactly `step` seconds."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class SequenceClock:
    """Returns the given times in order."""

    def __init__(self, times: list[float]) -> None:
        self._times = iter(times)

    def __call__(self) -> float:
        return next(self._times)


class BarrierEncoder:
    """Blocks every query call until `parties` calls are inside it at the same time, proving concurrency."""

    def __init__(self, parties: int) -> None:
        self.barrier = threading.Barrier(parties, timeout=5)
        self._lock = threading.Lock()
        self._active = self._peak = 0

    @property
    def peak_active(self) -> int:
        return self._peak

    def encode_queries(self, texts):
        with self._lock:
            self._active += 1
            self._peak = max(self._peak, self._active)
        self.barrier.wait()
        with self._lock:
            self._active -= 1
        return np.ones((len(texts), 2), dtype=np.float32)

    def encode_documents(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)

    def count_tokens(self, texts):
        return 0


class TestDocumentThroughput:
    def test_rate_is_documents_over_median_duration_with_tokens_per_second(self):
        result = DocumentThroughput(repeats=3, clock=StepClock(0.5)).measure(FakeEncoder(), [f"d{i}" for i in range(4)])
        assert result.docs_per_sec == pytest.approx(4 / 0.5)
        assert result.docs_per_sec_std == pytest.approx(0.0)
        assert result.tokens_per_sec == pytest.approx(12 / 0.5)  # 4 documents x 3 tokens
        assert result.embeddings.shape == (4, 4)

    def test_standard_deviation_needs_at_least_two_repeats(self):
        result = DocumentThroughput(repeats=1, clock=StepClock(0.5)).measure(FakeEncoder(), ["d0", "d1"])
        assert result.docs_per_sec_std is None

    def test_standard_deviation_spreads_the_repeat_rates(self):
        # durations 1s and 3s for 10 documents: rates 10/s and 3.3/s; median duration 2s -> 5 docs/s
        result = DocumentThroughput(repeats=2, clock=SequenceClock([0.0, 1.0, 2.0, 5.0])).measure(
            FakeEncoder(), [f"d{i}" for i in range(10)])
        assert result.docs_per_sec == pytest.approx(5.0)
        assert result.docs_per_sec_std == pytest.approx(np.std([10.0, 10 / 3], ddof=1))

    def test_no_tokens_means_no_token_rate(self):
        class NoTokens(FakeEncoder):
            def count_tokens(self, texts):
                return 0
        assert DocumentThroughput(repeats=1, clock=StepClock(0.5)).measure(NoTokens(), ["d0"]).tokens_per_sec is None

    def test_warmup_then_one_encode_per_repeat(self):
        encoder = FakeEncoder()
        DocumentThroughput(repeats=3, warmup_docs=2, clock=StepClock(0.5)).measure(encoder, [f"d{i}" for i in range(5)])
        assert encoder.document_batches == [2, 5, 5, 5]


class TestLatencySummary:
    def test_percentiles_are_milliseconds(self):
        summary = LatencySummary.from_durations([0.010, 0.040, 0.020])
        assert summary.samples == 3
        assert summary.p50_ms == pytest.approx(20.0)
        assert summary.p95_ms == pytest.approx(38.0)  # linear interpolation between 20 and 40 ms


class TestSingleQueryLatency:
    def test_reports_p50_and_p95_over_sampled_queries(self):
        encoder = FakeEncoder()
        clock = SequenceClock([0.0, 0.010, 0.010, 0.050, 0.050, 0.070])  # 10, 40 and 20 ms
        summary = SingleQueryLatency(sample_size=3, warmup_queries=1, clock=clock).measure(
            encoder, ["q0", "q1", "q2", "q3"])
        assert summary.p50_ms == pytest.approx(20.0)
        assert summary.p95_ms == pytest.approx(38.0)
        assert len(encoder.query_calls) == 4  # one warm-up call, then one call per sampled query
        assert encoder.query_calls[0] == ["q0"]

    def test_latency_of_one_call_is_its_duration(self):
        summary = SingleQueryLatency(sample_size=3, clock=StepClock(0.5)).measure(
            FakeEncoder(), ["q1", "q2", "q3"])
        assert summary.p50_ms == pytest.approx(500.0) and summary.p95_ms == pytest.approx(500.0)


class TestConcurrentServing:
    def test_measures_qps_and_latency_with_requests_running_concurrently(self):
        encoder = BarrierEncoder(parties=2)
        result = ConcurrentServing(concurrency=2, requests=4, warmup_queries=0).measure(
            encoder, ["q0", "q1", "q2", "q3"])
        assert isinstance(result, ServingResult)
        assert result.concurrency == 2 and encoder.peak_active == 2
        assert result.qps > 0
        assert result.latency.samples == 4 and result.latency.p50_ms >= 0

    def test_concurrency_is_capped_at_the_number_of_requests(self):
        result = ConcurrentServing(concurrency=8, requests=2, warmup_queries=0).measure(
            FakeEncoder(), ["q0", "q1"])
        assert result.concurrency == 2 and result.latency.samples == 2

    @pytest.mark.parametrize("concurrency", [1, 4])
    def test_qps_is_requests_over_wall_time(self, concurrency):
        class FastClock:
            """Returns 0 for the first 9 calls and 2 seconds for the 10th (the end of the load test)."""
            def __init__(self):
                self.calls = 0
                self.lock = threading.Lock()

            def __call__(self):
                with self.lock:
                    self.calls += 1
                    return 0.0 if self.calls <= 9 else 2.0

        # requests=4: the main clock starts (call 1), 4 queries take 2 calls each (calls 2-9), ends (call 10).
        result = ConcurrentServing(concurrency=concurrency, requests=4, warmup_queries=0,
                                   clock=FastClock()).measure(FakeEncoder(), ["q0", "q1", "q2", "q3"])
        assert result.qps == pytest.approx(2.0)

    def test_no_queries_is_an_error(self):
        with pytest.raises(ValueError, match="query"):
            ConcurrentServing(concurrency=2, requests=2).measure(FakeEncoder(), [])
