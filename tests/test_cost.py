"""Tests for cost per result: prices derived from measured throughput and latency."""

import pytest

from embedding_bench.measurement.cost import CostModel, add_costs
from embedding_bench.run.results import Result


class TestCostModel:
    def test_cost_per_million_documents(self):
        # 1M documents at 1000 docs/s take 1000 s = 1/3.6 h; at $1.80/h that is $0.50.
        assert CostModel(1.80).per_million_docs(1000.0) == pytest.approx(0.5)

    def test_cost_per_thousand_queries(self):
        # 1000 queries at 10 ms each take 10 s = 1/360 h; at $1.80/h that is $0.005.
        assert CostModel(1.80).per_thousand_queries(10.0) == pytest.approx(0.005)

    def test_missing_measurements_have_no_cost(self):
        cost = CostModel(1.80)
        assert cost.per_million_docs(None) is None
        assert cost.per_million_docs(0.0) is None
        assert cost.per_thousand_queries(None) is None


class TestAddCosts:
    def _rows(self):
        measured, missing = Result("m", "fp32", "d", "cpu"), Result("m", "bf16", "d", "cpu")
        measured.docs_per_sec, measured.latency_p50_ms = 1000.0, 10.0
        return measured, missing

    def test_fills_every_row_from_its_measurements(self):
        measured, missing = self._rows()
        add_costs([measured, missing], hourly_cost_usd=1.80)
        assert measured.cost_per_1m_docs_usd == pytest.approx(0.5)
        assert measured.cost_per_1k_queries_usd == pytest.approx(0.005)
        assert missing.cost_per_1m_docs_usd is None and missing.cost_per_1k_queries_usd is None

    def test_without_an_hourly_price_the_cost_columns_stay_empty(self):
        measured, missing = self._rows()
        add_costs([measured, missing], hourly_cost_usd=None)
        assert all(r.cost_per_1m_docs_usd is None and r.cost_per_1k_queries_usd is None for r in (measured, missing))
