"""Cost per result: what measured speed costs at an hourly machine price.

Cost per million documents follows the measured document throughput; cost per thousand queries follows
the measured p50 latency of a single query, i.e. serving one query at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from ..run.results import Result

SECONDS_PER_HOUR = 3600.0
DOCUMENTS_PER_MILLION = 1_000_000
QUERIES_PER_THOUSAND = 1000


@dataclass(frozen=True)
class CostModel:
    """Turns speeds into USD at a fixed hourly price of the machine running the benchmark."""

    hourly_cost_usd: float

    def per_million_docs(self, docs_per_sec: float | None) -> float | None:
        if not docs_per_sec:  # None or zero: not measured
            return None
        hours = DOCUMENTS_PER_MILLION / (docs_per_sec * SECONDS_PER_HOUR)
        return self.hourly_cost_usd * hours

    def per_thousand_queries(self, latency_ms: float | None) -> float | None:
        if latency_ms is None:
            return None
        seconds = QUERIES_PER_THOUSAND * latency_ms / 1000.0
        return self.hourly_cost_usd * seconds / SECONDS_PER_HOUR


def add_costs(results: Sequence[Result], hourly_cost_usd: float | None) -> None:
    """Fill the cost columns of every row from its measurements; None prices leave them unset."""
    cost = CostModel(hourly_cost_usd) if hourly_cost_usd is not None else None
    for result in results:
        result.cost_per_1m_docs_usd = cost.per_million_docs(result.docs_per_sec) if cost else None
        result.cost_per_1k_queries_usd = cost.per_thousand_queries(result.latency_p50_ms) if cost else None
