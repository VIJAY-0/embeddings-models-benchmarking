"""Tests for evaluation data."""

import pytest

from embedding_bench.config import Config
from embedding_bench.data import EvaluationSet, load_evaluation_set, read_jsonl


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


class TestReadJsonl:
    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "pairs.jsonl"
        path.write_text('{"query": "q1", "document": "d1"}\n\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
        assert read_jsonl(path, limit=10) == [("q1", "d1"), ("q2", "d2")]

    def test_stops_at_limit(self, tmp_path):
        path = tmp_path / "pairs.jsonl"
        path.write_text('{"query": "q1", "document": "d1"}\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
        assert read_jsonl(path, limit=1) == [("q1", "d1")]

    def test_accepts_byte_order_mark(self, tmp_path):
        path = tmp_path / "bom.jsonl"
        path.write_bytes('{"query": "q1", "document": "d1"}\n'.encode("utf-8-sig"))
        assert read_jsonl(path, limit=10) == [("q1", "d1")]

    def test_reports_missing_key_with_location(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"query": "q1"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"bad\.jsonl:1: missing key"):
            read_jsonl(path, limit=10)


def test_load_evaluation_set_uses_the_configured_file(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"query": "q1", "document": "d1"}\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
    assert load_evaluation_set(Config(data=path, num_pairs=1)).queries == ["q1"]
