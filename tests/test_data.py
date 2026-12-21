"""Tests for evaluation data: the evaluation set, pair files, qrels and sampling of large collections."""

import pytest

from embedding_bench.config import Config
from embedding_bench.data.evaluation_sets import (EvaluationSet, load_evaluation_sets, pair_limit, parse_qrels, read_jsonl,
                                  sample_retrieval_set)


class TestEvaluationSet:
    def test_rejects_misaligned_judgements(self):
        with pytest.raises(ValueError, match="must align"):
            EvaluationSet("s", queries=["q1", "q2"], documents=["d1"], relevant=[{0: 1}])

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="empty"):
            EvaluationSet("s", queries=[], documents=[], relevant=[])

    @pytest.mark.parametrize("judgements", [{}, {1: 1}, {0: 0}])
    def test_rejects_queries_without_a_valid_relevant_document(self, judgements):
        with pytest.raises(ValueError, match="query 0"):
            EvaluationSet("s", queries=["q"], documents=["d"], relevant=[judgements])

    def test_rejects_misaligned_exclusions(self):
        with pytest.raises(ValueError, match="excluded"):
            EvaluationSet("s", queries=["q"], documents=["d"], relevant=[{0: 1}], excluded=[0, 0])


class TestFromPairs:
    def test_first_pairs_are_queries_and_all_documents_are_the_corpus(self):
        evaluation = EvaluationSet.from_pairs("s", [("q1", "d1"), ("q2", "d2"), ("q3", "d3")], num_queries=2)
        assert evaluation.queries == ["q1", "q2"]
        assert evaluation.documents == ["d1", "d2", "d3"]
        assert evaluation.relevant == [{0: 1}, {1: 1}]

    def test_identical_documents_are_merged(self):
        evaluation = EvaluationSet.from_pairs("s", [("q1", "d"), ("q2", "d")])
        assert evaluation.documents == ["d"]
        assert evaluation.relevant == [{0: 1}, {0: 1}]


class TestReadJsonl:
    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "pairs.jsonl"
        path.write_text('{"query": "q1", "document": "d1"}\n\n{"query": "q2", "document": "d2"}\n', encoding="utf-8")
        assert read_jsonl(path, limit=None) == [("q1", "d1"), ("q2", "d2")]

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


def test_pair_limit_covers_queries_and_documents():
    assert pair_limit(Config(max_queries=5, max_docs=20)) == 20
    assert pair_limit(Config(max_queries=50, max_docs=20)) == 50
    assert pair_limit(Config(max_docs=None)) is None


def test_own_file_alone_replaces_the_catalog_datasets(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(f'{{"query": "q{i}", "document": "d{i}"}}\n' for i in range(5)), encoding="utf-8")
    [evaluation] = load_evaluation_sets(Config(data=path, max_queries=2, max_docs=3))
    assert evaluation.name == "pairs.jsonl"
    assert evaluation.queries == ["q0", "q1"]
    assert evaluation.documents == ["d0", "d1", "d2"]


def test_parse_qrels_keeps_positive_grades():
    judged = parse_qrels(["q1", "q1", "q2", 3], ["d1", "d2", "d3", 4], [2.0, 0.0, 1.0, 1.0])
    assert judged == {"q1": {"d1": 2}, "q2": {"d3": 1}, "3": {"4": 1}}


class TestSampleRetrievalSet:
    CORPUS = [f"d{i}" for i in range(100)]
    QUERIES = {f"q{i}": f"query {i}" for i in range(20)}
    JUDGED = {f"q{i}": {f"d{i}": 1, f"d{i + 50}": 2} for i in range(20)}

    @staticmethod
    def _read(positions):
        return [f"text of d{p}" for p in positions]

    def _sample(self, **overrides):
        args = dict(name="s", query_text=self.QUERIES, corpus_ids=self.CORPUS, read_documents=self._read,
                    judged=self.JUDGED, max_queries=5, max_docs=30, seed=0)
        return sample_retrieval_set(**{**args, **overrides})

    def test_corpus_has_every_relevant_document_plus_distractors(self):
        evaluation = self._sample()
        assert len(evaluation) == 5 and len(evaluation.documents) == 30
        for query, judgements in zip(evaluation.queries, evaluation.relevant):
            number = query.split()[1]
            assert {evaluation.documents[d]: g for d, g in judgements.items()} == {
                f"text of d{number}": 1, f"text of d{int(number) + 50}": 2}
        assert evaluation.corpus_size == 100 and evaluation.excluded == []

    def test_sample_is_seeded(self):
        assert self._sample().documents == self._sample().documents
        assert self._sample().queries != self._sample(seed=1).queries

    def test_without_a_cap_the_whole_corpus_is_used(self):
        evaluation = self._sample(max_docs=None, max_queries=100)
        assert len(evaluation) == 20
        assert sorted(evaluation.documents) == sorted(self._read(range(100)))

    def test_relevant_documents_are_kept_even_beyond_the_cap(self):
        assert len(self._sample(max_queries=20, max_docs=5).documents) == 40

    def test_drops_judgements_outside_the_corpus_and_queries_left_without_any(self):
        judged = {"q0": {"d0": 1, "missing": 1}, "q1": {"missing": 1}, "q2": {"d2": 1}, "no-text": {"d3": 1}}
        evaluation = self._sample(judged=judged, max_queries=10, max_docs=10)
        assert sorted(evaluation.queries) == ["query 0", "query 2"]
        assert all(len(judgements) == 1 for judgements in evaluation.relevant)

    def test_rejects_a_collection_without_usable_queries(self):
        with pytest.raises(ValueError, match="no judged query"):
            self._sample(judged={"q0": {"missing": 1}})

    def test_exclude_self_points_at_the_query_own_text(self):
        corpus = self.CORPUS + ["q3"]  # the corpus holds query q3's own text under its id
        judged = {"q3": {"d1": 1}, "q4": {"d2": 1}}
        evaluation = self._sample(corpus_ids=corpus, judged=judged, max_docs=None, exclude_self=True)
        own = dict(zip(evaluation.queries, evaluation.excluded))
        assert evaluation.documents[own["query 3"]] == "text of d100"  # position 100 is "q3"
        assert own["query 4"] == -1
