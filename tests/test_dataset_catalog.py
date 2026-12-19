"""Tests for the evaluation dataset catalog."""

import re

import pytest

from embedding_bench.dataset_catalog import DATASETS, DEFAULT_DATASETS, expand_datasets, find_dataset


def test_keys_are_unique_and_revisions_are_pinned_commits():
    assert len(set(DEFAULT_DATASETS)) == len(DATASETS)
    assert all(re.fullmatch(r"[0-9a-f]{40}", spec.revision) for spec in DATASETS)
    assert all(spec.kind in ("beir", "pairs") for spec in DATASETS)


def test_only_collections_that_hold_their_queries_exclude_them():
    assert {spec.key for spec in DATASETS if spec.exclude_self} == {"arguana"}


def test_find_dataset_is_case_insensitive_and_rejects_unknown_keys():
    assert find_dataset(" SciFact ").hf_id == "mteb/scifact"
    with pytest.raises(ValueError, match="unknown dataset"):
        find_dataset("trec-covid")


def test_expand_all_keeps_order_and_drops_repeats():
    assert expand_datasets(["fiqa", "all"]) == ("fiqa",) + tuple(k for k in DEFAULT_DATASETS if k != "fiqa")
    assert expand_datasets(["scifact", "scifact"]) == ("scifact",)
