"""Tests for the model catalog: lookup and alias expansion."""

import pytest

from embedding_bench.catalog import CATALOG, expand_models, find_spec
from embedding_bench.config import DEFAULT_MODELS

REQUESTED_MODELS = [
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
    "Qwen/Qwen3-Embedding-8B",
    "nvidia/llama-nemotron-embed-1b-v2",
    "nvidia/llama-embed-nemotron-8b",
]


def test_catalog_has_every_requested_model_and_they_are_the_default():
    assert [spec.hf_id for spec in CATALOG] == REQUESTED_MODELS
    assert list(DEFAULT_MODELS) == REQUESTED_MODELS


def test_aliases_are_unique():
    aliases = [spec.alias for spec in CATALOG]
    assert len(set(aliases)) == len(aliases)


def test_remote_code_models_are_pinned_to_a_commit():
    for spec in CATALOG:
        if spec.trust_remote_code:
            assert spec.revision and len(spec.revision) == 40, spec.hf_id


@pytest.mark.parametrize("name", [
    "qwen3-4b", "Qwen/Qwen3-Embedding-4B", "qwen/qwen3-embedding-4b",
    "models/Qwen3-Embedding-4B", "D:\\models\\Qwen3-Embedding-4B\\",
])
def test_find_spec_by_alias_id_or_folder(name):
    assert find_spec(name).hf_id == "Qwen/Qwen3-Embedding-4B"


def test_unknown_model_has_no_spec():
    assert find_spec("BAAI/bge-small-en-v1.5") is None


def test_nemotron_8b_gets_the_attention_fix():
    spec = find_spec("nemotron-8b")
    assert spec.fix_bidirectional_attention and spec.trust_remote_code
    assert spec.model_kwargs["attn_implementation"] == "sdpa"


class TestExpandModels:
    def test_all_is_every_catalog_model(self):
        assert list(expand_models(["all"])) == REQUESTED_MODELS

    def test_aliases_become_ids_and_others_are_kept(self):
        assert expand_models(["nemotron-1b", "BAAI/bge-small-en-v1.5", "models/Qwen3-Embedding-0.6B"]) == (
            "nvidia/llama-nemotron-embed-1b-v2", "BAAI/bge-small-en-v1.5", "models/Qwen3-Embedding-0.6B",
        )

    def test_repeats_are_dropped_in_order(self):
        assert expand_models(["qwen3-8b", "all"])[:2] == ("Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-Embedding-0.6B")
        assert len(expand_models(["qwen3-8b", "all"])) == len(CATALOG)
