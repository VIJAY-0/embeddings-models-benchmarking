"""Tests for model folders and the Hugging Face download step, with a fake Hub API so nothing is downloaded."""

import fnmatch
from types import SimpleNamespace

import pytest

from embedding_bench.models import hub
from embedding_bench.models.hub import DownloadError, _plan, download_models, is_hub_id, model_folder, model_source


class FakeApi:
    """Answers model_info like huggingface_hub.HfApi, from a dict of repo -> {filename: size}. Unknown repos
    get a 404 like RepositoryNotFoundError; with `reachable=False` every call fails to connect."""

    def __init__(self, repos, reachable=True):
        self.repos, self.reachable = repos, reachable
        self.calls = []

    def model_info(self, repo_id, revision=None, files_metadata=False):
        self.calls.append((repo_id, revision))
        if not self.reachable:
            raise ConnectionError("Max retries exceeded with url: /api/models")
        if repo_id not in self.repos:
            error = type("RepositoryNotFoundError", (Exception,), {})(f"404 {repo_id}")
            error.response = SimpleNamespace(status_code=404)
            raise error
        siblings = [SimpleNamespace(rfilename=name, size=size) for name, size in self.repos[repo_id].items()]
        return SimpleNamespace(siblings=siblings)


class FakeFetch:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


NEMOTRON_1B = {"config.json": 10, "model.safetensors": 2_000, "pytorch_model.bin": 2_000, "tokenizer.json": 50}


def test_hub_ids_and_local_folders(tmp_path):
    assert is_hub_id("Qwen/Qwen3-Embedding-4B")
    assert not is_hub_id(str(tmp_path))
    assert not is_hub_id("just-a-name")


def test_skips_duplicate_weights_and_uses_the_pinned_revision(tmp_path):
    api = FakeApi({"nvidia/llama-nemotron-embed-1b-v2": NEMOTRON_1B})
    plan = _plan("nvidia/llama-nemotron-embed-1b-v2", tmp_path, api)
    assert plan.total_bytes == 10 + 2_000 + 50  # pytorch_model.bin is not downloaded
    assert "pytorch_model.bin" in plan.ignore
    assert plan.target == tmp_path / "llama-nemotron-embed-1b-v2"
    assert api.calls[0][1] == "113abe4acafa848e77ead9c0623205e511932348"


def test_keeps_bin_weights_when_there_are_no_safetensors(tmp_path):
    api = FakeApi({"org/old-model": {"config.json": 10, "pytorch_model.bin": 500}})
    plan = _plan("org/old-model", tmp_path, api)
    assert plan.ignore == ()
    assert plan.total_bytes == 510


def test_bin_weights_are_skipped_only_beside_safetensors(tmp_path):
    """A module's only copy of its weights, in a subfolder, is downloaded even when the top level has safetensors."""
    api = FakeApi({"org/m": {"model.safetensors": 100, "pytorch_model.bin": 100, "onnx/model.onnx": 100,
                             "2_Dense/pytorch_model.bin": 7, "3_Dense/model.safetensors": 5, "3_Dense/pytorch_model.bin": 5}})
    fetch = FakeFetch()
    download_models(["org/m"], tmp_path, api=api, fetch=fetch)
    ignore = fetch.calls[0]["ignore_patterns"]
    assert "pytorch_model.bin" in ignore and "3_Dense/pytorch_model.bin" in ignore and "*.onnx" in ignore
    assert not any(fnmatch.fnmatch("2_Dense/pytorch_model.bin", p) for p in ignore)
    assert _plan("org/m", tmp_path, api).total_bytes == 100 + 7 + 5


def test_files_already_present_are_not_counted_again(tmp_path):
    target = tmp_path / "llama-nemotron-embed-1b-v2"
    target.mkdir()
    (target / "model.safetensors").write_bytes(b"x" * 2_000)
    (target / "config.json").write_bytes(b"x" * 3)  # wrong size: incomplete, still missing
    plan = _plan("nvidia/llama-nemotron-embed-1b-v2", tmp_path, FakeApi({"nvidia/llama-nemotron-embed-1b-v2": NEMOTRON_1B}))
    assert plan.missing_bytes == 10 + 50


def test_downloads_into_one_folder_per_model(tmp_path):
    fetch = FakeFetch()
    download_models(["nvidia/llama-nemotron-embed-1b-v2", str(tmp_path)], tmp_path,
                    api=FakeApi({"nvidia/llama-nemotron-embed-1b-v2": NEMOTRON_1B}), fetch=fetch)
    assert len(fetch.calls) == 1  # the local folder is not downloaded
    call = fetch.calls[0]
    assert call["repo_id"] == "nvidia/llama-nemotron-embed-1b-v2"
    assert call["local_dir"] == str(tmp_path / "llama-nemotron-embed-1b-v2")
    assert "pytorch_model.bin" in call["ignore_patterns"]


def test_complete_models_are_not_downloaded_again(tmp_path):
    target = tmp_path / "org--m"
    target.mkdir()
    (target / "config.json").write_bytes(b"x" * 10)
    fetch = FakeFetch()
    download_models(["org/m"], tmp_path, api=FakeApi({"org/m": {"config.json": 10}}), fetch=fetch)
    assert fetch.calls == []


def test_unknown_model_gives_a_helpful_error(tmp_path):
    with pytest.raises(DownloadError, match="could not download org/typo.*check the id"):
        download_models(["org/typo"], tmp_path, api=FakeApi({}), fetch=FakeFetch())


def test_unreachable_hub_falls_back_to_an_existing_copy(tmp_path):
    target = tmp_path / "org--m"
    target.mkdir()
    (target / "config.json").write_text("{}", encoding="utf-8")
    fetch = FakeFetch()
    download_models(["org/m"], tmp_path, api=FakeApi({}, reachable=False), fetch=fetch)
    assert fetch.calls == []
    with pytest.raises(DownloadError, match="could not download org/other"):  # no copy to fall back to
        download_models(["org/other"], tmp_path, api=FakeApi({}, reachable=False), fetch=fetch)


def test_a_refusal_from_the_hub_is_not_hidden_by_an_existing_copy(tmp_path):
    target = tmp_path / "org--m"
    target.mkdir()
    (target / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(DownloadError, match="RepositoryNotFoundError.*HF_HUB_OFFLINE=1"):
        download_models(["org/m"], tmp_path, api=FakeApi({}), fetch=FakeFetch())


def test_a_model_from_another_org_with_a_catalog_repo_name_is_its_own_model(tmp_path):
    """unsloth/Qwen3-Embedding-0.6B is not Qwen's: no pinned revision, and not Qwen's downloaded copy."""
    qwen = tmp_path / "Qwen3-Embedding-0.6B"
    qwen.mkdir()
    (qwen / "config.json").write_text("{}", encoding="utf-8")
    api, fetch = FakeApi({"unsloth/Qwen3-Embedding-0.6B": {"config.json": 10}}), FakeFetch()
    download_models(["unsloth/Qwen3-Embedding-0.6B"], tmp_path, api=api, fetch=fetch)
    assert api.calls == [("unsloth/Qwen3-Embedding-0.6B", None)]
    assert fetch.calls[0]["local_dir"] == str(tmp_path / "unsloth--Qwen3-Embedding-0.6B")
    assert model_source("unsloth/Qwen3-Embedding-0.6B", tmp_path) == "unsloth/Qwen3-Embedding-0.6B"


def test_refuses_to_start_without_enough_disk_space(tmp_path, monkeypatch):
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda path: SimpleNamespace(free=1_000))
    with pytest.raises(DownloadError, match="only 0.0 GB is free"):
        download_models(["nvidia/llama-nemotron-embed-1b-v2"], tmp_path,
                        api=FakeApi({"nvidia/llama-nemotron-embed-1b-v2": NEMOTRON_1B}), fetch=FakeFetch())


class TestModelSource:
    def test_prefers_a_downloaded_copy(self, tmp_path):
        copy = tmp_path / "Qwen3-Embedding-4B"
        copy.mkdir()
        (copy / "modules.json").write_text("[]", encoding="utf-8")
        assert model_source("Qwen/Qwen3-Embedding-4B", tmp_path) == str(copy.resolve())

    def test_falls_back_to_the_hub_id(self, tmp_path):
        (tmp_path / "Qwen3-Embedding-4B").mkdir()  # empty folder: not a model
        assert model_source("Qwen/Qwen3-Embedding-4B", tmp_path) == "Qwen/Qwen3-Embedding-4B"

    def test_other_hub_models_have_an_org_folder(self, tmp_path):
        copy = tmp_path / "BAAI--bge-small-en-v1.5"
        copy.mkdir()
        (copy / "config.json").write_text("{}", encoding="utf-8")
        assert model_folder("BAAI/bge-small-en-v1.5", tmp_path) == copy
        assert model_source("BAAI/bge-small-en-v1.5", tmp_path) == str(copy.resolve())

    def test_an_existing_folder_is_used_as_is(self, tmp_path):
        assert model_source(str(tmp_path), tmp_path / "elsewhere") == str(tmp_path.resolve())
