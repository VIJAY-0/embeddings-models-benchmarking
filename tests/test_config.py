"""Tests for the run configuration and command-line parsing."""

import pytest

from embedding_bench.cli import catalog_table, concrete, dataset_table, parse_config, unmounted_drive
from embedding_bench.config import CPU_DEFAULT_PRECISIONS, DEFAULT_MODELS, GPU_DEFAULT_PRECISIONS, Config, is_gpu
from embedding_bench.dataset_catalog import DEFAULT_DATASETS


class TestConfig:
    def test_defaults_run_every_catalog_model_and_fp32_first(self):
        config = Config()
        assert config.models == DEFAULT_MODELS
        assert config.run_precisions == list(CPU_DEFAULT_PRECISIONS)

    @pytest.mark.parametrize("device", ["cuda", "cuda:1", "mps"])
    def test_gpu_devices_default_to_gpu_precisions(self, device):
        assert Config(device=device).run_precisions == list(GPU_DEFAULT_PRECISIONS)

    def test_explicit_precisions_override_the_device_default(self):
        assert Config(device="cuda", precisions=("int8",)).run_precisions == ["fp32", "int8"]

    def test_fp32_is_not_duplicated(self):
        assert Config(precisions=("fp32", "int8")).run_precisions == ["fp32", "int8"]

    @pytest.mark.parametrize("device", ["auto", "cpu", "mps", "cuda", "cuda:0", "cuda:12"])
    def test_accepts_valid_devices(self, device):
        assert Config(device=device).device == device

    @pytest.mark.parametrize("device", ["gpu", "cuda:", "cuda:x", "cpu:0", "CPU", ""])
    def test_rejects_unknown_device(self, device):
        with pytest.raises(ValueError, match="device"):
            Config(device=device)

    def test_rejects_unknown_precision(self):
        with pytest.raises(ValueError, match="unknown precision"):
            Config(precisions=("fp8",))

    @pytest.mark.parametrize("field", ["max_queries", "max_docs", "timing_docs", "batch_size", "repeats",
                                       "latency_queries", "max_seq_length", "concurrency"])
    def test_rejects_non_positive_sizes(self, field):
        with pytest.raises(ValueError, match=field):
            Config(**{field: 0})

    def test_serving_and_cost_defaults(self):
        config = Config()
        assert config.concurrency == 8 and config.hourly_cost is None
        assert Config(hourly_cost=0.0).hourly_cost == 0.0
        with pytest.raises(ValueError, match="hourly_cost"):
            Config(hourly_cost=-1.0)

    def test_datasets_default_to_all_or_to_none_with_own_file(self, tmp_path):
        assert Config().run_datasets == list(DEFAULT_DATASETS)
        assert Config(data=tmp_path / "x.jsonl").run_datasets == []
        assert Config(datasets=("scifact",), data=tmp_path / "x.jsonl").run_datasets == ["scifact"]

    def test_rejects_unknown_or_no_datasets(self):
        with pytest.raises(ValueError, match="unknown dataset"):
            Config(datasets=("nope",))
        with pytest.raises(ValueError, match="dataset"):
            Config(datasets=())

    def test_rejects_empty_model_list(self):
        with pytest.raises(ValueError, match="model"):
            Config(models=())


def test_is_gpu():
    assert is_gpu("cuda") and is_gpu("cuda:1") and is_gpu("mps")
    assert not is_gpu("cpu") and not is_gpu("auto")


class TestParseConfig:
    def test_maps_flags_to_config(self, tmp_path):
        config, _ = parse_config(["--models", "a/b", "--precisions", "int8", "--num-pairs", "7",
                                  "--out-dir", str(tmp_path)])
        assert config.models == ("a/b",)
        assert config.precisions == ("int8",)
        assert config.max_queries == 7  # --num-pairs is the old name of --max-queries
        assert config.out_dir == tmp_path
        assert config.device == "auto"

    def test_serving_and_cost_flags(self):
        config, _ = parse_config(["--concurrency", "4", "--hourly-cost", "1.86"])
        assert config.concurrency == 4
        assert config.hourly_cost == 1.86

    def test_aliases_expand_and_precisions_follow_the_device(self):
        config, _ = parse_config(["--models", "qwen3-0.6b", "--device", "cuda:0"])
        assert config.models == ("Qwen/Qwen3-Embedding-0.6B",)
        assert config.precisions is None
        assert config.run_precisions == list(GPU_DEFAULT_PRECISIONS)

    def test_dataset_flags(self):
        config, _ = parse_config(["--datasets", "FiQA", "all", "--max-docs", "0", "--timing-docs", "5"])
        assert config.datasets == ("fiqa",) + tuple(k for k in DEFAULT_DATASETS if k != "fiqa")
        assert config.max_docs is None  # 0: the whole corpus
        assert config.timing_docs == 5
        assert parse_config([])[0].datasets is None and parse_config([])[0].max_docs == 10_000

    def test_mode_flags(self):
        _, args = parse_config(["--download-only", "--list-models", "--list-datasets"])
        assert args.download_only and args.list_models and args.list_datasets

    @pytest.mark.parametrize("argv", [["--device", "gpu"], ["--threads", "0"], ["--precisions", "fp8"],
                                      ["--datasets", "nope"], ["--max-docs", "-1"], ["--concurrency", "0"],
                                      ["--hourly-cost", "-1"]])
    def test_invalid_values_exit_with_usage_error(self, argv):
        with pytest.raises(SystemExit):
            parse_config(argv)


@pytest.mark.parametrize("device, expected", [("cuda:0", GPU_DEFAULT_PRECISIONS), ("cpu", CPU_DEFAULT_PRECISIONS)])
def test_auto_device_gets_the_precisions_of_the_device_it_resolves_to(device, expected):
    config, _ = parse_config([])  # --device auto
    resolved = concrete(config, device)
    assert resolved.device == device and resolved.precisions == expected
    assert resolved.datasets == tuple(DEFAULT_DATASETS)


def test_catalog_table_lists_every_model():
    table = catalog_table()
    assert all(model in table for model in DEFAULT_MODELS)


def test_dataset_table_lists_every_dataset():
    table = dataset_table()
    assert all(key in table for key in DEFAULT_DATASETS)


@pytest.mark.parametrize("out_dir, mounted, refused", [
    ("/content/drive/MyDrive/bench", False, True),   # Drive not mounted: would write to the VM's disk
    ("/content/drive/MyDrive/bench", True, False),
    ("/content/results", False, False),              # not on Drive at all
    ("/content/drive-backup/bench", False, False),
])
def test_results_on_an_unmounted_colab_drive_are_refused(out_dir, mounted, refused):
    assert unmounted_drive(out_dir, is_mount=lambda path: mounted) is refused
