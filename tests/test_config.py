"""Tests for the run configuration and command-line parsing."""

import pytest

from embedding_bench.cli import catalog_table, parse_config
from embedding_bench.config import CPU_DEFAULT_PRECISIONS, DEFAULT_MODELS, GPU_DEFAULT_PRECISIONS, Config, is_gpu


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

    @pytest.mark.parametrize("field", ["num_pairs", "batch_size", "repeats", "latency_queries", "max_seq_length"])
    def test_rejects_non_positive_sizes(self, field):
        with pytest.raises(ValueError, match=field):
            Config(**{field: 0})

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
        assert config.num_pairs == 7
        assert config.out_dir == tmp_path
        assert config.device == "auto"

    def test_aliases_expand_and_precisions_follow_the_device(self):
        config, _ = parse_config(["--models", "qwen3-0.6b", "--device", "cuda:0"])
        assert config.models == ("Qwen/Qwen3-Embedding-0.6B",)
        assert config.precisions is None
        assert config.run_precisions == list(GPU_DEFAULT_PRECISIONS)

    def test_mode_flags(self):
        _, args = parse_config(["--download-only", "--list-models"])
        assert args.download_only and args.list_models

    @pytest.mark.parametrize("argv", [["--device", "gpu"], ["--threads", "0"], ["--precisions", "fp8"]])
    def test_invalid_values_exit_with_usage_error(self, argv):
        with pytest.raises(SystemExit):
            parse_config(argv)


def test_catalog_table_lists_every_model():
    table = catalog_table()
    assert all(model in table for model in DEFAULT_MODELS)
