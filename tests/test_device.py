"""Tests for device selection. A fake CUDA is patched in, so no GPU is needed."""

import pytest
import torch

from embedding_bench.system.device import peak_memory_mb, reset_peak_memory, resolve_device


@pytest.fixture
def no_mps(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.fixture
def fake_cuda(monkeypatch, no_mps):
    """A CUDA build that sees one GPU of the capability the test sets (default 8.6, an A10G)."""

    class FakeCuda:
        capability = (8, 6)
        count = 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: FakeCuda.count)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: FakeCuda.capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_90", "sm_120", "compute_120"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    return FakeCuda


@pytest.fixture
def cpu_only_build(monkeypatch, no_mps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)


class TestResolveDevice:
    def test_auto_picks_the_gpu(self, fake_cuda):
        assert resolve_device("auto") == "cuda:0"

    def test_auto_falls_back_to_cpu_without_cuda(self, cpu_only_build):
        assert resolve_device("auto") == "cpu"

    def test_auto_skips_a_gpu_too_old_for_the_build(self, fake_cuda):
        fake_cuda.capability = (2, 1)  # for example a GeForce GT 610
        assert resolve_device("auto") == "cpu"

    def test_explicit_old_gpu_is_an_error(self, fake_cuda):
        fake_cuda.capability = (6, 1)
        with pytest.raises(ValueError, match="compute capability 6.1.*at least 7.5"):
            resolve_device("cuda")

    def test_explicit_cuda_index(self, fake_cuda):
        fake_cuda.count = 2
        assert resolve_device("cuda") == "cuda:0"
        assert resolve_device("cuda:1") == "cuda:1"

    def test_cuda_index_out_of_range(self, fake_cuda):
        with pytest.raises(ValueError, match="only 1 CUDA device"):
            resolve_device("cuda:3")

    def test_cuda_on_cpu_only_build_explains_how_to_fix(self, cpu_only_build):
        with pytest.raises(ValueError, match="CPU-only build"):
            resolve_device("cuda")

    def test_cuda_build_without_visible_gpu(self, cpu_only_build, monkeypatch):
        monkeypatch.setattr(torch.version, "cuda", "13.2")
        with pytest.raises(ValueError, match="cannot see a CUDA GPU"):
            resolve_device("cuda")

    def test_mps_unavailable_is_an_error(self, no_mps):
        with pytest.raises(ValueError, match="MPS"):
            resolve_device("mps")

    def test_cpu_is_always_available(self):
        assert resolve_device("cpu") == "cpu"


class TestPeakMemory:
    def test_unavailable_off_cuda(self):
        assert peak_memory_mb("cpu") is None and peak_memory_mb("mps") is None
        reset_peak_memory("cpu")  # does nothing

    def test_reads_the_cuda_peak_in_megabytes(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2048 * 10**6)
        reset = []
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset.append)
        reset_peak_memory("cuda:0")
        assert reset == ["cuda:0"]
        assert peak_memory_mb("cuda:0") == pytest.approx(2048.0)
