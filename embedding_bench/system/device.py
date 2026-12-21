"""Choosing the compute device (CUDA GPU, Apple MPS, CPU) and freeing GPU memory between models."""

from __future__ import annotations

import re

import torch


def resolve_device(requested: str) -> str:
    """Turn 'auto' into a concrete device, and check that an explicitly requested one can be used.

    'auto' picks the first usable CUDA GPU, then Apple MPS, then CPU.
    Raises ValueError with a hint when the requested device is not available.
    """
    if requested == "auto":
        if torch.cuda.is_available() and _cuda_problem(0) is None:
            return "cuda:0"
        return "mps" if _mps_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if not _mps_available():
            raise ValueError("--device mps was requested, but this torch build or machine has no Apple MPS support")
        return "mps"

    # cuda or cuda:N
    if not torch.cuda.is_available():
        if torch.version.cuda is None and getattr(torch.version, "hip", None) is None:
            raise ValueError(
                f"--device {requested} was requested, but torch {torch.__version__} is a CPU-only build. "
                "Install a CUDA build, for example with: python scripts/run_benchmark.py --device cuda"
            )
        raise ValueError(
            f"--device {requested} was requested, but torch cannot see a CUDA GPU "
            "(check the NVIDIA driver with nvidia-smi, and CUDA_VISIBLE_DEVICES)"
        )
    index = int(requested.split(":")[1]) if ":" in requested else 0
    if index >= torch.cuda.device_count():
        raise ValueError(f"--device {requested} was requested, but only "
                         f"{torch.cuda.device_count()} CUDA device(s) are visible")
    if (problem := _cuda_problem(index)) is not None:
        raise ValueError(f"--device {requested} cannot be used: {problem}")
    return f"cuda:{index}"


def describe_device(device: str) -> str:
    """For example 'cuda:0 (NVIDIA A10G, compute 8.6, 22.1 GB)'."""
    if not device.startswith("cuda"):
        return device
    props = torch.cuda.get_device_properties(device)
    return f"{device} ({props.name}, compute {props.major}.{props.minor}, {props.total_memory / 1024**3:.1f} GB)"


def bf16_is_native(device: str) -> bool:
    """False when bf16 on this CUDA GPU is only emulated (slow), as on GPUs older than Ampere."""
    if not device.startswith("cuda"):
        return True
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported(including_emulation=False)


def free_memory(device: str) -> None:
    """Return cached GPU memory to the driver so the next model starts from a clean slate."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def reset_peak_memory(device: str) -> None:
    """Start tracking the GPU memory peak from now; does nothing on non-CUDA devices."""
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: str) -> float | None:
    """Peak GPU memory allocated by this process since the last reset, in MB (10^6 bytes).

    None on devices without CUDA memory statistics (CPU, MPS)."""
    if not device.startswith("cuda"):
        return None
    return torch.cuda.max_memory_allocated(device) / 1e6


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _cuda_problem(index: int) -> str | None:
    """Why this torch build cannot run on CUDA device `index`, or None if it can.

    torch.cuda.is_available() is also True for GPUs too old for the installed build, which then fail on
    the first kernel launch, so compare the GPU's compute capability with the build's sm_XX targets.
    ROCm builds report gfx targets instead; those are not checked.
    """
    major, minor = torch.cuda.get_device_capability(index)
    targets = [int(arch[3:]) for arch in torch.cuda.get_arch_list() if re.fullmatch(r"sm_\d+", arch)]
    if targets and major * 10 + minor < min(targets):
        return (f"{torch.cuda.get_device_name(index)} has compute capability {major}.{minor}, "
                f"but this torch build needs at least {min(targets) // 10}.{min(targets) % 10}")
    return None
