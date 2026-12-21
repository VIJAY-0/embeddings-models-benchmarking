"""Machine and software details stored with every result, so runs on different machines can be compared."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT


def describe_environment() -> dict[str, Any]:
    import torch

    cuda = torch.cuda.is_available()
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "command": [Path(sys.executable).name, "-m", "embedding_bench", *sys.argv[1:]],
        "git_commit": _run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"]),
        "hostname": platform.node(),
        "aws_instance_type": _aws_instance_type(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cpu_bf16_hardware": _cpu_bf16(),
        "memory_gb": _memory_gb(),
        "torch_threads": torch.get_num_threads(),
        "gpus": _nvidia_gpus() or ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else []),
        "torch_cuda": torch.version.cuda,
        "cuda_available": cuda,
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in
                     ("torch", "transformers", "sentence-transformers", "accelerate", "huggingface_hub")},
    }


def _run(command: list[str]) -> str | None:
    """The command's stdout, or None if it fails or is not installed."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _powershell(expression: str) -> str | None:
    return _run(["powershell", "-NoProfile", "-Command", expression])


def _proc_field(path: str, key: str) -> str | None:
    """The value after 'key:' in a Linux /proc file such as /proc/cpuinfo."""
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _cpu_model() -> str | None:
    system = platform.system()
    if system == "Windows":
        return _powershell("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
    if system == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return _proc_field("/proc/cpuinfo", "model name")


def _cpu_bf16() -> str:
    """Whether the CPU has native bf16 instructions. Only checked on Linux."""
    if platform.system() != "Linux":
        return "not checked on this OS"
    flags = _proc_field("/proc/cpuinfo", "flags") or ""
    return "yes (AVX-512 BF16 or AMX)" if "avx512_bf16" in flags or "amx_bf16" in flags else "no"


def _memory_gb() -> float | None:
    system = platform.system()
    if system == "Windows":
        kib = _powershell("(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize")
        return round(int(kib) / 1024**2, 1) if kib and kib.isdigit() else None
    if system == "Darwin":
        size = _run(["sysctl", "-n", "hw.memsize"])
        return round(int(size) / 1024**3, 1) if size and size.isdigit() else None
    total = _proc_field("/proc/meminfo", "MemTotal")  # "16314260 kB"
    return round(int(total.split()[0]) / 1024**2, 1) if total else None


def _nvidia_gpus() -> list[str]:
    """Each NVIDIA GPU with its memory and driver version, from nvidia-smi."""
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return [line.strip() for line in out.splitlines() if line.strip()] if out else []


def _aws_instance_type() -> str | None:
    """The EC2 instance type (for example g6e.xlarge) from the instance metadata service; None off EC2."""
    base = "http://169.254.169.254/latest"
    try:
        token_request = urllib.request.Request(f"{base}/api/token", method="PUT",
                                               headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        with urllib.request.urlopen(token_request, timeout=1) as response:
            token = response.read().decode()
        type_request = urllib.request.Request(f"{base}/meta-data/instance-type",
                                              headers={"X-aws-ec2-metadata-token": token})
        with urllib.request.urlopen(type_request, timeout=1) as response:
            return response.read().decode().strip() or None
    except (OSError, ValueError):
        return None
