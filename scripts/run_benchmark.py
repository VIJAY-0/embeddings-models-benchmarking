#!/usr/bin/env python
"""Set up the environment and run the benchmark with one command. Uses only the standard library.

  1. Creates .venv if it is missing.
  2. Installs torch, a CUDA build when an NVIDIA GPU is found (or --device cuda is given), otherwise
     the CPU build, then the pinned requirements.
  3. Runs embedding_bench with every other option passed through. It downloads the models from
     Hugging Face into models/ and the datasets into the Hugging Face cache, and writes results/
     (including machine details).

Examples:
  python scripts/run_benchmark.py                                  # all models, GPU if there is one
  python scripts/run_benchmark.py --models qwen3-0.6b nemotron-1b  # some models (see --list-models)
  python scripts/run_benchmark.py --device cpu                     # force CPU
  python scripts/run_benchmark.py --download-only                  # set up and fetch models and datasets
  python scripts/run_benchmark.py --skip-install --datasets scifact fiqa   # reuse .venv as it is
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
# CUDA 13.x builds need a driver for CUDA 13 (nvidia-smi: "CUDA Version: 13.x") and a GPU of compute
# capability 7.5 or newer (T4 and later).
DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
TESTED_PYTHON = (3, 12)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Set up .venv and run embedding_bench. Other options are passed to embedding_bench.")
    parser.add_argument("--device", default="auto", help="passed to embedding_bench; also decides the torch build")
    parser.add_argument("--torch", choices=("auto", "cpu", "cuda"), default="auto",
                        help="torch build to install; auto: cuda when an NVIDIA GPU is found or --device cuda")
    parser.add_argument("--torch-index", default=DEFAULT_TORCH_INDEX,
                        help=f"wheel index for the GPU build (default: {DEFAULT_TORCH_INDEX}), "
                             "for example .../whl/cu134 for a newer driver, or a ROCm index")
    parser.add_argument("--venv", type=Path, default=PROJECT / ".venv", help="virtual environment location")
    parser.add_argument("--skip-install", action="store_true", help="use .venv as it is")
    args, forwarded = parser.parse_known_args(argv)

    python = _venv_python(args.venv)
    if not python.exists():
        _create_venv(args.venv)
    gpu = args.torch == "cuda" or (args.torch == "auto" and _wants_gpu(args.device))
    if not args.skip_install:
        _install(python, gpu, args.torch_index)
    if gpu and _python_output(python, "import torch; print(torch.cuda.is_available())") != "True":
        print("\nWARNING: torch cannot use the GPU. Check that nvidia-smi works and that its 'CUDA Version' "
              f"is at least that of {args.torch_index.rstrip('/').rsplit('/', 1)[-1]}. "
              "With --device auto the benchmark falls back to CPU.\n", flush=True)

    # Run from the caller's directory so relative paths (--data, --out-dir, model folders) mean what they
    # say; PYTHONPATH makes the package importable from anywhere.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(PROJECT), os.environ.get("PYTHONPATH")]))}
    command = [str(python), "-m", "embedding_bench", "--device", args.device, *forwarded]
    print(f"\nRunning: {' '.join(command)}\n", flush=True)
    return subprocess.run(command, env=env).returncode


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")


def _create_venv(venv: Path) -> None:
    if sys.version_info[:2] != TESTED_PYTHON:
        print(f"note: requirements are pinned and tested with Python {TESTED_PYTHON[0]}.{TESTED_PYTHON[1]}, "
              f"this is {platform.python_version()}. If installation fails, run this script with "
              f"python{TESTED_PYTHON[0]}.{TESTED_PYTHON[1]}.", flush=True)
    print(f"Creating virtual environment at {venv} ...", flush=True)
    if subprocess.run([sys.executable, "-m", "venv", str(venv)]).returncode != 0:
        # Debian/Ubuntu Pythons without the python3-venv package (Colab, many cloud images) have no
        # ensurepip: create the venv without pip; _ensure_pip installs it.
        print("Creating it without pip instead; pip is installed next.", flush=True)
        shutil.rmtree(venv, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)


def _ensure_pip(python: Path) -> None:
    """Install pip into a venv that lacks it, e.g. one left behind by a Python without ensurepip."""
    if _succeeds(python, "-m", "pip", "--version") or _succeeds(python, "-m", "ensurepip", "--upgrade"):
        return
    print(f"Installing pip into the virtual environment from {GET_PIP_URL} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "get-pip.py"
        urllib.request.urlretrieve(GET_PIP_URL, script)
        subprocess.run([str(python), str(script), "-q"], check=True)


def _succeeds(python: Path, *arguments: str) -> bool:
    return subprocess.run([str(python), *arguments], capture_output=True).returncode == 0


def _wants_gpu(device: str) -> bool:
    """A GPU torch build for --device cuda*, or for auto when nvidia-smi lists a GPU."""
    if device.startswith("cuda"):
        return True
    if device != "auto" or shutil.which("nvidia-smi") is None:
        return False
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    return "GPU" in listing


def _install(python: Path, gpu: bool, torch_index: str) -> None:
    print("Installing pinned requirements (quick once they are present) ...", flush=True)
    _ensure_pip(python)
    _pip(python, "install", "-q", "--upgrade", "pip")
    if gpu:
        # Before requirements.txt: its torch pin is then already satisfied by the GPU build,
        # so its CPU-only extra index is never used for torch.
        _install_gpu_torch(python, torch_index)
    _pip(python, "install", "-q", "-r", str(PROJECT / "requirements.txt"))


def _install_gpu_torch(python: Path, index_url: str) -> None:
    """Install the pinned torch from a CUDA (or ROCm) wheel index, replacing a CPU build."""
    pin = re.search(r"^torch==([^\s#]+)", (PROJECT / "requirements.txt").read_text(encoding="utf-8"), re.MULTILINE)
    if pin is None:
        raise SystemExit("requirements.txt has no 'torch==' pin")
    version = pin.group(1)
    # Generous timeout: the first import of a CUDA build from a fresh cloud disk can be slow.
    installed = _python_output(python, "import torch; print(torch.__version__, "
                                       "bool(torch.version.cuda or getattr(torch.version, 'hip', None)))")
    if installed:
        installed_version, gpu_build = installed.split()
        if gpu_build == "True" and installed_version.split("+")[0] == version:
            print(f"torch {installed_version} (GPU build) is already installed.", flush=True)
            return
        print(f"Replacing torch {installed_version} with a GPU build ...", flush=True)
        _pip(python, "uninstall", "-q", "-y", "torch")
    print(f"Installing torch {version} from {index_url} (about 2-3 GB) ...", flush=True)
    _pip(python, "install", "-q", f"torch=={version}", "--index-url", index_url,
         "--extra-index-url", "https://pypi.org/simple")  # dependencies the PyTorch index lacks


def _pip(python: Path, *arguments: str) -> None:
    subprocess.run([str(python), "-m", "pip", *arguments], check=True)


def _python_output(python: Path, code: str) -> str | None:
    """Last line printed by `code` in the venv's Python, or None if it fails."""
    try:
        result = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if result.returncode == 0 and lines else None


if __name__ == "__main__":
    sys.exit(main())
