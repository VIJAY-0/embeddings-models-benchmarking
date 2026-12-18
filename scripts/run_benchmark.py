#!/usr/bin/env python
"""Run the whole benchmark on any machine with one command.

What it does:
  1. Creates the project virtual environment (.venv) if it is missing.
  2. Installs the pinned versions from requirements.txt.
  3. Runs embedding_bench on the chosen model.
  4. Writes a machine report (CPU, memory, OS, library versions, bf16 support)
     next to the results, so runs from different machines can be told apart.

Examples:
  python scripts/run_benchmark.py                          # full run, local model folder
  python scripts/run_benchmark.py --num-pairs 200          # any embedding_bench option is passed through
  python scripts/run_benchmark.py --model Qwen/Qwen3-Embedding-0.6B   # Hugging Face id instead of a local folder
  python scripts/run_benchmark.py --skip-install           # reuse the existing .venv as it is
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_MODEL = "models/Qwen3-Embedding-0.6B"
DEFAULT_HF_MODEL = "Qwen/Qwen3-Embedding-0.6B"


# ---------------------------------------------------------------- helpers

def run_quietly(command: list[str]) -> str | None:
    """Return the command's stdout, or None if it fails or is not installed."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def venv_python(venv: Path) -> Path:
    if platform.system() == "Windows":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def ensure_environment(venv: Path, skip_install: bool) -> Path:
    """Create the venv if needed and install the pinned requirements."""
    python = venv_python(venv)
    if not python.exists():
        print(f"Creating virtual environment at {venv} ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    if not skip_install:
        print("Installing pinned requirements (this is quick once they are present) ...", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
        subprocess.run(
            [str(python), "-m", "pip", "install", "-q", "-r", str(PROJECT / "requirements.txt")],
            check=True,
        )
    return python


def resolve_model(model: str) -> str:
    """A local folder (relative to the project, or absolute) becomes its absolute path; anything else is a Hugging Face id."""
    local = PROJECT / model
    if local.exists():
        return str(local.resolve())
    if Path(model).exists():
        return str(Path(model).resolve())
    return model


def output_dir(forwarded: list[str]) -> Path:
    """Where embedding_bench writes results: --out-dir if given, otherwise results/."""
    if "--out-dir" in forwarded:
        value = forwarded[forwarded.index("--out-dir") + 1]
        return Path(value).resolve()
    return PROJECT / "results"


def result_files(directory: Path) -> set[str]:
    if not directory.exists():
        return set()
    return {p.name for p in directory.glob("benchmark_*")}


# ---------------------------------------------------------------- machine info

def cpu_model() -> str | None:
    system = platform.system()
    if system == "Windows":
        return run_quietly(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
    if system == "Darwin":
        return run_quietly(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def memory_gb() -> float | None:
    system = platform.system()
    if system == "Windows":
        kib = run_quietly(["powershell", "-NoProfile", "-Command",
                           "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize"])
        return round(int(kib) / 1024 / 1024, 1) if kib and kib.isdigit() else None
    if system == "Darwin":
        size = run_quietly(["sysctl", "-n", "hw.memsize"])
        return round(int(size) / 1024**3, 1) if size and size.isdigit() else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError):
        pass
    return None


def gpu_names() -> list[str]:
    system = platform.system()
    if system == "Windows":
        out = run_quietly(["powershell", "-NoProfile", "-Command",
                           "(Get-CimInstance Win32_VideoController).Name"])
        return [line.strip() for line in out.splitlines() if line.strip()] if out else []
    out = run_quietly(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return [line.strip() for line in out.splitlines() if line.strip()] if out else []


def bf16_hardware_support() -> str:
    """Whether the CPU has native bf16 instructions. Only checked on Linux; otherwise 'not checked'."""
    if platform.system() != "Linux":
        return "not checked on this OS"
    try:
        flags = " ".join(
            line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")
        )
    except OSError:
        return "unknown"
    if "avx512_bf16" in flags or "amx_bf16" in flags:
        return "yes (AVX-512 BF16 or AMX)"
    return "no"


def torch_details(python: Path) -> dict:
    code = (
        "import json, torch; "
        "print(json.dumps({'torch': torch.__version__, 'threads': torch.get_num_threads(), "
        "'cpu_capability': torch.backends.cpu.get_cpu_capability()}))"
    )
    out = run_quietly([str(python), "-c", code])
    return json.loads(out) if out else {"torch": "not installed"}


def git_commit() -> str | None:
    return run_quietly(["git", "-C", str(PROJECT), "rev-parse", "HEAD"])


def machine_report(python: Path, command: list[str], exit_code: int, new_files: list[str]) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_bf16_hardware": bf16_hardware_support(),
        "memory_gb": memory_gb(),
        "gpus": gpu_names(),
        "python": platform.python_version(),
        **torch_details(python),
        "git_commit": git_commit(),
        "command": command,
        "exit_code": exit_code,
        "result_files": new_files,
    }


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the embedding benchmark end to end. Other options are passed to embedding_bench.",
        epilog="Anything not listed here (for example --num-pairs, --precisions) goes to embedding_bench.",
    )
    parser.add_argument("--model", default=None,
                        help=f"local model folder or Hugging Face id (default: {DEFAULT_LOCAL_MODEL} if present, "
                             f"else {DEFAULT_HF_MODEL})")
    parser.add_argument("--venv", type=Path, default=PROJECT / ".venv", help="virtual environment location")
    parser.add_argument("--skip-install", action="store_true", help="do not install or update requirements")
    args, forwarded = parser.parse_known_args(argv)

    if args.model is None:
        args.model = DEFAULT_LOCAL_MODEL if (PROJECT / DEFAULT_LOCAL_MODEL).exists() else DEFAULT_HF_MODEL
    model_arg = resolve_model(args.model)

    python = ensure_environment(args.venv, args.skip_install)
    out_dir = output_dir(forwarded)
    before = result_files(out_dir)

    command = [str(python), "-m", "embedding_bench", "--models", model_arg, *forwarded]
    print(f"\nRunning: {' '.join(command)}\n", flush=True)
    exit_code = subprocess.run(command, cwd=PROJECT).returncode

    new_files = sorted(result_files(out_dir) - before)
    report = machine_report(python, command, exit_code, new_files)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"machine_{datetime.now():%Y%m%d-%H%M%S}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nMachine report: {report_path}")
    print(f"Exit code: {exit_code}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
