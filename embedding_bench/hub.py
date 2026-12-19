"""Model folders on disk and downloading them from Hugging Face.

Each model lives in `models/<repo name>`. Everything is downloaded before the benchmark starts, so a
typo, a network problem or a full disk stops the run at once, not hours into it. Downloads resume if
interrupted, and complete models are only checked, not downloaded again.
"""

from __future__ import annotations

import fnmatch
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .catalog import find_spec

# Not downloaded when a repo has safetensors weights: the same weights in other formats.
DUPLICATE_WEIGHTS = ("*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack", "*.onnx", "*.gguf", "onnx/*", "openvino/*")
DISK_HEADROOM = 1.05  # want 5% more free space than the files need


class DownloadError(RuntimeError):
    """A model could not be downloaded; the message says what to do."""


def is_hub_id(model: str) -> bool:
    """True for 'org/name' ids that are not local folders."""
    return not Path(model).is_dir() and model.count("/") == 1 and not model.startswith((".", "/"))


def model_source(model: str, models_dir: Path) -> str:
    """What to load: an existing folder, else the downloaded copy in `models_dir`, else the hub id."""
    if Path(model).is_dir():
        return str(Path(model).resolve())
    local = models_dir / model.split("/")[-1]
    if (local / "modules.json").is_file() or (local / "config.json").is_file():
        return str(local.resolve())
    return model


@dataclass(frozen=True)
class _Plan:
    model: str
    revision: str | None
    target: Path
    ignore: tuple[str, ...]
    total_bytes: int    # every file the folder will hold
    missing_bytes: int  # what still has to be downloaded


def download_models(
    models: list[str] | tuple[str, ...],
    models_dir: Path,
    api: Any | None = None,
    fetch: Callable[..., Any] | None = None,
) -> None:
    """Download every Hugging Face model in `models` into `models_dir/<repo name>`.

    `api` and `fetch` default to huggingface_hub's HfApi() and snapshot_download (replaceable in tests).
    """
    if api is None or fetch is None:
        from huggingface_hub import HfApi, constants, snapshot_download

        if constants.HF_HUB_OFFLINE:
            print(f"HF_HUB_OFFLINE is set: not downloading; models must already be in {models_dir}")
            return
        api, fetch = api or HfApi(), fetch or snapshot_download

    plans = [plan for model in models if is_hub_id(model) and (plan := _plan(model, models_dir, api))]
    _check_disk_space(sum(plan.missing_bytes for plan in plans), models_dir)

    for plan in plans:
        if plan.missing_bytes == 0:
            print(f"{plan.model}: already downloaded ({plan.total_bytes / 1e9:.1f} GB) in {plan.target}")
            continue
        print(f"{plan.model}: downloading {plan.missing_bytes / 1e9:.1f} GB from Hugging Face into {plan.target} ...",
              flush=True)
        try:
            fetch(repo_id=plan.model, revision=plan.revision, local_dir=str(plan.target),
                  ignore_patterns=list(plan.ignore) or None)
        except Exception as exc:
            raise DownloadError(_explain(plan.model, exc)) from exc


def _plan(model: str, models_dir: Path, api: Any) -> _Plan | None:
    """What to download for one model, or None to use an existing copy when the Hub cannot be reached."""
    spec = find_spec(model)
    revision = spec.revision if spec is not None else None
    try:
        info = api.model_info(model, revision=revision, files_metadata=True)
    except Exception as exc:  # RepositoryNotFoundError, GatedRepoError, network errors, ...
        if model_source(model, models_dir) != model:
            print(f"{model}: cannot reach Hugging Face ({type(exc).__name__}); using the copy in {models_dir}")
            return None
        raise DownloadError(_explain(model, exc)) from exc

    files = [(sibling.rfilename, sibling.size or 0) for sibling in info.siblings]
    ignore = DUPLICATE_WEIGHTS if any(name.endswith(".safetensors") for name, _ in files) else ()
    wanted = [(name, size) for name, size in files if not any(fnmatch.fnmatch(name, p) for p in ignore)]
    target = models_dir / model.split("/")[-1]
    missing = sum(size for name, size in wanted if not _complete(target / name, size))
    return _Plan(model, revision, target, ignore, sum(size for _, size in wanted), missing)


def _complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def _check_disk_space(needed: int, models_dir: Path) -> None:
    if needed == 0:
        return
    models_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(models_dir).free
    if needed * DISK_HEADROOM > free:
        raise DownloadError(
            f"the models need {needed / 1e9:.1f} GB more but only {free / 1e9:.1f} GB is free in {models_dir}. "
            "Free some space, use a larger disk, or benchmark fewer models with --models."
        )


def _explain(model: str, exc: Exception) -> str:
    hints = {
        "RepositoryNotFoundError": "check the id (it is case sensitive), or log in with `hf auth login` if it is private",
        "GatedRepoError": "accept the model's terms on huggingface.co, then log in with `hf auth login` or set HF_TOKEN",
        "RevisionNotFoundError": "the pinned revision in embedding_bench/catalog.py no longer exists",
    }
    hint = hints.get(type(exc).__name__, "check the network connection to huggingface.co")
    return f"could not download {model} from Hugging Face ({type(exc).__name__}: {exc}). Hint: {hint}."
