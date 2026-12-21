"""Model folders on disk and downloading them from Hugging Face.

A catalog model lives in `models/<repo name>` (their names are unique); any other Hub model in
`models/<org>--<name>`, so two repos with the same name never share a folder. Everything is downloaded
before the benchmark starts, so a typo, a network problem or a full disk stops the run at once, not hours
into it. Downloads resume if interrupted, and complete models are only checked, not downloaded again.
"""

from __future__ import annotations

import fnmatch
import glob
import posixpath
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .catalog import find_spec

# Not downloaded when a repo has safetensors weights: weights for other frameworks and runtimes.
OTHER_FORMATS = ("*.h5", "*.msgpack", "*.onnx", "*.gguf", "onnx/*", "openvino/*")
# PyTorch weights in older formats: skipped only in a folder that has its own safetensors, since a module
# in a subfolder (2_Dense/pytorch_model.bin) may have no other copy.
TORCH_FORMATS = ("*.bin", "*.pt", "*.pth")
# How the Hub refuses a model (no such repo or revision, private, gated), as opposed to not answering.
REFUSED_STATUSES = (401, 403, 404)
DISK_HEADROOM = 1.05  # want 5% more free space than the files need


class DownloadError(RuntimeError):
    """A model could not be downloaded; the message says what to do."""


def is_hub_id(model: str) -> bool:
    """True for 'org/name' ids that are not local folders."""
    return not Path(model).is_dir() and model.count("/") == 1 and not model.startswith((".", "/"))


def model_folder(model: str, models_dir: Path) -> Path:
    """Where a Hub model is downloaded: `<repo name>` for catalog models, `<org>--<name>` for any other."""
    spec = find_spec(model)
    return models_dir / (spec.repo_name if spec is not None else model.replace("/", "--"))


def model_source(model: str, models_dir: Path) -> str:
    """What to load: an existing folder, else the downloaded copy in `models_dir`, else the hub id."""
    if Path(model).is_dir():
        return str(Path(model).resolve())
    local = model_folder(model, models_dir)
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
    """Download every Hugging Face model in `models` into its folder in `models_dir` (see `model_folder`).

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
    target = model_folder(model, models_dir)
    try:
        info = api.model_info(model, revision=revision, files_metadata=True)
    except Exception as exc:  # RepositoryNotFoundError, GatedRepoError, network errors, ...
        has_copy = model_source(model, models_dir) != model
        if has_copy and not _refused(exc):
            print(f"{model}: cannot reach Hugging Face ({type(exc).__name__}); using the copy in {target}")
            return None
        hint = (f" A copy is in {target}; set HF_HUB_OFFLINE=1 to use it without asking Hugging Face."
                if has_copy else "")
        raise DownloadError(_explain(model, exc) + hint) from exc

    files = [(sibling.rfilename, sibling.size or 0) for sibling in info.siblings]
    ignore = _skipped([name for name, _ in files])
    wanted = [(name, size) for name, size in files if not any(fnmatch.fnmatch(name, p) for p in ignore)]
    missing = sum(size for name, size in wanted if not _complete(target / name, size))
    return _Plan(model, revision, target, ignore, sum(size for _, size in wanted), missing)


def _refused(exc: Exception) -> bool:
    """True when the Hub answered that this model, at this revision, cannot be had, rather than not
    answering at all (a connection error, a timeout, a server error)."""
    return getattr(getattr(exc, "response", None), "status_code", None) in REFUSED_STATUSES


def _skipped(files: list[str]) -> tuple[str, ...]:
    """Patterns for the repo files not to download; none when it has no safetensors weights. PyTorch
    duplicates are listed by exact name, because `*.bin` would also match files in subfolders (fnmatch's
    `*` crosses '/'), such as a module's only copy of its weights."""
    with_safetensors = {posixpath.dirname(name) for name in files if name.endswith(".safetensors")}
    if not with_safetensors:
        return ()
    duplicates = [name for name in files if posixpath.dirname(name) in with_safetensors
                  and any(fnmatch.fnmatch(posixpath.basename(name), p) for p in TORCH_FORMATS)]
    return OTHER_FORMATS + tuple(glob.escape(name) for name in duplicates)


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
        "RevisionNotFoundError": "the pinned revision in embedding_bench/models/catalog.py no longer exists",
    }
    hint = hints.get(type(exc).__name__, "check the network connection to huggingface.co")
    return f"could not download {model} from Hugging Face ({type(exc).__name__}: {exc}). Hint: {hint}."
