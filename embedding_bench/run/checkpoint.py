"""Continuing a run that stopped (a crash, a lost cloud session) from the rows it already saved.

A run's results are rewritten after every row, so they always hold everything finished. `--resume` reads
them back, checks the run used the same settings, and runs only the missing rows; rows that failed are
run again. While a model is being measured its fp32 reference (document embeddings and top-10 ranking per
dataset) is also kept on disk, next to the results, so precisions measured after a restart are still
compared with fp32. A model's references are deleted once all its rows have succeeded; while any failed,
they are kept, so the rows `--resume` runs again are still compared with fp32. An unreadable reference
file counts as missing, so it cannot stop a run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Config
from .log import log

if TYPE_CHECKING:
    from ..data.evaluation_sets import EvaluationSet
    from ..measurement.metrics import Reference
    from .results import Result

# The settings that decide what a row measures; a run can only be continued with the same values.
RUN_SETTINGS = ("models", "precisions", "device", "datasets", "data", "max_queries", "max_docs", "timing_docs",
                "max_seq_length", "batch_size", "repeats", "latency_queries", "concurrency", "hourly_cost", "seed")


@dataclass
class PreviousRun:
    path: Path  # the results JSON
    settings: dict[str, Any]
    environment: dict[str, Any]
    resumed_sessions: list[dict[str, Any]] = field(default_factory=list)
    rows: list[Result] = field(default_factory=list)

    @property
    def stem(self) -> Path:
        return self.path.with_suffix("")

    @property
    def finished(self) -> list[Result]:
        return [r for r in self.rows if r.error is None]


def find_previous(target: str, out_dir: Path) -> Path | None:
    """The results JSON to continue: `target` itself ('.csv' or '.json'), or with target 'latest' the most
    recent benchmark_*.json in `out_dir` (None if there is none)."""
    if target != "latest":
        path = Path(target).with_suffix(".json")
        if not path.is_file():
            raise ValueError(f"--resume: no results file {path}")
        return path
    runs = sorted(out_dir.glob("benchmark_*.json"))  # names hold the start time, so they sort by it
    return runs[-1] if runs else None


def load_previous(path: Path) -> PreviousRun:
    from .results import Result

    payload = json.loads(path.read_text(encoding="utf-8"))
    return PreviousRun(path, settings=payload["args"], environment=payload.get("environment", {}),
                       resumed_sessions=payload.get("resumed_sessions", []),
                       rows=[Result.from_record(record) for record in payload["results"]])


def settings_differences(config: Config, previous: PreviousRun) -> list[str]:
    """'name: previous -> now' for every run setting that differs."""
    now = _json_values(asdict(config))
    return [f"{name}: {previous.settings.get(name)!r} -> {now.get(name)!r}"
            for name in RUN_SETTINGS if previous.settings.get(name) != now.get(name)]


def _json_values(values: dict[str, Any]) -> dict[str, Any]:
    """As the values read back from a results JSON look (tuples as lists, paths as strings)."""
    return json.loads(json.dumps(values, default=str))


class ReferenceStore:
    """fp32 references on disk, one .npz per model and dataset, in `<stem>_references/`."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, model: str, evaluation: EvaluationSet, reference: Reference) -> None:
        import numpy as np

        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(model, evaluation.name)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as f:
            np.savez(f, doc_embeddings=reference.doc_embeddings, indices=reference.ranking.indices,
                     fingerprint=np.array(fingerprint(evaluation)))
        os.replace(temporary, path)

    def load(self, model: str, evaluation: EvaluationSet) -> Reference | None:
        """The saved reference, or None if there is none or it was made from different data."""
        import numpy as np

        from ..measurement.metrics import Ranking, Reference

        path = self._path(model, evaluation.name)
        if not path.is_file():
            return None
        try:
            with np.load(path) as saved:
                if str(saved["fingerprint"]) != fingerprint(evaluation):
                    return None
                return Reference(saved["doc_embeddings"], Ranking(saved["indices"], evaluation.relevant))
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as exc:  # damaged or half-synced
            log(f"  WARNING: cannot read the fp32 reference {path} ({type(exc).__name__}: {exc}); "
                "measuring without fidelity columns")
            return None

    def drop(self, model: str) -> None:
        for path in self.directory.glob(f"{_slug(model)}__*.npz"):
            path.unlink()
        if self.directory.is_dir() and not any(self.directory.iterdir()):
            shutil.rmtree(self.directory, ignore_errors=True)

    def _path(self, model: str, dataset: str) -> Path:
        return self.directory / f"{_slug(model)}__{_slug(dataset)}.npz"


def fingerprint(evaluation: EvaluationSet) -> str:
    """A hash of the queries and documents, so a reference is only used with the data it was made from."""
    digest = hashlib.sha256()
    for text in [*evaluation.queries, "\0", *evaluation.documents]:
        digest.update(text.encode("utf-8", "surrogatepass"))
        digest.update(b"\0")
    return digest.hexdigest()


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", name)
