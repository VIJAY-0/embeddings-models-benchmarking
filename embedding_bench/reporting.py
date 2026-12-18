"""Console table and CSV/JSON files for benchmark results."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .config import BenchmarkConfig
from .results import COLUMNS, Column, ResultRow


class TableRenderer:
    """Formats result rows as an aligned plain-text table."""

    def __init__(self, columns: Sequence[Column] = COLUMNS) -> None:
        self._columns = columns

    def render(self, rows: Sequence[ResultRow]) -> str:
        header = [column.label for column in self._columns]
        body = [
            [self._format(getattr(row, column.attribute)) for column in self._columns]
            for row in rows
        ]
        widths = [max([len(h)] + [len(line[i]) for line in body]) for i, h in enumerate(header)]
        fmt = "  ".join(f"{{:<{w}}}" for w in widths)

        lines = ["", fmt.format(*header), "  ".join("-" * w for w in widths)]
        lines.extend(fmt.format(*line) for line in body)
        return "\n".join(lines)

    @staticmethod
    def _format(value: object) -> str:
        if value is None or value == "":
            return "-"
        if isinstance(value, float):
            return f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}"
        return str(value)


class ResultWriter:
    """Writes results to a timestamped CSV and JSON pair in an output directory."""

    def __init__(self, out_dir: Path) -> None:
        self._out_dir = out_dir

    def write(self, rows: Sequence[ResultRow], config: BenchmarkConfig, timestamp: datetime) -> tuple[Path, Path]:
        stem = f"benchmark_{timestamp.strftime('%Y%m%d-%H%M%S')}"
        csv_path = self._out_dir / f"{stem}.csv"
        json_path = self._out_dir / f"{stem}.json"
        self._write_csv(csv_path, rows)
        self._write_json(json_path, rows, config)
        return csv_path, json_path

    @staticmethod
    def _write_csv(path: Path, rows: Sequence[ResultRow]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[c.name for c in COLUMNS])
            writer.writeheader()
            writer.writerows(row.as_record() for row in rows)

    @staticmethod
    def _write_json(path: Path, rows: Sequence[ResultRow], config: BenchmarkConfig) -> None:
        payload = {"args": asdict(config), "results": [row.as_record() for row in rows]}
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
