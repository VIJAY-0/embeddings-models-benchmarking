"""Application entry point: parse arguments, run the benchmark, show and save the results."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from .arguments import CommandLineParser
from .data import data_source_for
from .reporting import ResultWriter, TableRenderer


class BenchmarkApp:
    """Wires together configuration, evaluation data, the runner, and output."""

    def __init__(self, parser: CommandLineParser | None = None) -> None:
        self._parser = parser or CommandLineParser()

    def run(self, argv: Sequence[str] | None = None) -> int:
        config = self._parser.parse(argv)

        # Imported here so --help and argument errors work without the torch / ML stack.
        import torch

        from .runner import BenchmarkRunner

        if config.threads is not None:
            torch.set_num_threads(config.threads)
        print(f"torch threads: {torch.get_num_threads()}")
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        config.out_dir.mkdir(parents=True, exist_ok=True)

        evaluation = data_source_for(config).load(config.num_pairs)
        print(f"Eval set: {len(evaluation)} (query, document) pairs")

        rows = BenchmarkRunner(config, evaluation).run()
        print(TableRenderer().render(rows))

        csv_path, json_path = ResultWriter(config.out_dir).write(rows, config, datetime.now())
        print(f"\nSaved: {csv_path}\n       {json_path}")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return BenchmarkApp().run(argv)
