"""Progress output for long runs: timestamped lines, durations, and a copy of all output in a log file."""

from __future__ import annotations

import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, TextIO


def log(message: str) -> None:
    """Print a line prefixed with the time of day, flushed at once so `tail -f` shows it immediately."""
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def duration(seconds: float) -> str:
    """42s, 3m05s, 1h02m."""
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


class _Tee:
    """A text stream that writes to the console stream and to a log file, flushing the file every time."""

    def __init__(self, stream: TextIO, file: TextIO) -> None:
        self._stream, self._file = stream, file

    def write(self, text: str) -> int:
        self._stream.write(text)
        self._file.write(text)
        self._file.flush()
        return len(text)

    def flush(self) -> None:
        self._stream.flush()
        self._file.flush()

    def __getattr__(self, name: str):  # isatty, fileno, encoding, ... behave like the console's
        return getattr(self._stream, name)


@contextmanager
def tee_output(path: Path) -> Iterator[None]:
    """Append everything printed to stdout and stderr (warnings, tracebacks) to `path` as well."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(sys.argv)}\n")
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(stdout, file), _Tee(stderr, file)
        try:
            yield
        except BaseException:  # the traceback is printed after the streams are restored: keep it in the log
            file.write(traceback.format_exc())
            raise
        finally:
            sys.stdout, sys.stderr = stdout, stderr
