"""Tests for progress lines, durations and the log file."""

import sys

import pytest

from embedding_bench.run.log import duration, log, tee_output


@pytest.mark.parametrize("seconds, text", [(0, "0s"), (42.4, "42s"), (185, "3m05s"), (3725, "1h02m")])
def test_duration(seconds, text):
    assert duration(seconds) == text


def test_log_lines_start_with_the_time(capsys):
    log("hello")
    out = capsys.readouterr().out
    assert out.startswith("[") and out.rstrip().endswith("] hello")


def test_tee_copies_output_and_errors_to_the_log(tmp_path, capsys):
    path = tmp_path / "logs" / "run.log"
    with pytest.raises(RuntimeError):
        with tee_output(path):
            print("to both")
            print("an error line", file=sys.stderr)
            raise RuntimeError("boom")
    text = path.read_text(encoding="utf-8")
    assert "to both" in text and "an error line" in text and "RuntimeError: boom" in text
    assert "to both" in capsys.readouterr().out  # still on the console
    with tee_output(path):
        print("second session")
    assert "to both" in path.read_text(encoding="utf-8")  # appended, not overwritten
