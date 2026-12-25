"""Runs every case of ``scripts/benchmark.py`` on a tiny image, so that it keeps
up with the API."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "benchmark.py"


def test_benchmark_runs(capsys):
    if not SCRIPT.exists():
        pytest.skip("scripts/ is not in the sdist")
    pytest.importorskip("PIL")
    main = runpy.run_path(str(SCRIPT))["main"]

    main(["--size", "16", "--repeat", "1"])

    assert len(capsys.readouterr().out.splitlines()) == 12
