from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "benchmarks" / "theme-siteadapt-1229-1651-07_multinode_smoke.py"
SPEC = importlib.util.spec_from_file_location("multinode_smoke", MODULE_PATH)
assert SPEC and SPEC.loader
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


def test_parser_handles_interleaved_sres_records_without_newline() -> None:
    text = 'SRES {"rank": 0, "finite": true}SRES {"rank": 1, "finite": true}'
    records, forces = smoke._parse_output(text)
    assert [record["rank"] for record in records] == [0, 1]
    assert forces == []


def test_parser_reads_fx_records() -> None:
    text = "FX step=1 fx=1.0 fy=2.0 fz=3.0\nFX step=2 fx=4.0 fy=5.0 fz=6.0\n"
    records, forces = smoke._parse_output(text)
    assert records == []
    assert forces[1] == {"step": 2, "fx": 4.0, "fy": 5.0, "fz": 6.0}


def test_force_deviation_rejects_length_and_step_mismatch() -> None:
    reference = [{"step": 1, "fx": 1.0}]
    assert math.isinf(smoke._max_relative_fx_deviation(reference, []))
    assert math.isinf(smoke._max_relative_fx_deviation(reference, [{"step": 2, "fx": 1.0}]))
    assert smoke._max_relative_fx_deviation(
        reference, [{"step": 1, "fx": 1.000001}]
    ) == pytest.approx(1e-6)
