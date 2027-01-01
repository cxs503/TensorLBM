from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "suboff_mixed_ad.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1940_08_mixed_ad", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

INVALID_MODES = (
    "",
    " ",
    "float32",
    "bfloat16",
    "float64,float64",
    "float32,float32",
    "float64,float32,float64",
    "float32,float64",
    "float64,magic",
    "FLOAT64,float32",
    "float64, float32",
    "float64,,float32",
    "float64,float32,",
    ",float64",
)

VALID_MODES = {
    "float64": ["float64"],
    "float64,float32": ["float64", "float32"],
    "float64,bfloat16": ["float64", "bfloat16"],
    "float64,float32,bfloat16": ["float64", "float32", "bfloat16"],
    "float64,bfloat16,float32": ["float64", "bfloat16", "float32"],
    " float64,float32 ": ["float64", "float32"],
}


@pytest.mark.parametrize("modes", INVALID_MODES)
def test_invalid_modes_fail_before_config_or_rollout(modes, monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("invalid modes reached solver construction")

    monkeypatch.setattr(MODULE, "SuboffAdConfig", forbidden)
    monkeypatch.setattr(MODULE, "suboff_bare_hull_rollout", forbidden)
    with pytest.raises(ValueError, match="--modes"):
        MODULE.main(
            [
                "--device",
                "cpu",
                "--L",
                "4",
                "--steps",
                "1",
                "--modes",
                modes,
            ]
        )
    assert calls == []


@pytest.mark.parametrize(("text", "expected"), VALID_MODES.items())
def test_valid_modes_preserve_order(text, expected):
    assert MODULE.parse_modes(text) == expected


@pytest.mark.parametrize("modes", ["float64", "float64,float32"])
def test_real_micro_comparison_has_explicit_baseline_and_finite_metrics(modes):
    rows = MODULE.run_comparison(modes, device="cpu", L=4, steps=1, re=1000)
    assert len(rows) == len(modes.split(","))
    assert rows[0]["mode"] == "float64"
    assert rows[0]["is_baseline"] is True
    assert rows[0]["baseline_mode"] == "float64"
    assert rows[0]["comparison_reference"] == "float64"
    assert rows[0]["cd_abs_error"] == 0.0
    assert rows[0]["gradient_relative_error"] == 0.0
    for row in rows:
        assert row["schema"] == MODULE.RESULT_SCHEMA
        assert row["requested_modes"] == modes.split(",")
        assert math.isfinite(row["cd"])
        assert math.isfinite(row["shape_gradient"])
        assert math.isfinite(row["cd_abs_error"])
        assert math.isfinite(row["gradient_relative_error"])
        json.dumps(row, allow_nan=False)
    if len(rows) == 2:
        assert rows[1]["mode"] == "float32"
        assert rows[1]["is_baseline"] is False
        assert rows[1]["comparison_reference"] == "float64"
        assert rows[1]["gradient_relative_error"] < 1.0e-4


def test_cli_rejects_missing_baseline_without_emitting_evidence():
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--device",
            "cpu",
            "--L",
            "4",
            "--steps",
            "1",
            "--modes",
            "float32",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert proc.stdout == ""
    assert "ValueError" in proc.stderr
    assert "exactly one 'float64' baseline" in proc.stderr
