"""Contract tests for the single-node benchmark SRES evidence gate."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "suboff_fast_cpu_node.py"
_SPEC = importlib.util.spec_from_file_location("suboff_fast_cpu_node_sres_tests", HARNESS)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot load single-node benchmark harness")
MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MODULE)

EXPECTED = {
    "L": 20.0,
    "P": 1,
    "steps": 2,
    "warm": 0,
    "init": "rest",
    "pin": "numa",
    "stream": "slice",
    "re": 1000.0,
    "u_in": 0.06,
    "eps": 0.5,
    "tag": "probe_r",
}


def _record() -> dict:
    return {
        "tag": "probe_r",
        "L": 20.0,
        "grid": [42, 42, 120],
        "n_cells": 211680,
        "P": 1,
        "pin": "numa",
        "stream": "slice",
        "init": "rest",
        "threads": [2],
        "warm": 0,
        "steps": 2,
        "u_in": 0.06,
        "re": 1000.0,
        "eps": 0.5,
        "ms_per_step": 1.0,
        "ms_min": 0.9,
        "mlups": 211.68,
        "setup_s_max": 0.1,
        "wall_s": 2.1,
        "finite": True,
        "fx_last": 1.0,
        "fx_mean_tail": 1.0,
    }


def _stdout(record: dict | None = None, *, done: bool = True, trailing: str = "") -> str:
    payload = json.dumps(_record() if record is None else record, allow_nan=True)
    text = "FX step=2 fx=1 fy=0 fz=0\nSRES " + payload + "\n"
    if done:
        text += "SDONE\n"
    return text + trailing


def test_valid_record_is_accepted_and_bound() -> None:
    parsed = MODULE.parse_sres(_stdout(), expected=EXPECTED)
    assert parsed["steps"] == 2
    assert parsed["finite"] is True


def test_duplicate_sres_is_rejected() -> None:
    text = _stdout(done=False)
    line = next(line for line in text.splitlines() if line.startswith("SRES "))
    with pytest.raises(ValueError, match="exactly one SRES"):
        MODULE.parse_sres(text + line + "\nSDONE\n", expected=EXPECTED)


def test_missing_sdone_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing final SDONE"):
        MODULE.parse_sres(_stdout(done=False), expected=EXPECTED)


def test_non_object_payload_is_rejected() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        MODULE.parse_sres("SRES []\nSDONE\n", expected=EXPECTED)


def test_duplicate_json_key_is_rejected() -> None:
    payload = json.dumps(_record())
    text = "SRES {" + '"steps": 999, ' + payload[1:] + "\nSDONE\n"
    with pytest.raises(ValueError, match="duplicate SRES key"):
        MODULE.parse_sres(text, expected=EXPECTED)


def test_missing_required_field_is_rejected() -> None:
    record = _record()
    record.pop("ms_per_step")
    with pytest.raises(ValueError, match="missing required fields"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_metric_is_rejected(value: float) -> None:
    record = _record()
    record["ms_per_step"] = value
    with pytest.raises(ValueError, match="non-finite JSON constant|finite positive"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_unrepresentably_large_metric_is_rejected() -> None:
    record = _record()
    record["ms_per_step"] = 10**1000
    with pytest.raises(ValueError, match="finite positive"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_finite_false_is_rejected() -> None:
    record = _record()
    record["finite"] = False
    with pytest.raises(ValueError, match="finite must be true"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_trailing_output_after_sdone_is_rejected() -> None:
    with pytest.raises(ValueError, match="follows SDONE"):
        MODULE.parse_sres(_stdout(trailing="NOISE\n"), expected=EXPECTED)


def test_solver_error_record_is_rejected() -> None:
    record = _record()
    record["error"] = "worker failed"
    with pytest.raises(ValueError, match="reports a solver error"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


@pytest.mark.parametrize(
    "key,value",
    [
        ("L", 21.0),
        ("P", 2),
        ("steps", 3),
        ("warm", 1),
        ("init", "uniform"),
        ("pin", "none"),
        ("stream", "roll"),
        ("re", 999.0),
        ("u_in", 0.07),
        ("eps", 0.6),
        ("tag", "wrong"),
    ],
)
def test_configuration_mismatch_is_rejected(key: str, value: object) -> None:
    record = _record()
    record[key] = value
    with pytest.raises(ValueError, match="configuration mismatch"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_grid_product_mismatch_is_rejected() -> None:
    record = _record()
    record["n_cells"] += 1
    with pytest.raises(ValueError, match="grid product"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_duplicate_threads_are_rejected() -> None:
    record = _record()
    record["threads"] = [2, 2]
    with pytest.raises(ValueError, match="unique positive integers"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_boolean_metric_is_rejected() -> None:
    record = _record()
    record["ms_per_step"] = True
    with pytest.raises(ValueError, match="finite positive"):
        MODULE.parse_sres(_stdout(record), expected=EXPECTED)


def test_null_force_tail_is_allowed() -> None:
    record = _record()
    record["fx_last"] = None
    record["fx_mean_tail"] = None
    assert MODULE.parse_sres(_stdout(record), expected=EXPECTED)["fx_last"] is None



def test_negative_force_tail_is_allowed() -> None:
    record = _record()
    record["fx_last"] = -1.0
    record["fx_mean_tail"] = -0.5
    parsed = MODULE.parse_sres(_stdout(record), expected=EXPECTED)
    assert parsed["fx_last"] == -1.0


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        L=20.0,
        P=1,
        threads=2,
        steps=2,
        warm=0,
        init="rest",
        re=1000.0,
        u_in=0.06,
        eps=0.5,
        log_every=1,
        pin="numa",
        stream="slice",
        tag="probe",
    )


def test_run_repeat_rejects_mismatched_solver_output(monkeypatch, tmp_path: Path) -> None:
    record = _record()
    record["steps"] = 3
    completed = subprocess.CompletedProcess(
        args=[], returncode=0, stdout=_stdout(record), stderr=""
    )
    monkeypatch.setattr(MODULE.subprocess, "run", lambda *args, **kwargs: completed)
    monkeypatch.setattr(MODULE, "node_snapshot", lambda: {"n_cpus_allowed": 1})
    monkeypatch.setattr(MODULE, "_rusage_cpu", lambda: (0.0, 0.0))
    rec = MODULE.run_repeat(_args(), 0, tmp_path, ROOT)
    assert "sres" not in rec
    assert "configuration mismatch for steps" in rec["error"]


def _successful_repeat(repeat: int) -> dict:
    return {
        "repeat": repeat,
        "sres": _record(),
        "wall_external_s": 2.1,
        "cpu_total_s": 2.0,
        "cpu_util": 1.0,
        "mean_cores": 1.0,
    }


def test_main_returns_failure_when_any_repeat_fails(monkeypatch, tmp_path: Path) -> None:
    calls = {"count": 0}

    def fake_run_repeat(args, repeat_idx, work_dir, repo_root):
        calls["count"] += 1
        if calls["count"] == 1:
            return _successful_repeat(1)
        return {"repeat": 2, "error": "injected failure"}

    monkeypatch.setattr(MODULE, "run_repeat", fake_run_repeat)
    monkeypatch.setattr(MODULE, "numa_layout", lambda: {"domains_with_allowed_cpus": 1})
    monkeypatch.setattr(MODULE, "node_snapshot", lambda: {})
    monkeypatch.setattr(MODULE, "_sha256", lambda path: "a" * 64)
    out = tmp_path / "partial.json"
    rc = MODULE.main(
        [
            "--L",
            "20",
            "--P",
            "1",
            "--steps",
            "2",
            "--repeats",
            "2",
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 1
    assert report["summary"]["n_ok"] == 1
    assert report["summary"]["n_repeats"] == 2
