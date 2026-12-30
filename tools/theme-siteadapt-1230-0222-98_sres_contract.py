#!/usr/bin/env python3
"""Reproduce and check the single-node benchmark SRES evidence contract.

The baseline is a real tiny solver run.  Twelve predeclared mutations are then
applied to its raw stdout.  ``--phase before`` records the legacy acceptance
surface; ``--phase after --check`` requires every mutation to be rejected and
the real harness smoke to remain successful.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "suboff_fast_cpu_node.py"
SOLVER = ROOT / "src" / "tensorlbm" / "suboff_fast_cpu.py"
TAG = "contract_probe_r"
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
    "tag": TAG,
}
MUTATIONS = (
    "duplicate_sres",
    "missing_sdone",
    "non_object_payload",
    "duplicate_json_key",
    "missing_required_field",
    "nonfinite_metric",
    "finite_false",
    "config_mismatch_steps",
    "config_mismatch_rank_count",
    "trailing_after_sdone",
    "solver_error_record",
    "config_mismatch_tag",
)


def _load_harness():
    spec = importlib.util.spec_from_file_location("suboff_fast_cpu_node_contract", HARNESS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _baseline_stdout() -> str:
    proc = _run(
        [
            sys.executable,
            "-m",
            "tensorlbm.suboff_fast_cpu",
            "--L",
            "20",
            "--P",
            "1",
            "--steps",
            "2",
            "--warm",
            "0",
            "--log-every",
            "1",
            "--init",
            "rest",
            "--tag",
            TAG,
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"baseline solver failed rc={proc.returncode}: {proc.stderr[-500:]}")
    return proc.stdout


def _split_baseline(stdout: str) -> tuple[str, str, dict]:
    lines = stdout.splitlines()
    indices = [i for i, line in enumerate(lines) if line.startswith("SRES ")]
    if len(indices) != 1:
        raise RuntimeError(f"baseline must contain exactly one SRES line, found {len(indices)}")
    index = indices[0]
    prefix = "\n".join(lines[:index]) + ("\n" if index else "")
    sres_line = lines[index]
    record = json.loads(sres_line[5:])
    return prefix, sres_line, record


def _with_record(prefix: str, record: dict) -> str:
    return prefix + "SRES " + json.dumps(record, allow_nan=True) + "\nSDONE\n"


def _mutate(name: str, prefix: str, sres_line: str, record: dict) -> str:
    if name == "duplicate_sres":
        return prefix + sres_line + "\n" + sres_line + "\nSDONE\n"
    if name == "missing_sdone":
        return prefix + sres_line + "\n"
    if name == "non_object_payload":
        return prefix + "SRES []\nSDONE\n"
    if name == "duplicate_json_key":
        payload = sres_line[5:]
        return prefix + "SRES {" + '"steps": 999, ' + payload[1:] + "\nSDONE\n"
    if name == "trailing_after_sdone":
        return prefix + sres_line + "\nSDONE\nNOISE\n"
    changed = copy.deepcopy(record)
    if name == "missing_required_field":
        changed.pop("ms_per_step")
    elif name == "nonfinite_metric":
        changed["ms_per_step"] = float("nan")
    elif name == "finite_false":
        changed["finite"] = False
    elif name == "config_mismatch_steps":
        changed["steps"] = EXPECTED["steps"] + 1
    elif name == "config_mismatch_rank_count":
        changed["P"] = EXPECTED["P"] + 1
    elif name == "solver_error_record":
        changed["error"] = "injected solver failure"
    elif name == "config_mismatch_tag":
        changed["tag"] = "wrong_tag"
    else:
        raise KeyError(name)
    return _with_record(prefix, changed)


def _parse(module, text: str):
    parameters = inspect.signature(module.parse_sres).parameters
    if "expected" in parameters:
        return module.parse_sres(text, expected=EXPECTED)
    return module.parse_sres(text)


def _harness_smoke() -> dict:
    with tempfile.TemporaryDirectory(prefix="sres_contract_") as tmp:
        out = Path(tmp) / "harness.json"
        proc = _run(
            [
                sys.executable,
                str(HARNESS),
                "--L",
                "20",
                "--P",
                "1",
                "--steps",
                "2",
                "--warm",
                "0",
                "--log-every",
                "1",
                "--init",
                "rest",
                "--repeats",
                "1",
                "--node-label",
                "contract-node",
                "--tag",
                "contract_probe",
                "--out",
                str(out),
            ]
        )
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"harness smoke failed rc={proc.returncode}: {proc.stdout[-300:]} {proc.stderr[-300:]}"
            )
        report = json.loads(out.read_text(encoding="utf-8"))
    summary = report["summary"]
    repeat = report["repeats"][0]
    checks = {
        "returncode_zero": proc.returncode == 0,
        "complete": report.get("complete") is True,
        "one_success": summary.get("n_ok") == 1 and summary.get("n_repeats") == 1,
        "all_finite": summary.get("all_finite") is True,
        "sres_fields_present": repeat.get("sres_fields_present") is True,
        "config_L": repeat["sres"]["L"] == EXPECTED["L"],
        "config_P": repeat["sres"]["P"] == EXPECTED["P"],
        "config_steps": repeat["sres"]["steps"] == EXPECTED["steps"],
        "config_tag": repeat["sres"]["tag"] == "contract_probe_r",
    }
    if not all(checks.values()):
        raise RuntimeError(f"harness smoke checks failed: {checks}")
    return {"checks": checks, "summary": summary, "sres": repeat["sres"]}


def build_report(phase: str) -> dict:
    module = _load_harness()
    stdout = _baseline_stdout()
    prefix, sres_line, record = _split_baseline(stdout)
    rows = []
    for name in MUTATIONS:
        text = _mutate(name, prefix, sres_line, record)
        try:
            _parse(module, text)
        except Exception as exc:  # noqa: BLE001 - recorded as evidence
            rows.append({"mutation": name, "accepted": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            rows.append({"mutation": name, "accepted": True, "error": ""})
    accepted = sum(row["accepted"] for row in rows)
    return {
        "schema": "tensorlbm.siteadapt.sres_contract.v1",
        "phase": phase,
        "baseline": {
            "solver_source_sha256": hashlib.sha256(SOLVER.read_bytes()).hexdigest(),
            "harness_source_sha256": hashlib.sha256(HARNESS.read_bytes()).hexdigest(),
            "expected": EXPECTED,
            "sres": record,
        },
        "mutations": rows,
        "accepted_count": accepted,
        "rejected_count": len(rows) - accepted,
        "harness_smoke": _harness_smoke(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = build_report(args.phase)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": args.phase,
                "accepted": report["accepted_count"],
                "rejected": report["rejected_count"],
                "harness_checks": report["harness_smoke"]["checks"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    if args.check:
        if args.phase == "before" and report["accepted_count"] < 10:
            print("before-phase expectation failed: fewer than 10 mutations accepted", file=sys.stderr)
            return 1
        if args.phase == "after" and report["accepted_count"] != 0:
            print("after-phase expectation failed: a mutation was accepted", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
