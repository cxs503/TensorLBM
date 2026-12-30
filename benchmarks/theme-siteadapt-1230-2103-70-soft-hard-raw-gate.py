#!/usr/bin/env python3
"""Raw-evidence and provenance gate for the T11 soft/hard wall comparison.

The cumulative T11 contract validates numerical summaries and run identity, but
its raw-evidence checks are optional.  This wrapper makes raw evidence mandatory
and reads each artifact once through a non-blocking, no-follow regular-file
handle before checking hashes, force statistics, SRES identity, and provenance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import stat
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO / "benchmarks" / "theme-siteadapt-1230-1913-89-soft-hard-contract.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t11_cumulative", CONTRACT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive import guard
    raise RuntimeError("cannot load the cumulative T11 contract")
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)

SCHEMA = "tensorlbm-suboff-soft-hard-raw-evidence/1"
OUTPUT_PREFIX = Path(__file__).name.split("-soft-hard-raw-gate.py")[0]
MAX_RAW_BYTES = 5 * 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SOLVER_MODULE = "tensorlbm.suboff_fast_cpu"


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _strict_int(value: Any, *, minimum: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and (minimum is None or value >= minimum)
    )


def _close(a: Any, b: Any, *, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    return (
        _finite_number(a)
        and _finite_number(b)
        and math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _open_evidence_dir(path: Path) -> int:
    """Open the evidence root atomically without following a root symlink."""
    flags = os.O_RDONLY
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise ValueError("evidence root is not a directory")
        return fd
    except Exception:
        os.close(fd)
        raise


def _read_regular_file_once(
    path: Path | str, *, label: str, dir_fd: int | None = None
) -> bytes:
    """Read one bounded regular file without following links or blocking on FIFOs."""
    flags = os.O_RDONLY
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{label} is not a regular file")
        if info.st_nlink != 1:
            raise ValueError(f"{label} has multiple hard links")
        if info.st_size < 0 or info.st_size > MAX_RAW_BYTES:
            raise ValueError(f"{label} exceeds the raw-evidence size limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_RAW_BYTES:
                raise ValueError(f"{label} exceeds the raw-evidence size limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _load_force_rows(data: bytes) -> np.ndarray:
    rows = np.loadtxt(io.BytesIO(data), comments="#", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.shape[0] == 0:
        raise ValueError(f"invalid force-history shape: {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("non-finite force history")
    rounded = np.rint(rows[:, 0])
    if not np.allclose(rows[:, 0], rounded, rtol=0.0, atol=0.0):
        raise ValueError("non-integer force-history step")
    steps = rounded.astype(np.int64)
    if len(np.unique(steps)) != len(steps) or np.any(np.diff(steps) <= 0):
        raise ValueError("force-history steps are not strictly increasing")
    return rows


def _analyze_force_bytes(data: bytes, sres: dict[str, Any]) -> dict[str, Any]:
    rows = _load_force_rows(data)
    n_tail = max(1, int(len(rows) * 0.1))
    tail = rows[-n_tail:]
    fx = tail[:, 1].astype(np.float64)
    mean = float(fx.mean())
    std = float(fx.std(ddof=0))
    cv = float(std / abs(mean)) if mean != 0.0 else float("inf")
    L = float(sres["L"])
    u_in = float(sres["u_in"])
    r_over_l = float(sres["r_over_l"])
    wetted_area = math.pi * 2.0 * r_over_l * L * L
    cd = mean / (0.5 * u_in * u_in * wetted_area)
    sres_tail = float(sres["fx_mean_tail"])
    return {
        "n_rows": int(len(rows)),
        "n_tail_rows": int(n_tail),
        "tail_fraction": 0.1,
        "tail_step_first": int(tail[0, 0]),
        "tail_step_last": int(tail[-1, 0]),
        "fx_mean_tail": mean,
        "fx_std_tail": std,
        "fx_cv_tail": cv,
        "fx_min_tail": float(fx.min()),
        "fx_max_tail": float(fx.max()),
        "fy_mean_tail": float(tail[:, 2].astype(np.float64).mean()),
        "fz_mean_tail": float(tail[:, 3].astype(np.float64).mean()),
        "wetted_area_lu2": float(wetted_area),
        "cd_tail": float(cd),
        "sres_fx_mean_tail": sres_tail,
        "sres_vs_fx_tail_rel_diff": float(abs(sres_tail - mean) / max(abs(mean), 1e-30)),
    }


def _load_sres_bytes(data: bytes) -> dict[str, Any]:
    records: list[Any] = []
    for line in data.decode("utf-8", errors="strict").splitlines():
        if line.startswith("SRES "):
            records.append(json.loads(line[5:]))
    if len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("expected exactly one SRES object")
    return records[0]


def _expected_command(config: dict[str, Any], arm: str, repeat: int) -> str:
    return (
        "python -m tensorlbm.suboff_fast_cpu --L {L} --P {P} --threads {threads} "
        "--pin {pin} --steps {steps} --warm {warm} --log-every {log_every} "
        "--re {re} --u-in {u_in} --eps {eps} --init rest --wfile <{arm}.npy> "
        "--fx-file <{arm}_fx.txt> --tag <{arm}-r{repeat}>"
    ).format(**dict(config, arm=arm, repeat=repeat))


def _audit_provenance(result: dict[str, Any], reasons: list[str]) -> None:
    if result.get("solver_module") != SOLVER_MODULE:
        reasons.append("provenance solver_module is not canonical")
    for key in ("solver_source_sha256", "script_sha256"):
        if not _is_sha256(result.get(key)):
            reasons.append(f"provenance {key} is not a lowercase SHA-256")
    if not isinstance(result.get("python"), str) or not result["python"].strip():
        reasons.append("provenance python version is missing")
    start = _parse_utc(result.get("utc_start"))
    end = _parse_utc(result.get("utc_end"))
    if start is None:
        reasons.append("provenance utc_start is not a timezone-aware ISO timestamp")
    if end is None:
        reasons.append("provenance utc_end is not a timezone-aware ISO timestamp")
    if start is not None and end is not None and end < start:
        reasons.append("provenance utc_end precedes utc_start")


def _audit_raw_arm(
    arm: dict[str, Any],
    *,
    config: dict[str, Any],
    evidence_fd: int,
    repeat: int,
    reasons: list[str],
) -> None:
    name = arm.get("arm")
    label = f"repeat {repeat} {name}"
    expected: dict[str, str] = {}
    for suffix, key in (
        ("fx.txt", "fx_file"),
        ("stdout.txt", "stdout_file"),
        ("stderr.txt", "stderr_file"),
    ):
        expected[key] = f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r{repeat}_{suffix}"
        if arm.get(key) != expected[key]:
            reasons.append(f"{label} {key} is not canonical")

    wall = arm.get("wall_external_s")
    if not _finite_number(wall) or float(wall) < 0.0:
        reasons.append(f"{label} wall_external_s is not finite and non-negative")
    if arm.get("command_template") != _expected_command(config, str(name), repeat):
        reasons.append(f"{label} command_template does not match config")

    payloads: dict[str, bytes] = {}
    for key, hash_key in (
        ("fx_file", "fx_sha256"),
        ("stdout_file", "stdout_sha256"),
        ("stderr_file", "stderr_sha256"),
    ):
        rel = arm.get(key)
        if rel != expected[key]:
            continue
        try:
            data = _read_regular_file_once(
                rel, label=f"{label} {key}", dir_fd=evidence_fd
            )
        except (OSError, ValueError) as exc:
            reasons.append(f"{label} raw {key} cannot be read safely: {type(exc).__name__}")
            continue
        payloads[key] = data
        if not _is_sha256(arm.get(hash_key)) or _sha256_bytes(data) != arm.get(hash_key):
            reasons.append(f"{label} raw {key} hash mismatch")

    stderr = payloads.get("stderr_file")
    if stderr is not None:
        if not _strict_int(arm.get("stderr_bytes"), minimum=0) or arm["stderr_bytes"] != len(stderr):
            reasons.append(f"{label} stderr_bytes does not match raw stderr")

    fx = payloads.get("fx_file")
    if fx is not None:
        try:
            rows = _load_force_rows(fx)
            steps = [int(v) for v in np.rint(rows[:, 0]).astype(np.int64)]
            schedule = CONTRACT.expected_force_steps(
                int(config["steps"]), int(config["log_every"])
            )
            if steps != schedule:
                reasons.append(f"{label} raw fx steps do not match force schedule")
            recomputed = _analyze_force_bytes(fx, arm["sres"])
            analysis = arm["analysis"]
            for key, expected_value in recomputed.items():
                if key in {"n_rows", "n_tail_rows", "tail_step_first", "tail_step_last", "tail_fraction"}:
                    ok = analysis.get(key) == expected_value
                else:
                    ok = _close(analysis.get(key), expected_value)
                if not ok:
                    reasons.append(f"{label} raw fx does not reproduce analysis {key}")
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(f"{label} raw fx parse failed: {type(exc).__name__}")

    stdout = payloads.get("stdout_file")
    if stdout is not None:
        try:
            if _load_sres_bytes(stdout) != arm.get("sres"):
                reasons.append(f"{label} raw stdout SRES does not match record")
        except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
            reasons.append(f"{label} raw stdout parse failed: {type(exc).__name__}")


def audit_raw(result: Any, evidence_dir: Path | str | None = None) -> dict[str, Any]:
    """Require and validate raw evidence plus runner provenance."""
    if evidence_dir is None:
        return {
            "schema": SCHEMA,
            "verdict": "FAIL",
            "reasons": ["raw evidence_dir is required"],
            "base": CONTRACT.audit_cumulative(result),
            "raw_checks": [],
        }
    try:
        evidence_fd = _open_evidence_dir(Path(evidence_dir))
    except (OSError, ValueError):
        return {
            "schema": SCHEMA,
            "verdict": "FAIL",
            "reasons": ["raw evidence_dir is not a non-symlink directory"],
            "base": CONTRACT.audit_cumulative(result),
            "raw_checks": [],
        }

    base = CONTRACT.audit_cumulative(result)
    reasons: list[str] = []
    checks: list[dict[str, Any]] = []
    try:
        if not isinstance(result, dict):
            return {
                "schema": SCHEMA,
                "verdict": "FAIL",
                "reasons": ["result is not an object"],
                "base": base,
                "raw_checks": checks,
            }
        _audit_provenance(result, reasons)
        config = result.get("config")
        repeats = result.get("repeats")
        if not isinstance(config, dict) or not isinstance(repeats, list):
            reasons.append("result config/repeats are malformed")
        else:
            for index, rep in enumerate(repeats, start=1):
                if not isinstance(rep, dict) or not isinstance(rep.get("arms"), list):
                    reasons.append(f"repeat {index} is malformed")
                    continue
                for arm in rep["arms"]:
                    if not isinstance(arm, dict):
                        reasons.append(f"repeat {index} arm is not an object")
                        continue
                    before = len(reasons)
                    try:
                        _audit_raw_arm(
                            arm,
                            config=config,
                            evidence_fd=evidence_fd,
                            repeat=index,
                            reasons=reasons,
                        )
                    except Exception as exc:  # fail closed on malformed nested input
                        reasons.append(
                            f"repeat {index} {arm.get('arm')} raw audit failed: "
                            f"{type(exc).__name__}"
                        )
                    checks.append(
                        {
                            "name": f"repeat {index} {arm.get('arm')}",
                            "passed": len(reasons) == before,
                        }
                    )
    finally:
        os.close(evidence_fd)
    reasons = [f"base: {reason}" for reason in base.get("reasons", [])] + [
        f"raw: {reason}" for reason in reasons
    ]
    return {
        "schema": SCHEMA,
        "verdict": "PASS"
        if base.get("verdict") == "PASS" and not reasons
        else "FAIL",
        "reasons": reasons,
        "base": base,
        "raw_checks": checks,
    }


def make_valid_result() -> dict[str, Any]:
    """Return a raw-gate-valid fixture with deterministic runner provenance."""
    result = CONTRACT.make_valid_synthetic_result()
    result.update(
        {
            "utc_start": "2026-01-01T00:00:00+00:00",
            "utc_end": "2026-01-01T00:00:01+00:00",
            "solver_module": SOLVER_MODULE,
            "solver_source_sha256": "a" * 64,
            "script_sha256": "b" * 64,
            "python": "3.11.0",
        }
    )
    for index, rep in enumerate(result["repeats"], start=1):
        for arm in rep["arms"]:
            arm["wall_external_s"] = 1.0
            arm["command_template"] = _expected_command(
                result["config"], str(arm["arm"]), index
            )
    return result


def materialize_evidence(result: dict[str, Any], evidence_dir: Path) -> None:
    """Write canonical raw files and bind their hashes into the result bundle."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    config = result["config"]
    schedule = CONTRACT.expected_force_steps(int(config["steps"]), int(config["log_every"]))
    for index, rep in enumerate(result["repeats"], start=1):
        for arm in rep["arms"]:
            name = arm["arm"]
            fx_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r{index}_fx.txt"
            stdout_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r{index}_stdout.txt"
            stderr_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r{index}_stderr.txt"
            fx = arm["analysis"]["fx_mean_tail"]
            fx_data = (
                "# step fx fy fz\n"
                + "".join(f"{step} {fx:.17g} 0 0\n" for step in schedule)
            ).encode("utf-8")
            stdout_data = ("SRES " + json.dumps(arm["sres"], sort_keys=True) + "\n").encode(
                "utf-8"
            )
            stderr_data = b""
            fx_path.write_bytes(fx_data)
            stdout_path.write_bytes(stdout_data)
            stderr_path.write_bytes(stderr_data)
            arm.update(
                {
                    "fx_file": fx_path.name,
                    "stdout_file": stdout_path.name,
                    "stderr_file": stderr_path.name,
                    "fx_sha256": _sha256_bytes(fx_data),
                    "stdout_sha256": _sha256_bytes(stdout_data),
                    "stderr_sha256": _sha256_bytes(stderr_data),
                    "stderr_bytes": len(stderr_data),
                }
            )


def _mutation_specs() -> list[tuple[str, Callable[[dict], None], Callable[[Path], None] | None, bool]]:
    def drop(key: str) -> Callable[[dict], None]:
        return lambda result: result.pop(key, None)

    def set_arm(key: str, value: Any) -> Callable[[dict], None]:
        return lambda result: result["repeats"][0]["arms"][0].__setitem__(key, value)

    def hardlink_fx(root: Path) -> None:
        arm = root / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-soft-r1_fx.txt"
        target = root / "hardlink-target.txt"
        os.link(arm, target)

    return [
        ("missing_solver_module", drop("solver_module"), None, False),
        ("missing_solver_source_sha256", drop("solver_source_sha256"), None, False),
        ("missing_script_sha256", drop("script_sha256"), None, False),
        ("missing_python", drop("python"), None, False),
        ("missing_utc_start", drop("utc_start"), None, False),
        ("missing_utc_end", drop("utc_end"), None, False),
        ("missing_command_template", lambda r: r["repeats"][0]["arms"][0].pop("command_template", None), None, False),
        ("negative_wall_time", set_arm("wall_external_s", -1.0), None, False),
        ("stderr_size_mismatch", set_arm("stderr_bytes", 1), None, False),
        ("hardlinked_fx", lambda r: None, hardlink_fx, False),
        ("symlink_evidence_root", lambda r: None, None, True),
        ("evidence_omitted", lambda r: None, None, False),
    ]


def run_mutation_audit() -> dict[str, Any]:
    """Reproduce twelve residual false accepts and require raw-gate rejection."""
    records: list[dict[str, Any]] = []
    legal_controls: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="t11-raw-audit-") as tmp:
        root = Path(tmp)
        baseline = make_valid_result()
        materialize_evidence(baseline, root / "baseline")
        baseline_old = CONTRACT.audit_cumulative(baseline, evidence_dir=root / "baseline")
        baseline_new = audit_raw(baseline, root / "baseline")
        for name, mutate_result, mutate_fs, symlink_root in _mutation_specs():
            case_dir = root / name
            result = copy.deepcopy(baseline)
            materialize_evidence(result, case_dir)
            mutate_result(result)
            if mutate_fs is not None:
                mutate_fs(case_dir)
            evidence_dir: Path | None = case_dir
            if symlink_root:
                evidence_dir = root / f"{name}-link"
                evidence_dir.symlink_to(case_dir, target_is_directory=True)
            if name == "evidence_omitted":
                old = CONTRACT.audit_cumulative(result)
                new = audit_raw(result, None)
            else:
                old = CONTRACT.audit_cumulative(result, evidence_dir=evidence_dir)
                new = audit_raw(result, evidence_dir)
            records.append(
                {
                    "mutation": name,
                    "legacy_verdict": old["verdict"],
                    "legacy_false_accept": old["verdict"] == "PASS",
                    "raw_verdict": new["verdict"],
                    "rejected": new["verdict"] == "FAIL",
                    "reasons": new["reasons"],
                }
            )

        canonical = copy.deepcopy(baseline)
        materialize_evidence(canonical, root / "control-canonical")
        legal_controls.append(("canonical", audit_raw(canonical, root / "control-canonical")))

        roundtrip = json.loads(json.dumps(baseline))
        materialize_evidence(roundtrip, root / "control-roundtrip")
        legal_controls.append(("json_roundtrip", audit_raw(roundtrip, root / "control-roundtrip")))

        copied = copy.deepcopy(baseline)
        materialize_evidence(copied, root / "control-copied")
        legal_controls.append(("copied_directory", audit_raw(copied, root / "control-copied")))

        warned = copy.deepcopy(baseline)
        materialize_evidence(warned, root / "control-stderr")
        stderr_path = root / "control-stderr" / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-soft-r1_stderr.txt"
        stderr_data = b"non-fatal diagnostic\n"
        stderr_path.write_bytes(stderr_data)
        warned["repeats"][0]["arms"][0]["stderr_sha256"] = _sha256_bytes(stderr_data)
        warned["repeats"][0]["arms"][0]["stderr_bytes"] = len(stderr_data)
        legal_controls.append(("nonempty_stderr", audit_raw(warned, root / "control-stderr")))

    total = len(records)
    legacy_false_accepts = sum(record["legacy_false_accept"] for record in records)
    rejected = sum(record["rejected"] for record in records)
    controls_passed = sum(verdict["verdict"] == "PASS" for _, verdict in legal_controls)
    return {
        "schema": "tensorlbm-suboff-soft-hard-raw-mutations/1",
        "contract_script_sha256": CONTRACT.UPSTREAM._sha256(CONTRACT_PATH),
        "gate_script_sha256": CONTRACT.UPSTREAM._sha256(Path(__file__).resolve()),
        "baseline_legacy_verdict": baseline_old["verdict"],
        "baseline_raw_verdict": baseline_new["verdict"],
        "total": total,
        "legacy_false_accepts": legacy_false_accepts,
        "raw_rejected": rejected,
        "missed": total - rejected,
        "legal_controls": len(legal_controls),
        "legal_controls_passed": controls_passed,
        "records": records,
        "control_records": [
            {"control": name, "verdict": verdict["verdict"], "reasons": verdict["reasons"]}
            for name, verdict in legal_controls
        ],
        "verdict": "PASS"
        if baseline_old["verdict"] == "PASS"
        and baseline_new["verdict"] == "PASS"
        and legacy_false_accepts == total
        and rejected == total
        and controls_passed == len(legal_controls)
        else "FAIL",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    mutations = sub.add_parser("mutations", help="run the twelve-mutation raw-evidence audit")
    mutations.add_argument("--output", required=True)
    mutations.add_argument("--check", action="store_true", help="return zero only when the audit passes")
    audit = sub.add_parser("audit", help="audit one result bundle with mandatory raw evidence")
    audit.add_argument("--result", required=True)
    audit.add_argument("--evidence-dir", required=True)
    audit.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "mutations":
        report = run_mutation_audit()
        _write_json(Path(args.output), report)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "verdict",
                        "total",
                        "legacy_false_accepts",
                        "raw_rejected",
                        "missed",
                        "legal_controls_passed",
                    )
                },
                sort_keys=True,
            )
        )
        return 0 if report["verdict"] == "PASS" else 2
    result_path = Path(args.result)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    verdict = audit_raw(result, Path(args.evidence_dir))
    verdict["gate_script_sha256"] = CONTRACT.UPSTREAM._sha256(Path(__file__).resolve())
    verdict["result_sha256"] = CONTRACT.UPSTREAM._sha256(result_path)
    _write_json(Path(args.output), verdict)
    print(json.dumps({"verdict": verdict["verdict"], "reasons": verdict["reasons"]}, sort_keys=True))
    return 0 if verdict["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
