#!/usr/bin/env python3
"""Reproduce and check distributed fast-path failure propagation and dump parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-siteadapt-1230-0141-76"


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _reject_nonfinite(value: str) -> None:
    raise ValueError("non-finite JSON constant: %s" % value)


def _parse_sres(stdout: str) -> dict:
    records = [
        json.loads(line[5:], parse_constant=_reject_nonfinite)
        for line in stdout.splitlines()
        if line.startswith("SRES ")
    ]
    if not records:
        raise ValueError("no SRES record")
    return records[-1]


def _sanitize(value, root: Path):
    if isinstance(value, str):
        text = value.replace(str(REPO), "<repo>").replace(str(root), "<tmp>")
        text = text.replace(sys.executable, "<python>")
        return re.sub(r"(?<![\w])/(?:[^\s\"']+)", "<path>", text)
    if isinstance(value, list):
        return [_sanitize(item, root) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize(item, root) for key, item in value.items()}
    return value


def _run(cmd: list[str], root: Path, timeout: float = 25.0) -> dict:
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=REPO,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "sres": _parse_sres(proc.stdout),
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-12:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-12:]),
    }


def _dist_cmd(root: Path, *, steps: int, tag: str, **paths: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--L",
        "4",
        "--p-local",
        "1",
        "--n-nodes",
        "1",
        "--node",
        "0",
        "--threads",
        "1",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--init",
        "uniform",
        "--tag",
        tag,
        "--out-dir",
        str(root),
    ]
    for flag, path in paths.items():
        if path is not None:
            cmd += ["--" + flag.replace("_", "-"), str(path)]
    return cmd


def _cpu_cmd(*, dump_final: Path, dump_w: Path, steps: int = 1) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        "4",
        "--P",
        "1",
        "--threads",
        "1",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--init",
        "uniform",
        "--dump-final",
        str(dump_final),
        "--dump-w",
        str(dump_w),
        "--tag",
        "cpu_reference",
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _shared_memory_leaks(tag: str) -> list[str]:
    leaks: list[str] = []
    for suffix in ("lo0", "hi0", "fp", "slo", "shi", "rlo", "rhi", "fg", "ref", "w"):
        name = "%s_n0_%s" % (tag, suffix)
        try:
            shm = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        shm.close()
        shm.unlink()
        leaks.append(name)
    return leaks


def collect() -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, observed) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed})

    with tempfile.TemporaryDirectory(prefix="tensorlbm_dist_failure_") as tmp:
        root = Path(tmp)
        failure_one = _run(
            _dist_cmd(
                root,
                steps=1,
                tag="tsa76_fail_one_%d" % os.getpid(),
                wfile=root / "missing.npy",
                dump_final=root / "failed_final.npy",
            ),
            root,
        )
        failure_zero = _run(
            _dist_cmd(
                root,
                steps=0,
                tag="tsa76_fail_zero_%d" % os.getpid(),
                wfile=root / "missing.npy",
            ),
            root,
        )
        legal_zero = _run(
            _dist_cmd(root, steps=0, tag="tsa76_legal_zero_%d" % os.getpid()),
            root,
        )
        dist_final = root / "dist_final.npy"
        dist_w = root / "dist_w.npy"
        cpu_final = root / "cpu_final.npy"
        cpu_w = root / "cpu_w.npy"
        legal_dump = _run(
            _dist_cmd(
                root,
                steps=1,
                tag="tsa76_legal_dump_%d" % os.getpid(),
                dump_final=dist_final,
                dump_w=dist_w,
            ),
            root,
        )
        cpu_dump = _run(_cpu_cmd(dump_final=cpu_final, dump_w=cpu_w), root)
        cpu_zero_final = root / "cpu_zero_final.npy"
        cpu_zero_w = root / "cpu_zero_w.npy"
        cpu_zero = _run(
            _cpu_cmd(dump_final=cpu_zero_final, dump_w=cpu_zero_w, steps=0),
            root,
        )

        one_sres = failure_one["sres"]
        zero_sres = failure_zero["sres"]
        legal_zero_sres = legal_zero["sres"]
        dump_sres = legal_dump["sres"]
        cpu_sres = cpu_dump["sres"]
        cpu_zero_sres = cpu_zero["sres"]
        dist_final_array = np.load(dist_final)
        dist_w_array = np.load(dist_w)
        cpu_final_array = np.load(cpu_final)
        cpu_w_array = np.load(cpu_w)
        final_equal = bool(np.array_equal(dist_final_array, cpu_final_array))
        w_equal = bool(np.array_equal(dist_w_array, cpu_w_array))
        force_equal = bool(dump_sres["workers"][0][12][-1][1] == cpu_sres["fx_last"])
        leaks_one = _shared_memory_leaks("tsa76_fail_one_%d" % os.getpid())
        leaks_zero = _shared_memory_leaks("tsa76_fail_zero_%d" % os.getpid())
        leaks_dump = _shared_memory_leaks("tsa76_legal_dump_%d" % os.getpid())

        check("failure_one_step_returns_nonzero", failure_one["returncode"] == 1, failure_one["returncode"])
        check("failure_one_step_under_20s", failure_one["elapsed_s"] < 20.0, failure_one["elapsed_s"])
        check("failure_one_step_reports_exception", "FileNotFoundError" in one_sres.get("error", ""), one_sres.get("error"))
        check("failure_one_step_reports_rank", one_sres.get("worker_errors", [{}])[0].get("rank") == 0, one_sres.get("worker_errors"))
        check("failure_one_step_cleans_shared_memory", not leaks_one, leaks_one)
        check("failure_zero_step_returns_nonzero", failure_zero["returncode"] == 1, failure_zero["returncode"])
        check("failure_zero_step_reports_exception", "FileNotFoundError" in zero_sres.get("error", ""), zero_sres.get("error"))
        check("failure_zero_step_cleans_shared_memory", not leaks_zero, leaks_zero)
        check("legal_zero_step_returns_zero", legal_zero["returncode"] == 0, legal_zero["returncode"])
        check("legal_zero_step_finite", legal_zero_sres["workers"][0][9] is True, legal_zero_sres["workers"][0][9])
        check("legal_zero_step_strict_json", legal_zero_sres["workers"][0][2] == 0.0, legal_zero_sres["workers"][0][2])
        check("cpu_zero_step_returns_zero", cpu_zero["returncode"] == 0, cpu_zero["returncode"])
        check("cpu_zero_step_strict_json", cpu_zero_sres["ms_min"] == 0.0, cpu_zero_sres["ms_min"])
        check("legal_dump_returns_zero", legal_dump["returncode"] == 0 and cpu_dump["returncode"] == 0, [legal_dump["returncode"], cpu_dump["returncode"]])
        check("legal_dump_final_matches_cpu", final_equal, {"dist": _sha256(dist_final), "cpu": _sha256(cpu_final)})
        check("legal_dump_weight_matches_cpu", w_equal, {"dist": _sha256(dist_w), "cpu": _sha256(cpu_w)})
        check("legal_dump_force_matches_cpu", force_equal, {"dist": dump_sres["workers"][0][12][-1][1], "cpu": cpu_sres["fx_last"]})
        check("legal_dump_cleans_shared_memory", not leaks_dump, leaks_dump)

        result = {
            "task_key": TASK_KEY,
            "source_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
            ).stdout.strip(),
            "subject_sha256": {
                name: _sha256(REPO / "src" / "tensorlbm" / name)
                for name in (
                    "suboff_fast_cpu.py",
                    "suboff_fast_dist.py",
                )
            },
            "config": {"L": 4, "p_local": 1, "n_nodes": 1, "threads": 1, "pin": "none", "init": "uniform"},
            "probes": {
                "failure_one_step": failure_one,
                "failure_zero_steps": failure_zero,
                "legal_zero_steps": legal_zero,
                "legal_dump_dist": legal_dump,
                "legal_dump_cpu": cpu_dump,
                "cpu_zero_steps": cpu_zero,
                "dump_comparison": {
                    "final_shape": list(dist_final_array.shape),
                    "weight_shape": list(dist_w_array.shape),
                    "final_dtype": str(dist_final_array.dtype),
                    "weight_dtype": str(dist_w_array.dtype),
                    "final_equal": final_equal,
                    "weight_equal": w_equal,
                    "force_equal": force_equal,
                    "final_max_abs": float(np.max(np.abs(dist_final_array - cpu_final_array))),
                    "weight_max_abs": float(np.max(np.abs(dist_w_array - cpu_w_array))),
                },
            },
            "checks": checks,
            "verdict": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        }
        return _sanitize(result, root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPO / "docs" / "theme_siteadapt_1230_0141_76_evidence.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"verdict": result["verdict"], "checks": len(result["checks"]), "passed": sum(item["passed"] for item in result["checks"]), "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["verdict"] == "PASS" or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
