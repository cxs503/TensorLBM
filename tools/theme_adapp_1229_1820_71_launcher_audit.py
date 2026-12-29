#!/usr/bin/env python3
"""Reproduce and verify fail-closed behavior of the distributed AD launchers."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SCHEMA = "distributed-ad-launcher-audit/1"
TOLERANCE = 1e-12
CASES = ("nonzero_single_stale", "nonzero_complete_stale", "timeout_stale", "zero_world")

_PROBE = r"""
import json
import sys
import tempfile
from pathlib import Path

from tensorlbm.suboff_ad_shard import launch_sharded

case, result_path = sys.argv[1], sys.argv[2]
cfg = {
    "L": 12.0,
    "n_steps": 1,
    "device": "cpu",
    "dtype": "float64",
    "solver": "gemm",
    "form": "split",
    "backward_precision": "float64",
    "checkpoint": False,
    "mults": {},
}
world_size = 2
timeout_s = 30.0
stale_ranks = 1
if case == "nonzero_single_stale":
    cfg["dtype"] = "not-a-dtype"
elif case == "nonzero_complete_stale":
    cfg["dtype"] = "not-a-dtype"
    stale_ranks = 2
elif case == "timeout_stale":
    cfg["L"] = 120.0
    timeout_s = 0.01
elif case == "zero_world":
    world_size = 0
else:
    raise SystemExit("unknown case: " + case)

with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    for rank in range(stale_ranks):
        (out / f"rank{rank}.json").write_text(
            json.dumps({"rank": rank, "world_size": world_size, "loss": 999.0,
                        "grads": {}, "stale": True}),
            encoding="utf-8",
        )
    try:
        record = launch_sharded(cfg, world_size, str(out), threads=1, timeout_s=timeout_s)
    except Exception as exc:
        result = {
            "case": case,
            "raised": True,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    else:
        result = {
            "case": case,
            "raised": False,
            "returned_stale": bool(record.get("stale")),
            "returned_ranks": len(record.get("ranks", [])),
            "return_codes": record.get("return_codes"),
            "aborted": record.get("aborted"),
            "returned_loss": record.get("loss"),
        }
    result["stale_files_after"] = sorted(p.name for p in out.glob("rank*.json"))
    Path(result_path).write_text(json.dumps(result, indent=1), encoding="utf-8")
"""

_SUMMARY = r"""
import json
import sys
import tempfile
from pathlib import Path

from tensorlbm.suboff_ad_shard import main

result_path = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    summary = out / "summary.json"
    summary.write_text(json.dumps({"stale": True, "loss": 999.0}), encoding="utf-8")
    try:
        main(
            [
                "--L", "12.0",
                "--steps", "1",
                "--dtype", "not-a-dtype",
                "--world-size", "2",
                "--threads", "1",
                "--out-dir", str(out),
                "--no-checkpoint",
            ]
        )
    except Exception as exc:
        result = {
            "raised": True,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
    else:
        result = {"raised": False, "returned": True}
    result["summary_exists_after"] = summary.exists()
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
"""

_NUMERICAL = r"""
import json
import sys
import tempfile
from pathlib import Path

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import launch_sharded

result_path = Path(sys.argv[1])
torch.set_num_threads(1)
cfg_dict = {
    "L": 12.0,
    "n_steps": 2,
    "device": "cpu",
    "dtype": "float64",
    "solver": "gemm",
    "form": "split",
    "backward_precision": "float64",
    "checkpoint": False,
    "mults": {},
}

def rel(actual, expected):
    if actual is None or expected is None:
        return 0.0 if actual is None and expected is None else float("inf")
    if actual == expected:
        return 0.0
    return abs(actual - expected) / max(abs(expected), 1e-300)

with tempfile.TemporaryDirectory() as td:
    out = Path(td)
    for rank in range(2):
        (out / f"rank{rank}.json").write_text(
            json.dumps({"rank": rank, "world_size": 2, "loss": 999.0,
                        "grads": {}, "stale": True}),
            encoding="utf-8",
        )
    record = launch_sharded(
        cfg_dict,
        2,
        str(out),
        threads=1,
        timeout_s=90,
        extra_args=("--steps", "2"),
    )

cfg = SuboffAdConfig(**cfg_dict)
geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
run = suboff_bare_hull_rollout(geom, cfg)
loss = suboff_drag_loss(run, cfg)
fx = [float(obstacle_force(probe, 1.0 - run.weight)[0]) for probe in run.probes]
loss.backward()
grads = {}
for name in DIFF_PARAM_NAMES:
    grad = getattr(geom.params, name).grad
    grads[name] = None if grad is None else float(grad)

grad_rel = {name: rel(record["grads"][name], grads[name]) for name in DIFF_PARAM_NAMES}
fx_rel = [rel(a, b) for a, b in zip(record["fx"], fx)]
result = {
    "world_size": 2,
    "L": cfg.L,
    "steps": cfg.n_steps,
    "dtype": cfg.dtype,
    "return_codes": record["return_codes"],
    "stale_replaced": all("stale" not in rank for rank in record["ranks"]),
    "loss_reference": float(loss),
    "loss_distributed": float(record["loss"]),
    "rel_loss": rel(float(record["loss"]), float(loss)),
    "fx_reference": fx,
    "fx_distributed": record["fx"],
    "rel_fx": fx_rel,
    "rel_fx_max": max(fx_rel),
    "grads_reference": grads,
    "grads_distributed": record["grads"],
    "rel_grad": grad_rel,
    "rel_grad_max": max(grad_rel.values()),
    "tolerance": 1e-12,
}
result["pass"] = bool(
    result["stale_replaced"]
    and result["return_codes"] == [0, 0]
    and result["rel_loss"] <= result["tolerance"]
    and result["rel_fx_max"] <= result["tolerance"]
    and result["rel_grad_max"] <= result["tolerance"]
)
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_json(code: str, source_root: Path, args: list[str], timeout: int = 120) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(source_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    with tempfile.TemporaryDirectory() as td:
        result_path = Path(td) / "result.json"
        proc = subprocess.run(
            [sys.executable, "-c", code, *args, str(result_path)],
            cwd=source_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"probe child failed with rc={proc.returncode}: {proc.stderr[-2000:]}"
            )
        return json.loads(result_path.read_text(encoding="utf-8"))


def _extract_pre_fix(ref: str, dest: Path) -> None:
    archive = subprocess.check_output(["git", "archive", ref, "src/tensorlbm"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(dest)


def _markdown(payload: dict) -> str:
    lines = [
        "# Distributed AD launcher fail-closed audit",
        "",
        "## Scope",
        "",
        "The audit exercises real child processes and real rank JSON files. It covers stale-output",
        "reuse after non-zero exit, stale-output reuse after timeout, a complete-looking stale result,",
        "and the zero-world boundary. A two-rank FP64 rollout checks that the fix preserves AD gradients.",
        "",
        "## Pre-fix reproduction and fixed behavior",
        "",
        "| case | pre-fix raised | pre-fix returned stale | fixed raised | disposition |",
        "|---|---:|---:|---:|---|",
    ]
    for case in CASES:
        old = payload["pre_fix"][case]
        new = payload["fixed"][case]
        expected_old = case != "zero_world"
        ok = (not old["raised"]) if expected_old else old["raised"]
        ok = ok and new["raised"]
        lines.append(
            f"| {case} | {str(old['raised']).lower()} | "
            f"{str(old.get('returned_stale', False)).lower()} | {str(new['raised']).lower()} | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
    old_summary = payload["summary_probe"]["pre_fix"]
    new_summary = payload["summary_probe"]["fixed"]
    summary_ok = bool(
        old_summary["raised"]
        and old_summary["summary_exists_after"]
        and new_summary["raised"]
        and not new_summary["summary_exists_after"]
    )
    lines.append(
        f"| cli_summary_stale | {str(old_summary['raised']).lower()} | "
        f"{str(old_summary['summary_exists_after']).lower()} | {str(new_summary['raised']).lower()} | "
        f"{'PASS' if summary_ok else 'FAIL'} |"
    )
    num = payload["numerical_regression"]
    lines.extend(
        [
            "",
            "## Numerical regression",
            "",
            f"Two-rank FP64, L={num['L']}, {num['steps']} steps; tolerance {num['tolerance']:.0e}.",
            "",
            "| quantity | reference | distributed | relative error |",
            "|---|---:|---:|---:|",
            f"| loss | {num['loss_reference']:.17g} | {num['loss_distributed']:.17g} | {num['rel_loss']:.3e} |",
            f"| max per-step force | — | — | {num['rel_fx_max']:.3e} |",
            f"| max shape gradient | — | — | {num['rel_grad_max']:.3e} |",
            "",
            "Per-parameter relative gradient errors:",
            "",
            "| parameter | relative error |",
            "|---|---:|",
        ]
    )
    for name, value in num["rel_grad"].items():
        lines.append(f"| {name} | {value:.3e} |")
    lines.extend(
        [
            "",
            "## Checks",
            "",
            f"- Pre-fix source: `{payload['pre_fix_ref']}` ({payload['pre_fix_source_sha256'][:12]}).",
            f"- Fixed source: `{payload['fixed_commit']}` ({payload['fixed_source_sha256'][:12]}).",
            f"- Failure probes: {payload['summary']['failure_probes_passed']}/{len(CASES) - 1} reproduced and closed.",
            f"- Stale CLI summary removed on failure: {'PASS' if payload['summary']['summary_probe_pass'] else 'FAIL'}.",
            f"- Numerical regression: {'PASS' if num['pass'] else 'FAIL'}.",
            "",
            "## Limitations",
            "",
            "Only single-host loopback transport is exercised. Multi-node transport, concurrent launches",
            "sharing one output directory, and scheduler-specific failure handling are not covered. No",
            "physical field is computed, so no field map or physical convergence curve is applicable.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-fix-ref", default="eae700224")
    parser.add_argument(
        "--output",
        default="docs/evidence/theme_adapp_1229_1820_71/launcher_audit.json",
    )
    parser.add_argument(
        "--markdown",
        default="docs/theme_adapp_1229_1820_71_launcher_audit.md",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    fixed_commit = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"], cwd=repo, text=True
    ).strip()
    with tempfile.TemporaryDirectory() as td:
        old_root = Path(td) / "old"
        old_root.mkdir()
        _extract_pre_fix(args.pre_fix_ref, old_root)
        pre_fix = {case: _run_json(_PROBE, old_root, [case]) for case in CASES}
        pre_fix_summary = _run_json(_SUMMARY, old_root, [])
    fixed = {case: _run_json(_PROBE, repo, [case]) for case in CASES}
    fixed_summary = _run_json(_SUMMARY, repo, [])
    numerical = _run_json(_NUMERICAL, repo, [])

    failure_cases = CASES[:-1]
    failure_passed = sum(
        (not pre_fix[case]["raised"]) and fixed[case]["raised"] for case in failure_cases
    )
    summary_probe_pass = bool(
        pre_fix_summary["raised"]
        and pre_fix_summary["summary_exists_after"]
        and fixed_summary["raised"]
        and not fixed_summary["summary_exists_after"]
    )
    payload = {
        "schema": SCHEMA,
        "pre_fix_ref": args.pre_fix_ref,
        "fixed_commit": fixed_commit,
        "pre_fix_source_sha256": _sha256(
            repo / "src/tensorlbm/suboff_ad_shard.py"
        ),
        "fixed_source_sha256": _sha256(repo / "src/tensorlbm/suboff_ad_shard.py"),
        "environment": {
            "python": platform.python_version(),
            "torch": __import__("torch").__version__,
            "device": "cpu",
        },
        "pre_fix": pre_fix,
        "fixed": fixed,
        "summary_probe": {"pre_fix": pre_fix_summary, "fixed": fixed_summary},
        "numerical_regression": numerical,
        "summary": {
            "failure_probes_passed": failure_passed,
            "failure_probes_total": len(failure_cases),
            "zero_world_fail_closed": fixed["zero_world"]["raised"],
            "summary_probe_pass": summary_probe_pass,
            "numerical_pass": numerical["pass"],
            "pass": bool(
                failure_passed == len(failure_cases)
                and fixed["zero_world"]["raised"]
                and summary_probe_pass
                and numerical["pass"]
            ),
        },
    }
    # The archived pre-fix source is hashed in its own extraction below; this second
    # extraction keeps the recorded identity independent of the fixed worktree.
    with tempfile.TemporaryDirectory() as td:
        old_root = Path(td) / "old"
        old_root.mkdir()
        _extract_pre_fix(args.pre_fix_ref, old_root)
        payload["pre_fix_source_sha256"] = _sha256(
            old_root / "src/tensorlbm/suboff_ad_shard.py"
        )

    output = repo / args.output
    markdown = repo / args.markdown
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    markdown.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=1))
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
