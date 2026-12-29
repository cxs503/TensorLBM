"""8/16-rank TCP/gloo equivalence for the environment-initialised sharded AD path.

Extends the merged 2/4-rank container verification (``test_suboff_ad_shard_tcp``)
to the rank counts the remote L=120 jobs would have used (8 and 16), on the same
small grid (L=12, four steps, fp64, split form, GEMM solver).  The question this
test answers is the one the BLOCKED remote run left open: does the multi-process
gloo path itself run at 16 ranks and stay gradient-consistent with the
single-process reference, or is there a code-path defect that the queue
congestion merely hid?

The reference is the single-process bare-hull rollout; every rank record is
compared against it with relative error at most ``TOL = 1e-12`` (loss, every
force sample, every shape gradient).  A machine-readable evidence record is
written under ``docs/evidence/theme_adapp_1229_1538_41/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import pytest
import torch
import torch.distributed as dist

import tensorlbm
from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import free_port, merge_results

L = 12.0
STEPS = 4
THREADS = 2
TOL = 1e-12
REPO = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO / "examples" / "suboff_ad_shard_dist.py"
EVIDENCE_DIR = REPO / "docs" / "evidence" / "theme_adapp_1229_1538_41"


def _cfg() -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype="float64",
        init="rest",
        solver="gemm",
        form="split",
        checkpoint=False,
        mults={},
    )


def _rel(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def _single_process_reference() -> dict:
    torch.set_num_threads(THREADS)
    cfg = _cfg()
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = [float(obstacle_force(p, 1.0 - run.weight)[0]) for p in run.probes]
    loss.backward()
    grads = {}
    for name in DIFF_PARAM_NAMES:
        grad = getattr(geom.params, name).grad
        grads[name] = None if grad is None else float(grad)
    return {"loss": float(loss), "fx": fx, "grads": grads}


def _child_env(rank: int, world_size: int, port: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        OMP_NUM_THREADS=str(THREADS),
        OPENBLAS_NUM_THREADS=str(THREADS),
        MKL_NUM_THREADS=str(THREADS),
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    pkg_parent = str(Path(tensorlbm.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(x for x in (pkg_parent, env.get("PYTHONPATH", "")) if x)
    return env


def _run_tcp(world_size: int, out_dir: Path) -> dict:
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is not available")
    out_dir.mkdir(parents=True, exist_ok=True)
    port = free_port()
    procs = []
    try:
        for rank in range(world_size):
            cmd = [
                sys.executable,
                str(ENTRYPOINT),
                "--L",
                str(L),
                "--steps",
                str(STEPS),
                "--dtype",
                "float64",
                "--no-checkpoint",
                "--out-dir",
                str(out_dir),
                "--local-ranks",
                str(world_size),
                "--node-cpus",
                str(world_size * THREADS),
            ]
            procs.append(
                subprocess.Popen(
                    cmd,
                    cwd=REPO,
                    env=_child_env(rank, world_size, port),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for proc in procs:
            proc.communicate(timeout=300)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for proc in procs:
            if proc.poll() is None:
                proc.wait()
    failures = []
    for rank, proc in enumerate(procs):
        if proc.returncode != 0:
            failures.append(
                f"rank {rank} rc={proc.returncode}\n"
                f"stdout={proc.stdout[-2000:] if proc.stdout else ''}\n"
                f"stderr={proc.stderr[-2000:] if proc.stderr else ''}"
            )
    if failures:
        pytest.fail("\n".join(failures))
    records = [json.loads((out_dir / f"rank{rank}.json").read_text()) for rank in range(world_size)]
    return merge_results(records)


def _compare(record: dict, reference: dict) -> dict:
    rel_fx = [
        _rel(actual, expected)
        for actual, expected in zip(record["fx"], reference["fx"])
    ]
    rel_grad = {
        name: _rel(record["grads"][name], reference["grads"][name])
        for name in DIFF_PARAM_NAMES
    }
    return {
        "world_size": record["world_size"],
        "slabs": [[r["z0"], r["z0"] + r["nzl"]] for r in record["ranks"]],
        "rel_loss": _rel(record["loss"], reference["loss"]),
        "rel_fx": rel_fx,
        "rel_fx_max": max(rel_fx),
        "rel_grad": rel_grad,
        "rel_grad_max": max(rel_grad.values()),
        "tolerance": TOL,
        "pass": (
            _rel(record["loss"], reference["loss"]) <= TOL
            and max(rel_fx) <= TOL
            and max(rel_grad.values()) <= TOL
        ),
        "ad_s": record.get("ad_s", 0.0),
        "halo_s": record.get("halo_s", 0.0),
        "halo_fraction": record.get("halo_fraction", 0.0),
        "halo_calls": record.get("halo_calls"),
    }


@pytest.mark.parametrize("world_size", [8, 16])
def test_environment_initialized_tcp_matches_single_process_at_8_16(
    world_size: int, tmp_path: Path
) -> None:
    record = _run_tcp(world_size, tmp_path / f"world{world_size}")
    reference = _single_process_reference()

    assert record["world_size"] == world_size
    assert len(record["ranks"]) == world_size
    assert [r["nzl"] for r in record["ranks"]] == [
        ((r + 1) * 25) // world_size - (r * 25) // world_size for r in range(world_size)
    ]
    assert all(r["threads"] == THREADS for r in record["ranks"])
    assert all(r["local_ranks"] == world_size for r in record["ranks"])
    assert record["halo_calls"] == 2 * STEPS + 2

    assert _rel(record["loss"], reference["loss"]) <= TOL
    assert len(record["fx"]) == len(reference["fx"]) == STEPS
    for step, (actual, expected) in enumerate(zip(record["fx"], reference["fx"])):
        assert _rel(actual, expected) <= TOL, f"step {step}: {actual!r} vs {expected!r}"
    for name in DIFF_PARAM_NAMES:
        assert _rel(record["grads"][name], reference["grads"][name]) <= TOL, name

    # machine-readable evidence record (committed with the test)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence = _compare(record, reference)
    (EVIDENCE_DIR / f"equivalence_w{world_size}.json").write_text(
        json.dumps(evidence, indent=1, sort_keys=True) + "\n"
    )
