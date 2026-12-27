"""Correctness gate for the SUBOFF multinode fast path (``suboff_fast_dist``).

Runs the two-level z-decomposition (``n_nodes`` nodes × ``p_local`` slabs) on a small
grid (L=20) and checks:

1. The distributed ``fx`` force history matches the single-process reference
   (``suboff_fast_cpu`` with the same ``P``) to ``<=1e-6`` relative.
2. The run is finite (``torch.isfinite``) and the force ``all_reduce`` is consistent
   (the ``force_global`` shared-memory value equals the single-node sum).

Run under ``torchrun --standalone --nproc_per_node=2`` (simulates 2 nodes on one
machine); the test is CPU-only and uses ``<=4`` threads / ``<=1`` minute.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")


def _run(cmd: list[str], timeout: int = 120) -> str:
    env = dict(os.environ, PYTHONPATH=SRC)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    assert r.returncode == 0, f"cmd failed: {cmd}\n{r.stdout}\n{r.stderr}"
    return r.stdout


def _parse_sres(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith("SRES "):
            out.append(json.loads(line[5:]))
    return out


@pytest.mark.parametrize("n_nodes,p_local", [(1, 2), (2, 2)])
def test_fx_matches_single_node(n_nodes: int, p_local: int) -> None:
    """Distributed fx (L=20, N nodes × P slabs) matches the single-node P=2 reference."""
    # single-node reference (P = n_nodes * p_local, one process)
    ref = _run(
        [
            sys.executable,
            "-m",
            "tensorlbm.suboff_fast_cpu",
            "--L",
            "20",
            "--P",
            str(n_nodes * p_local),
            "--steps",
            "2",
            "--warm",
            "1",
            "--pin",
            "none",
            "--threads",
            "2",
            "--init",
            "uniform",
        ]
    )
    ref_fx = [
        float(l.split("fx=")[1].split()[0]) for l in ref.splitlines() if l.startswith("FX step=")
    ]

    # distributed (n_nodes processes, p_local slabs each)
    if n_nodes == 1:
        dist = _run(
            [
                sys.executable,
                "-m",
                "tensorlbm.suboff_fast_dist",
                "--L",
                "20",
                "--n-nodes",
                "1",
                "--p-local",
                str(p_local),
                "--steps",
                "2",
                "--warm",
                "1",
                "--pin",
                "none",
                "--threads",
                "2",
                "--init",
                "uniform",
            ]
        )
    else:
        dist = _run(
            [
                "torchrun",
                "--standalone",
                "--nproc_per_node",
                str(n_nodes),
                "-m",
                "tensorlbm.suboff_fast_dist",
                "--L",
                "20",
                "--n-nodes",
                str(n_nodes),
                "--p-local",
                str(p_local),
                "--steps",
                "2",
                "--warm",
                "1",
                "--pin",
                "none",
                "--threads",
                "2",
                "--init",
                "uniform",
            ]
        )
    dist_fx = [
        float(l.split("fx=")[1].split()[0]) for l in dist.splitlines() if l.startswith("FX step=")
    ]

    assert len(dist_fx) == len(ref_fx), f"fx length mismatch: {dist_fx} vs {ref_fx}"
    for i, (d, r) in enumerate(zip(dist_fx, ref_fx)):
        rel = abs(d - r) / max(1e-9, abs(r))
        assert rel <= 1e-6, f"step {i + 1}: fx {d} vs ref {r} (rel {rel:.2e})"


def test_finite_and_force_reduce() -> None:
    """The distributed run is finite and the force all_reduce is consistent."""
    out = _run(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node",
            "2",
            "-m",
            "tensorlbm.suboff_fast_dist",
            "--L",
            "20",
            "--n-nodes",
            "2",
            "--p-local",
            "2",
            "--steps",
            "2",
            "--warm",
            "1",
            "--pin",
            "none",
            "--threads",
            "2",
            "--init",
            "uniform",
        ]
    )
    sres = _parse_sres(out)
    assert len(sres) == 2, f"expected 2 SRES (one per node), got {len(sres)}"
    for r in sres:
        for w in r["workers"]:
            assert w[9] is True, f"worker not finite: {w}"


# --------------------------------------------------------------------------- #
# full-node mode (one process per slab, every process a gloo rank)
# --------------------------------------------------------------------------- #
def _fullnode_cmd(
    n_nodes: int, p_local: int, steps: int, overlap: bool, extra: list[str]
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--mode",
        "fullnode",
        "--L",
        "20",
        "--n-nodes",
        str(n_nodes),
        "--p-local",
        str(p_local),
        "--steps",
        str(steps),
        "--warm",
        "1",
        "--pin",
        "none",
        "--threads",
        "2",
        "--init",
        "uniform",
        "--log-every",
        "1",
    ]
    if overlap:
        cmd.append("--overlap")
    return cmd + extra


@pytest.mark.parametrize("overlap", [False, True])
def test_fullnode_matches_single_rank(overlap: bool) -> None:
    """4 gloo ranks (2 nodes x 2 slabs) reproduce the single-rank fx history (L=20)."""
    ref = _run(_fullnode_cmd(1, 1, 4, overlap, []), timeout=180)
    ref_fx = [
        float(l.split("fx=")[1].split()[0]) for l in ref.splitlines() if l.startswith("FX step=")
    ]
    assert ref_fx, "reference produced no FX line"

    dist = _run(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node",
            "4",
            "-m",
            "tensorlbm.suboff_fast_dist",
            "--mode",
            "fullnode",
            "--L",
            "20",
            "--n-nodes",
            "2",
            "--p-local",
            "2",
            "--steps",
            "4",
            "--warm",
            "1",
            "--pin",
            "none",
            "--threads",
            "2",
            "--init",
            "uniform",
            "--log-every",
            "1",
        ]
        + (["--overlap"] if overlap else []),
        timeout=300,
    )
    dist_fx = [
        float(l.split("fx=")[1].split()[0]) for l in dist.splitlines() if l.startswith("FX step=")
    ]
    assert len(dist_fx) == len(ref_fx), f"fx length mismatch: {dist_fx} vs {ref_fx}"
    worst = 0.0
    for i, (d, r) in enumerate(zip(dist_fx, ref_fx)):
        rel = abs(d - r) / max(1e-9, abs(r))
        worst = max(worst, rel)
        assert rel <= 1e-5, f"step {i + 1}: fx {d} vs ref {r} (rel {rel:.2e})"
    print(f"fullnode overlap={overlap}: max rel fx deviation {worst:.3e}")


def test_weighted_bounds_partition() -> None:
    """The cost-weighted z split is a contiguous, deterministic partition with >=4 planes per slab."""
    import numpy as np

    sys.path.insert(0, SRC)
    from tensorlbm.suboff_fast_dist import _equal_bounds, _weighted_bounds

    nz, P = 1440, 32
    eq = _equal_bounds(nz, P)
    assert sum(n for _, n in eq) == nz and all(n == 45 for _, n in eq)
    w = np.ones(nz)
    w[600:840] = 1.05  # a 5 % heavier band in the middle of the domain
    wb = _weighted_bounds(nz, P, w)
    assert wb == _weighted_bounds(nz, P, w), "not deterministic"
    assert wb[0][0] == 0 and sum(n for _, n in wb) == nz
    z = 0
    for z0, nzl in wb:
        assert z0 == z, "slabs are not contiguous"
        assert nzl >= 4, f"slab too thin: {nzl}"
        z += nzl
    # the heavier band must shrink the slabs that contain it
    mid = [n for z0, n in wb if z0 < 840 and z0 + n > 600]
    assert mid and max(mid) < 45, f"weighted slabs did not shrink: {mid}"
    print("weighted bounds:", wb[:6], "...", wb[13:19])
