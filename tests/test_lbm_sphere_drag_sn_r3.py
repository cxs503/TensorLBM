"""R3 regression: checkpoint/resume of the LBM-SPHERE-DRAG-SN-R3 runner.

Context (mission 35553, round 3): the full 12000-step run costs ~140-200 CPU-h,
which exceeds the cluster's 7200 s wall-clock limit on a single 96-128 core job
(the R3 job cj16039 orphan died with no results).  The runner therefore gained
``--ckpt_every`` / ``--resume`` so the run can be split across consecutive
cluster jobs.  A resumed run must reproduce the continuous run's sampled force
history and final Cd exactly (same op sequence from the checkpointed state).

These tests fail on the pre-fix runner (no ``--resume`` support: argparse
rejects the flag, rc != 0) and pass on the fixed runner.

Small-domain smoke case (D=8, 36x32x32, 120 steps, 4 threads) keeps the test
under ~2 min; it validates the checkpoint machinery, not the physics (the
physics gate is the full 12000-step cluster run vs Schiller-Naumann).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "benchmarks" / "LBM-SPHERE-DRAG-SN-R3" / "run.py"


def _load_run_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("r3_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Small case shared by all runs (identical physics-defining parameters).
BASE_ARGS = [
    "--Re",
    "100",
    "--device",
    "cpu",
    "--threads",
    "4",
    "--lat",
    "1.5",
    "--up",
    "1.5",
    "--down",
    "2.0",
    "--sample",
    "20",
    "--ckpt_every",
    "60",
]


def _run(args: list[str], out_dir: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src")
    out_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [sys.executable, str(RUN), *args, "--out_dir", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )


def test_resume_reproduces_continuous_run(tmp_path: Path) -> None:
    """Split run (60 steps + resume to 120) == continuous 120-step run."""
    # (A) continuous reference
    pA = _run(["--D", "8", "--steps", "120", *BASE_ARGS], tmp_path / "A")
    assert pA.returncode == 0, pA.stderr[-2000:]
    hist_a = json.loads((tmp_path / "A" / "cd_history.json").read_text())["history"]
    res_a = json.loads((tmp_path / "A" / "results.json").read_text())

    # (B) first half: 60 steps, writes ckpt_step60.pt
    pB = _run(["--D", "8", "--steps", "60", *BASE_ARGS], tmp_path / "B")
    assert pB.returncode == 0, pB.stderr[-2000:]
    ckpt = tmp_path / "B" / "ckpt_step60.pt"
    assert ckpt.exists(), "checkpoint file not written"

    # (C) resume from 60 to 120
    pC = _run(
        ["--D", "8", "--steps", "120", *BASE_ARGS, "--resume", str(ckpt)],
        tmp_path / "C",
    )
    assert pC.returncode == 0, pC.stderr[-2000:]
    hist_c = json.loads((tmp_path / "C" / "cd_history.json").read_text())["history"]
    res_c = json.loads((tmp_path / "C" / "results.json").read_text())

    # The resumed run's sampled force history must be identical to the
    # continuous run's (same steps, same fx/cd values).
    assert [e["step"] for e in hist_c] == [e["step"] for e in hist_a]
    assert hist_c == hist_a, "resumed Cd history differs from continuous run"
    # Final observables identical (window mean over the same samples).
    for key in ("Cd", "Fx_avg", "Cd_prev_window", "drift_pct", "n_samples", "n_window"):
        assert res_c[key] == res_a[key], f"{key}: {res_c[key]} != {res_a[key]}"
    assert res_c["resumed_from"] == 60


def test_solid_mask_matches_q_field_convention() -> None:
    """R3.1 fix: solid mask and BFL q field must describe the same surface.

    compute_q_sphere tests node (i, j, k) at integer position (i, j, k); the
    pre-fix build_sphere_solid used cell centres (i+0.5), so ~2000 surface
    cells of the 320x280x280 case were solid in one convention and fluid in
    the other (leaky boundary, Cd 0.697 vs verified 1.122).  Pre-fix this
    test fails with a large mismatch count; post-fix it is exactly zero.
    """
    import torch

    from tensorlbm.interpolated_bc import compute_q_sphere

    mod = _load_run_module()
    nx, ny, nz = 80, 60, 60
    cx, cy, cz, R = 30.0, 30.0, 30.0, 15.0
    dev = torch.device("cpu")
    mask = mod.build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)  # same convention source
    zi = torch.arange(nz)
    yi = torch.arange(ny)
    xi = torch.arange(nx)
    zz, yy, xx = torch.meshgrid(zi, yi, xi, indexing="ij")
    node_solid = ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < R * R
    mismatch = int((mask != node_solid).sum())
    assert mismatch == 0, (
        f"{mismatch} cells inconsistent between build_sphere_solid and the "
        "q-field node-position convention (leaky boundary)"
    )


def test_resume_rejects_config_mismatch(tmp_path: Path) -> None:
    """Resuming into a run with different physics params must fail loudly."""
    pB = _run(["--D", "8", "--steps", "60", *BASE_ARGS], tmp_path / "B")
    assert pB.returncode == 0, pB.stderr[-2000:]
    ckpt = tmp_path / "B" / "ckpt_step60.pt"
    assert ckpt.exists()

    # D=10 changes the domain size -> meta mismatch on nx/ny/nz.
    p = _run(
        ["--D", "10", "--steps", "120", *BASE_ARGS, "--resume", str(ckpt)],
        tmp_path / "D",
    )
    assert p.returncode != 0, "resume with mismatched config must fail"
    assert "config mismatch" in p.stderr, p.stderr[-2000:]
