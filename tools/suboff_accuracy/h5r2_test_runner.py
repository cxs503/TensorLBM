"""Focused contract tests for the H5-r2 runner helpers."""

from __future__ import annotations

import torch

from tensorlbm.control_volume_force import box_control_volume, observe_control_volume_force
from tensorlbm.d3q19 import C, OPPOSITE
from tensorlbm.interpolated_bc_common import bouzidi_bounce_back_3d_common
from tensorlbm.solver3d import stream3d
from tools.suboff_accuracy.h5r2_runner import (
    _apply_sparse_bfl_inplace,
    _control_volume_crop,
    _stream_into,
)


def test_stream_into_matches_reference() -> None:
    torch.manual_seed(7)
    f = torch.randn(19, 5, 6, 7)
    out = torch.empty_like(f)
    _stream_into(f, out)
    assert torch.equal(out, stream3d(f))


def test_sparse_bfl_matches_reference_for_every_direction() -> None:
    torch.manual_seed(11)
    shape = (19, 6, 7, 8)
    f_prev = torch.rand(shape)
    f_new = torch.rand(shape)
    for direction in range(1, 19):
        mask = torch.rand((6, 7, 8)) < 0.08
        mask[0, 0, 0] = False
        mask[-1, -1, -1] = False
        q = 0.15 + 0.7 * torch.rand((6, 7, 8))
        idx = mask.nonzero(as_tuple=False)
        dcx, dcy, dcz = (int(v) for v in C[direction].tolist())
        upstream = idx.clone()
        upstream[:, 0] -= dcz
        upstream[:, 1] -= dcy
        upstream[:, 2] -= dcx
        if bool(((upstream < 0).any()) or (upstream[:, 0] >= 6).any()
                or (upstream[:, 1] >= 7).any() or (upstream[:, 2] >= 8).any()):
            continue
        link = {
            "direction": direction,
            "opposite": int(OPPOSITE[direction]),
            "idx": idx,
            "flat_idx": (idx[:, 0] * 7 + idx[:, 1]) * 8 + idx[:, 2],
            "upstream_flat_idx": (upstream[:, 0] * 7 + upstream[:, 1]) * 8 + upstream[:, 2],
            "q": q[mask],
        }
        got = f_new.clone()
        _apply_sparse_bfl_inplace(got, f_prev, [link])
        expected = bouzidi_bounce_back_3d_common(
            f_new, f_prev, mask, q, direction, lattice="D3Q19"
        )
        assert torch.allclose(got, expected, atol=2.0e-7, rtol=2.0e-7)


def test_cropped_control_volume_force_matches_full_domain() -> None:
    torch.manual_seed(13)
    shape = (18, 18, 22)
    f_old = torch.rand((19,) + shape)
    f_new = torch.rand((19,) + shape)
    f_post = torch.rand((19,) + shape)
    solid = torch.zeros(shape, dtype=torch.bool)
    solid[7:11, 7:11, 9:14] = True
    cv = box_control_volume(shape, x0=5, x1=18, y0=6, y1=13, z0=6, z1=13)
    full = observe_control_volume_force(f_old, f_new, f_post, cv, solid=solid)
    crop, cv_local, solid_local, _ = _control_volume_crop(
        shape, 11.0, 9.0, 9.0, 8.0, solid
    )
    population_crop = (slice(None),) + crop
    cropped = observe_control_volume_force(
        f_old[population_crop],
        f_new[population_crop],
        f_post[population_crop],
        cv_local,
        solid=solid_local,
    )
    assert torch.allclose(cropped.force_on_body, full.force_on_body, atol=2.0e-6, rtol=2.0e-6)


def test_delta_fit_recovers_inverse_length_law() -> None:
    from tools.suboff_accuracy.h5r2_analyze import _fit_delta

    points = [{"L": float(length), "delta_rel": 0.12 * 60.0 / length} for length in (60, 90, 120)]
    fit = _fit_delta(points)
    assert fit["status"] == "ok"
    assert abs(fit["slope"] + 1.0) < 1.0e-12
    assert abs(fit["critical_L_at_2pct"] - 360.0) < 1.0e-9
    assert abs(fit["fixed_slope_minus_one"]["critical_L_at_2pct"] - 360.0) < 1.0e-9


def test_packed_gemm_collision_matches_bgk_reference() -> None:
    from tensorlbm import gemm_step
    from tensorlbm.perf_buffers import LBMStepBuffer
    from tensorlbm.perf_solver import collide_bgk3d_inplace
    from tools.suboff_accuracy.h5r2_runner import _collide_bgk_gemm_inplace, _collision_workspace

    torch.manual_seed(17)
    f = torch.rand(19, 4, 5, 6)
    tau = 0.5104
    kernels = gemm_step.kernels(tau, dtype=torch.float32, device="cpu")
    workspace = _collision_workspace(f, kernels)
    got = f.clone()
    _collide_bgk_gemm_inplace(got, kernels, workspace)
    expected = f.clone()
    buf = LBMStepBuffer.for_lattice("D3Q19", 4, 5, 6, device="cpu")
    collide_bgk3d_inplace(expected, tau, buf)
    assert torch.allclose(got, expected, atol=3.0e-7, rtol=3.0e-7)


def test_c_lattice_tables_match_d3q19() -> None:
    import re
    from pathlib import Path
    from tensorlbm.d3q19 import C, OPPOSITE
    from tools.suboff_accuracy import h5r2_cbackend

    source = h5r2_cbackend._C_SOURCE
    columns = []
    for name in ("CX", "CY", "CZ"):
        match = re.search(rf"static const int {name}\[19\] = \{{(.*?)\}};", source, re.S)
        columns.append([int(value) for value in re.findall(r"-?\d+", match.group(1))])
    assert torch.equal(torch.tensor(columns).T, C)
    match = re.search(r"static const int OPP\[19\] = \{(.*?)\};", source, re.S)
    opposite = [int(value) for value in re.findall(r"-?\d+", match.group(1))]
    assert torch.equal(torch.tensor(opposite), OPPOSITE)


def test_c_backend_matches_python_smoke(tmp_path) -> None:
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    runner = root / "tools/suboff_accuracy/h5r2_runner.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    for wall in ("stair", "bfl"):
        outputs = {}
        for backend in ("python", "c"):
            out = tmp_path / f"{wall}_{backend}.json"
            subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    "--re", "1000",
                    "--ma", "0.1",
                    "--L", "20",
                    "--wall", wall,
                    "--run-id", f"test_{wall}_{backend}",
                    "--out", str(out),
                    "--threads", "2",
                    "--backend", backend,
                    "--smoke-steps", "12",
                    "--sample-interval", "1",
                    "--wall-budget", "120",
                    "--source-commit", "test",
                ],
                cwd=root,
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            outputs[backend] = json.loads(out.read_text())
        py = outputs["python"]
        c = outputs["c"]
        assert abs(py["force"]["C_T"] - c["force"]["C_T"]) <= 1.0e-3 * abs(py["force"]["C_T"])
        py_field = torch.tensor(py["field_slice"]["u_mag"])
        c_field = torch.tensor(c["field_slice"]["u_mag"])
        assert torch.max(torch.abs(py_field - c_field)) < 2.0e-4


def test_half_domain_matches_full_domain_smoke(tmp_path) -> None:
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    runner = root / "tools/suboff_accuracy/h5r2_runner.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    for wall in ("stair", "bfl"):
        outputs = {}
        for half in (False, True):
            out = tmp_path / f"{wall}_{half}.json"
            command = [
                sys.executable, str(runner),
                "--re", "1000", "--ma", "0.1", "--L", "20", "--wall", wall,
                "--run-id", f"test_{wall}_{half}", "--out", str(out),
                "--threads", "2", "--backend", "c",
                "--smoke-steps", "12", "--sample-interval", "1",
                "--wall-budget", "120", "--source-commit", "test",
            ]
            if half:
                command.append("--half-domain")
            subprocess.run(
                command, cwd=root, env=env, check=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            outputs[half] = json.loads(out.read_text())
        full = outputs[False]
        half = outputs[True]
        assert abs(full["force"]["C_T"] - half["force"]["C_T"]) <= 2.0e-3 * abs(full["force"]["C_T"])
        full_field = torch.tensor(full["field_slice"]["u_mag"])
        half_field = torch.tensor(half["field_slice"]["u_mag"])
        assert torch.max(torch.abs(full_field - half_field)) < 3.0e-3
