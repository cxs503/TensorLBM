from __future__ import annotations

import ctypes as ct
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.surface_band import surface_response


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_stationary_and_invalid_requests():
    h = torch.zeros(4, 8, dtype=torch.float64)
    v = torch.zeros(4, 4, 8, dtype=h.dtype)
    kwargs = dict(dx=0.5, dt=0.004, speed=0, steps=10, lower_layers=2, save_every=2)
    eta = surface_response(v, h, **kwargs)
    assert eta.shape == (5, 4, 8)
    assert eta.count_nonzero() == 0
    with pytest.raises(ValueError):
        surface_response(v[:, :, :-1], h[:, :-1], **kwargs)
    with pytest.raises(ValueError):
        surface_response(v + float("nan"), h, **kwargs)
    with pytest.raises(ValueError):
        surface_response(v, h, **{**kwargs, "dt": -1.0})


def test_response_is_driven_by_displacement_and_symmetric():
    h = torch.zeros(4, 24, dtype=torch.float64)
    v = torch.zeros(6, 4, 24, dtype=h.dtype)
    v[-2:, 1:3, 10:14] = 0.3
    kwargs = dict(dx=0.5, dt=0.004, steps=80, speed=3.0, lower_layers=3, sponge=False)
    quiet = surface_response(torch.zeros_like(v), h, **kwargs)
    disturbed = surface_response(v, h, **kwargs)
    assert (disturbed - quiet).abs().max() > 1.0e-5
    torch.testing.assert_close(disturbed, disturbed.flip(1), atol=1.0e-10, rtol=1.0e-9)


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("C++17 benchmark parity requires g++")
    root = Path(__file__).resolve().parents[1] / "examples" / "surface_band"
    out = tmp_path_factory.mktemp("surface") / "band.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-Wno-ignored-attributes",
            str(root / "band.cpp"),
            "-o",
            str(out),
        ],
        check=True,
    )
    func = ct.CDLL(os.fspath(out)).advance
    i, f, p = ct.c_int, ct.c_float, ct.c_void_p
    func.argtypes = [i, i, i, i, f, f, f, f, f, i, i, p, p, p, p, i]
    func.restype = i
    return func


def run(cpu, volume, initial, lower, dx, dt, steps, speed, sponge):
    nz, ny, nx = volume.shape
    snap = np.arange(1, steps + 1, dtype="i")
    result = np.zeros((steps, ny, nx), dtype="f")
    code = cpu(
        nx,
        ny,
        nz,
        lower,
        dx,
        dt,
        speed,
        40.0,
        0.04,
        steps,
        steps,
        snap.ctypes.data,
        volume.ctypes.data,
        initial.ctypes.data,
        result.ctypes.data,
        int(not sponge),
    )
    assert code == 0
    return result


@pytest.mark.parametrize("lower", [0, 4])
def test_reference_matches_cpu_at_every_step(cpu, lower):
    rng = np.random.default_rng(25)
    initial = rng.normal(0, 0.003, (6, 24)).astype("f")
    volume = rng.uniform(0, 0.08, (5, 6, 24)).astype("f")
    dt = 0.5 * (1 / math.sqrt(3)) / 40
    expected = run(cpu, volume, initial, lower, 0.5, dt, 160, 4.0, True)
    actual = surface_response(
        torch.from_numpy(volume),
        torch.from_numpy(initial),
        dx=0.5,
        dt=dt,
        steps=160,
        speed=4.0,
        lower_layers=lower,
    )
    np.testing.assert_allclose(actual.numpy(), expected, atol=2.0e-7, rtol=0)


@pytest.mark.parametrize("wavelength", [8.0, 16.0])
def test_gravity_wave_and_uniform_control(cpu, wavelength):
    # Regression gates for this low-amplitude test only. Also report the
    # amplitude loss; a good period does not validate the wave height.
    dx = 0.25
    k = 2 * math.pi / wavelength
    steps = 2 * math.ceil(5 * 40 / (dx * (1 / math.sqrt(3))))
    dt = 10 / steps
    mode = np.cos(k * (np.arange(64) + 0.5) * dx)
    h = np.tile(0.04 * mode, (4, 1)).astype("f")
    periods = []
    traces = []
    for lower in (0, 8):
        volume = np.zeros((28 - 2 * lower, 4, 64), dtype="f")
        eta = run(cpu, volume, h, lower, dx, dt, steps, 0.0, False)
        mode_trace = 2 * (eta.mean(1) * mode).mean(1)
        idx = np.flatnonzero(mode_trace[:-1] * mode_trace[1:] < 0)
        assert len(idx) >= 5
        cross = dt * (idx + 1 - mode_trace[idx] / (mode_trace[idx + 1] - mode_trace[idx]))
        period = 2 * np.diff(cross).mean()
        exact = 2 * math.pi / math.sqrt(9.81 * k * math.tanh(7 * k))
        assert abs(period / exact - 1) < 0.025
        assert abs(eta.mean((1, 2))).max() < 5.0e-5
        assert abs(mode_trace).max() < 0.041
        assert abs(mode_trace[-int(2 / dt) :]).max() > 0.020
        periods.append(period)
        traces.append(mode_trace)
    assert abs(periods[0] - periods[1]) < 0.004
    assert np.mean((traces[1] - traces[0]) ** 2) ** 0.5 < 0.002
