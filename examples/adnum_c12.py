"""C12: matched D2Q9 collision linearization, spectral scan and modal replay."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.stability import von_neumann as vn
from tensorlbm.stability.collision_linearization import collision_jacobian_batch, collision_map

MODES = ("analytic", "finite_difference", "ad")


def relative(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def timed(fn, device):
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    for _ in range(3):
        fn()
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(7):
        sync()
        start = time.perf_counter()
        out = fn()
        sync()
        times.append(time.perf_counter() - start)
        del out
    peak = torch.cuda.max_memory_allocated(device) - baseline if device.type == "cuda" else None
    return times, peak


def modal_replay(kind, n, tau=0.8, amplitude=1e-6, steps=20):
    """Compare predicted eigenmode to nonlinear collide-stream evolution (CPU FP64)."""
    coll = vn.Collision(kind, tau)
    u = (0.05, 0.0)
    kx, ky = 2 * math.pi / n, 4 * math.pi / n
    a = vn.amplification_matrix(kx, ky, coll, u, derivative_backend="ad")
    eigenvalues, vectors = np.linalg.eig(a)
    j = int(np.argmax(np.abs(eigenvalues)))
    mu, v = eigenvalues[j], vectors[:, j]
    v = v / np.linalg.norm(v)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    phase = np.exp(1j * (kx * x + ky * y))
    base = vn.equilibrium(np.array(1.0), np.array(u[0]), np.array(u[1]))
    f = torch.tensor(base + amplitude * np.real(phase[..., None] * v), dtype=torch.float64)
    op = torch.tensor(coll.operator_matrix(), dtype=f.dtype)
    initial = np.mean((f.numpy() - base) * phase.conj()[..., None], axis=(0, 1))
    errors, observed, predicted = [], [], []
    for t in range(1, steps + 1):
        post = collision_map(f, op)
        f = torch.stack(
            [
                torch.roll(post[..., i], (int(cx), int(cy)), (0, 1))
                for i, (cx, cy) in enumerate(vn.CVEL)
            ],
            dim=-1,
        )
        coeff = np.mean((f.numpy() - base) * phase.conj()[..., None], axis=(0, 1))
        target = initial * mu**t
        errors.append(float(np.linalg.norm(coeff - target) / np.linalg.norm(target)))
        observed.append(float(np.linalg.norm(coeff) / np.linalg.norm(initial)))
        predicted.append(float(abs(mu) ** t))
    assert max(errors) < 1e-5
    return dict(
        kind=kind,
        n=n,
        tau=tau,
        amplitude=amplitude,
        steps=steps,
        eigenvalue=[float(mu.real), float(mu.imag)],
        errors=errors,
        observed=observed,
        predicted=predicted,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", default="c12_evidence.json")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    data = dict(
        schema="adnum-c12/1",
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        machine=platform.machine(),
        device=str(device),
        hardware=torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        dtype="float64",
        threads=1,
        kernel=[],
        scans=[],
        modal=[],
    )
    rng = np.random.default_rng(42)
    for kind in ("bgk", "mrt"):
        op = torch.tensor(
            vn.Collision(kind, 0.8).operator_matrix(), dtype=torch.float64, device=device
        )
        for n in (32, 256, 4096):
            f = torch.tensor(
                vn.equilibrium(
                    np.ones(n), rng.uniform(-0.09, 0.09, n), rng.uniform(-0.09, 0.09, n)
                ).T.copy(),
                dtype=op.dtype,
                device=device,
            )
            ref = collision_jacobian_batch(f, op)
            for mode in MODES:
                out = collision_jacobian_batch(f, op, backend=mode)
                err = relative(out, ref)
                assert err < 1e-8
                del out
                samples, peak = timed(lambda: collision_jacobian_batch(f, op, backend=mode), device)
                data["kernel"].append(
                    dict(
                        kind=kind,
                        cells=n,
                        mode=mode,
                        seconds=samples,
                        error=err,
                        cuda_peak_increment_bytes=peak,
                    )
                )
                print(kind, n, mode, round(1000 * statistics.median(samples), 4), err, flush=True)
        # The existing NumPy stability scan remains CPU for both devices.
        for tau in (0.45, 0.55, 0.8, 1.2):
            for ma in (0.0, 0.15, 0.35):
                coll = vn.Collision(kind, tau)
                u = (ma / math.sqrt(3), 0.0)
                k = np.linspace(0, math.pi, 17)
                ref = vn.lambda_max_grid(coll, k, k, u)
                ad = vn.lambda_max_grid(coll, k, k, u, derivative_backend="ad")
                fd = vn.lambda_max_grid(coll, k, k, u, derivative_backend="finite_difference")
                diff = [float(np.max(np.abs(z - ref))) for z in (ad, fd)]
                # Spectra near repeated eigenvalues need not be differentiable.
                assert max(diff) < 1e-7
                data["scans"].append(
                    dict(
                        kind=kind,
                        tau=tau,
                        ma=ma,
                        n_theta=17,
                        radius=[float(z.max()) for z in (ref, ad, fd)],
                        max_grid_difference=diff,
                    )
                )
        for n in (16, 32, 64):
            data["modal"].append(modal_replay(kind, n))
    Path(args.output).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
