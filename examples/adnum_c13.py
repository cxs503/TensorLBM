"""CPU BFL shape/velocity sensitivities and matched short D2Q9 trajectories."""

import json
import platform
import time
from pathlib import Path

import torch

from tensorlbm.boundary.bfl_linearization import BFLLinearization, rollout, stream
from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back_2d
from tensorlbm.d2q9 import equilibrium, macroscopic

D = torch.float64


def circle(n):
    y, x = torch.meshgrid(torch.arange(n, dtype=D), torch.arange(n, dtype=D), indexing="ij")
    s = ((x - n * 0.5 - 0.173) ** 2 + (y - n * 0.5 + 0.231) ** 2).sqrt() - (n * 0.22 + 0.117)
    op = BFLLinearization(s < 0)
    u = torch.where(op.solid, 0.0, 0.025)
    f = equilibrium(torch.ones_like(s), u, torch.zeros_like(s))
    w = torch.zeros((*s.shape, 2), dtype=D)
    return op, f, s, w


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def couette(delta=0.3, steps=400):
    n, nx = 8, 3
    y = torch.arange(n + 4, dtype=D) - 2 + delta
    H = n - 1 + 2 * delta
    s = torch.minimum(y, H - y)[:, None].expand(-1, nx).clone()
    op = BFLLinearization(s < 0)
    wall = torch.zeros((*s.shape, 2), dtype=D)
    wall[2, :, 0] = 0.02
    dw = torch.zeros_like(wall)
    dw[2, :, 0] = 1.0
    shape = (1 - y / H)[:, None].expand(-1, nx)
    shape = torch.where(op.solid, 0.0, shape)
    u = 0.02 * shape
    f = equilibrium(torch.ones_like(s), u, torch.zeros_like(s))
    # Differentiate the initial profile as well as the wall velocity.
    from tensorlbm.d2q9 import W_EXACT, C

    cx = C[:, 0, None, None]
    cu = cx * u
    df = f.new_tensor(W_EXACT)[:, None, None] * ((3 + 9 * cu) * cx * shape - 3 * u * shape)
    out, d = rollout(op, f, s, wall, steps, direction=(df, torch.zeros_like(s), dw))
    rho, ux, _ = macroscopic(out)
    dx = ((d * C[:, 0, None, None]).sum(0) - ux * d.sum(0)) / rho
    mask = ~op.solid
    return dict(
        delta=delta,
        steps=steps,
        velocity_error=rel(ux[mask], u[mask]),
        velocity_derivative_error=rel(dx[mask], shape[mask]),
    )


def main():
    torch.set_num_threads(1)
    data = dict(
        schema="adnum-c13/1",
        python=platform.python_version(),
        torch=torch.__version__,
        dtype="float64",
        threads=1,
        local=[],
        paths=[],
        couette=[],
    )
    for n in (16, 32, 64):
        op, f, s, w = circle(n)
        g = torch.Generator().manual_seed(42)
        b = f + 0.001 * torch.randn(f.shape, dtype=D, generator=g)
        a = stream(b)
        w = w + 0.001 * torch.randn(w.shape, dtype=D, generator=g)
        args = (a, b, s, w)
        d = tuple(torch.randn(x.shape, dtype=D, generator=g) * 0.01 for x in args)
        original = interpolated_bounce_back_2d(*args[:3], op.solid, wall_velocity=w)
        ref = op.action(*args, *d)
        value_error = rel(op.value(*args), original)
        assert value_error < 1e-13
        for mode in ("analytic", "fd", "ad"):
            op.action(*args, *d, backend=mode)
            ns = []
            for _ in range(7):
                t = time.perf_counter_ns()
                out = op.action(*args, *d, backend=mode)
                ns.append(time.perf_counter_ns() - t)
            err = rel(out, ref)
            assert err < 1e-7
            # Audit only rewritten links too, to avoid masking a boundary error.
            cut_error = rel(out.flatten()[op.target], ref.flatten()[op.target])
            assert cut_error < 1e-7
            data["local"].append(
                dict(
                    n=n,
                    links=len(op.target),
                    backend=mode,
                    ns=ns,
                    error=err,
                    cut_error=cut_error,
                    value_error=value_error,
                )
            )
        op, f, s, w = circle(n)
        direction = (torch.zeros_like(f), -torch.ones_like(s), torch.zeros_like(w))
        ref, dr = rollout(op, f, s, w, 12, direction=direction)
        mass0 = float(f[:, ~op.solid].sum())
        for mode in ("analytic", "fd", "ad"):
            rollout(op, f, s, w, 12, direction=direction, backend=mode)
            rows = []
            for _ in range(5):
                t = time.perf_counter_ns()
                out, dout = rollout(op, f, s, w, 12, direction=direction, backend=mode)
                ns = time.perf_counter_ns() - t
                err = rel(dout, dr)
                verror = rel(out, ref)
                assert err < 1e-6 and verror < 1e-12
                rows.append(
                    dict(
                        ns=ns,
                        error=err,
                        value_error=verror,
                        fluid_mass_drift=abs(float(out[:, ~op.solid].sum()) / mass0 - 1),
                    )
                )
            data["paths"].append(dict(n=n, steps=12, backend=mode, samples=rows))
            print(n, mode, rows[-1], flush=True)
            Path("c13_evidence.json").write_text(json.dumps(data, indent=2) + "\n")
    for delta in (0.3, 0.7):
        row = couette(delta)
        print(row, flush=True)
        assert max(row["velocity_error"], row["velocity_derivative_error"]) < 0.002
        data["couette"].append(row)
    Path("c13_evidence.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
