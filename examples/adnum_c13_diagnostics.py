"""Original-map replay checks, noncut denominator audit and RSS probes."""

import json
import resource
import subprocess
import sys
from pathlib import Path

import torch

from examples.adnum_c13 import circle, rel
from tensorlbm.boundary.bfl_linearization import BFLLinearization, collision, rollout, stream
from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back_2d


def probe(n, mode):
    torch.set_num_threads(1)

    def setup(n):
        op, f, s, w = circle(n)
        a = stream(f)
        g = torch.Generator().manual_seed(42)
        args = (a, f, s, w)
        d = tuple(0.01 * torch.randn(x.shape, dtype=x.dtype, generator=g) for x in args)
        return op, args, d

    op, args, d = setup(16)
    for _ in range(3):
        op.action(*args, *d, backend=mode)
    op, args, d = setup(n)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = op.action(*args, *d, backend=mode)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        n=n,
        links=len(op.target),
        backend=mode,
        baseline_kib=before,
        peak_kib=after,
        delta_kib=after - before,
        output_bytes=out.numel() * out.element_size(),
    )


def original_paths():
    rows = []
    for n in (16, 32, 64):
        op, f, s, w = circle(n)

        def original(dist):
            u = f.clone()
            for _ in range(12):
                post = collision(u, op.solid, 0.8)
                u = interpolated_bounce_back_2d(stream(post), post, dist, op.solid, wall_velocity=w)
            return u

        out, d = rollout(op, f, s, w, 12, direction=(f * 0, -torch.ones_like(s), w * 0))
        h = 1e-5
        val = original(s)
        fd = (original(s - h) - original(s + h)) / (2 * h)
        row = dict(n=n, value_error=rel(out, val), sensitivity_error=rel(d, fd))
        assert row["value_error"] < 1e-12 and row["sensitivity_error"] < 1e-6
        rows.append(row)
    return rows


def denominator_audit():
    s = torch.full((6, 6), -1.0, dtype=torch.float64)
    s[2:4, :] = 0.2
    s.requires_grad_()
    a = torch.rand(9, 6, 6, dtype=s.dtype, generator=torch.Generator().manual_seed(7))
    op = BFLLinearization(s.detach() < 0)
    w = torch.zeros((6, 6, 2), dtype=s.dtype)
    b = interpolated_bounce_back_2d(a, a, s, op.solid, wall_velocity=w)
    g = torch.autograd.grad(b.sum(), s)[0]
    b = op._value(a, a, s, w)
    good = torch.autograd.grad(b.sum(), s)[0]
    assert bool(good.isfinite().all())
    return dict(
        original_nonfinite_gradient_cells=int((~g.isfinite()).sum()),
        packed_nonfinite_gradient_cells=int((~good.isfinite()).sum()),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        torch.set_num_threads(1)
        data = dict(
            original_paths=original_paths(), denominator_audit=denominator_audit(), memory=[]
        )
        for n in (64, 256):
            for mode in ("analytic", "fd", "ad"):
                row = json.loads(
                    subprocess.check_output(
                        [sys.executable, "-m", "examples.adnum_c13_diagnostics", str(n), mode],
                        text=True,
                    )
                )
                data["memory"].append(row)
                Path("c13_diagnostics.json").write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data, indent=2))
