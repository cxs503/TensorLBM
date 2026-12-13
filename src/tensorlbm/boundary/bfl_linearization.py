"""Fixed-topology D2Q9 BFL boundary map and analytic/AD directional derivatives.

Only cut links are evaluated, avoiding 0/0 in uncut SDF denominators.
Matches the existing post-stream solid-side rewrite without collision correction.
Wall density is fixed at one; periodic indexing, CPU FP64 reference.
"""

from __future__ import annotations

import math

import torch
from torch.func import jvp

from tensorlbm.d2q9 import OPPOSITE, C, W

from .interpolated_bounce_back import alpha_bfl


class BFLLinearization:
    def __init__(self, solid):
        if solid.ndim != 2 or solid.dtype != torch.bool or solid.device.type != "cpu":
            raise ValueError("CPU 2D solid mask required")
        self.solid = solid.clone()
        ny, nx = solid.shape
        self.shape = (ny, nx)
        ids = torch.arange(ny * nx).reshape(ny, nx)
        rows = []
        for i in range(1, 9):
            cx, cy = map(int, C[i])
            f = (~solid) & solid.roll((-cy, -cx), (0, 1))
            x = ids[f]
            y = ids.roll((-cy, -cx), (0, 1))[f]
            d = int(OPPOSITE[i])
            behind = (~solid).roll((cy, cx), (0, 1))[f]
            rows.append((x, y, torch.full_like(x, i), torch.full_like(x, d), behind))
        self.x, self.y, self.i, self.d, self.behind = [torch.cat(z) for z in zip(*rows)]
        self.size = ny * nx
        self.target = self.d * self.size + self.y
        if len(self.target) == 0:
            raise ValueError("at least one cut link required")

    def _check(self, a, b, s, w):
        if (
            a.shape != (9, *self.shape)
            or b.shape != a.shape
            or s.shape != self.shape
            or w.shape != (*self.shape, 2)
        ):
            raise ValueError("invalid population, SDF or wall field shape")
        if not all(
            x.dtype == torch.float64 and x.device.type == "cpu" and bool(torch.isfinite(x).all())
            for x in (a, b, s, w)
        ):
            raise ValueError("finite CPU FP64 fields required")
        if not bool(((s < 0) == self.solid).all()) or bool((s == 0).any()):
            raise ValueError("SDF topology changed or node on boundary")

    def _geometry(self, s):
        sf, ss = s.flatten()[self.x], s.flatten()[self.y]
        q = sf / (sf - ss)
        bad = (q < 0.5) & ~self.behind
        used = torch.where(bad, 0.5, q)
        return sf, ss, q, bad, used.clamp(0.05, 0.95)

    def signature(self, s):
        _, _, raw, bad, q = self._geometry(s)
        return torch.stack((bad, raw < 0.05, raw > 0.95, q <= 0.5), -1)

    def _terms(self, a, b, s, w):
        sf, ss, raw, bad, q = self._geometry(s)
        alpha = alpha_bfl(q)
        fi = b.flatten()[self.i * self.size + self.x]
        fd = b.flatten()[self.d * self.size + self.x]
        fs = a.flatten()[self.i * self.size + self.x]
        wall = 3 * W.to(b.dtype)[self.i] * (w.reshape(-1, 2)[self.x] * C[self.i]).sum(-1)
        return sf, ss, raw, bad, q, alpha, fi, fd, fs, wall

    def _value(self, a, b, s, w):
        _, _, _, _, q, alpha, fi, fd, fs, wall = self._terms(a, b, s, w)
        val = (
            (-1 + alpha * (0.5 + q)) * fi
            + (1 - 0.5 * alpha) * fd
            + (1 - alpha * q) * fs
            - alpha * wall
        )
        return a.flatten().scatter(0, self.target, val).reshape_as(a)

    def value(self, a, b, s, w):
        self._check(a, b, s, w)
        return self._value(a, b, s, w)

    def action(self, a, b, s, w, da, db, ds, dw, *, backend="analytic", fd_step=1e-6):
        """JVP for populations, signed distances and moving-wall velocity.

        At q=.5 use the production low branch; at a clipping kink the selected
        branch is not a classical derivative. FD refuses any regime change.
        """
        self._check(a, b, s, w)
        args, directions = (a, b, s, w), (da, db, ds, dw)
        if not all(
            x.shape == y.shape
            and x.dtype == y.dtype
            and x.device == y.device
            and bool(torch.isfinite(x).all())
            for x, y in zip(directions, args)
        ):
            raise ValueError("matching finite directions required")
        if backend == "ad":
            return jvp(self._value, args, directions)[1]
        if backend == "fd":
            if not math.isfinite(fd_step) or fd_step <= 0:
                raise ValueError("positive finite FD step required")
            plus = tuple(x + fd_step * v for x, v in zip(args, directions))
            minus = tuple(x - fd_step * v for x, v in zip(args, directions))
            for p in (plus, minus):
                self._check(*p)
                if not torch.equal(self.signature(p[2]), self.signature(s)):
                    raise ValueError("FD crosses BFL regime")
            return (self._value(*plus) - self._value(*minus)) / (2 * fd_step)
        if backend != "analytic":
            raise ValueError("unknown derivative backend")
        sf, ss, raw, bad, q, alpha, fi, fd, fs, wall = self._terms(a, b, s, w)
        dsf, dss = ds.flatten()[self.x], ds.flatten()[self.y]
        dq = (sf * dss - ss * dsf) / (sf - ss).square()
        dq = torch.where(bad | (raw < 0.05) | (raw > 0.95), 0.0, dq)
        dalpha = torch.where(q <= 0.5, 0.0, -dq / q.square())
        dfi = db.flatten()[self.i * self.size + self.x]
        dfd = db.flatten()[self.d * self.size + self.x]
        dfs = da.flatten()[self.i * self.size + self.x]
        d_wall = 3 * W.to(b.dtype)[self.i] * (dw.reshape(-1, 2)[self.x] * C[self.i]).sum(-1)
        val = (
            (-1 + alpha * (0.5 + q)) * dfi
            + (1 - 0.5 * alpha) * dfd
            + (1 - alpha * q) * dfs
            - alpha * d_wall
            + (dalpha * (0.5 + q) + alpha * dq) * fi
            - 0.5 * dalpha * fd
            - (dalpha * q + alpha * dq) * fs
            - dalpha * wall
        )
        return da.flatten().scatter(0, self.target, val).reshape_as(a)


def stream(f):
    return torch.stack([f[i].roll((int(c[1]), int(c[0])), (0, 1)) for i, c in enumerate(C)])


def collision(f, solid, tau):
    from tensorlbm.d2q9 import equilibrium, macroscopic

    rho, u, v = macroscopic(f)
    eq = equilibrium(rho, u, v)
    return torch.where(solid[None], f, f + (eq - f) / tau)


def collision_action(f, d, solid, tau):
    from tensorlbm.d2q9 import W_EXACT, macroscopic

    rho, u, v = macroscopic(f)
    dr = d.sum(0)
    cx, cy = C[:, 0, None, None], C[:, 1, None, None]
    du = ((cx * d).sum(0) - u * dr) / rho
    dv = ((cy * d).sum(0) - v * dr) / rho
    cu = cx * u + cy * v
    dcu = cx * du + cy * dv
    w = f.new_tensor(W_EXACT)[:, None, None]
    eqd = w * (
        dr * (1 + 3 * cu + 4.5 * cu.square() - 1.5 * (u.square() + v.square()))
        + rho * ((3 + 9 * cu) * dcu - 3 * (u * du + v * dv))
    )
    return torch.where(solid[None], d, d + (eqd - d) / tau)


def rollout(op, f, s, w, steps, *, tau=0.8, backend="analytic", direction=None, fd_step=1e-5):
    """Fixed-topology collision/stream/BFL trajectory and optional directional sensitivity.

    Reference scope: positive densities, fixed relaxation, no forcing, CPU.
    No topology derivative or claim of physical circle-flow validation.
    """
    if type(steps) is not int or steps < 1 or not math.isfinite(tau) or tau <= 0.5:
        raise ValueError("positive steps and tau>.5 required")
    op._check(f, f, s, w)

    def step(q, dist, wall):
        post = collision(q, op.solid, tau)
        return op._value(stream(post), post, dist, wall)

    def check(q):
        if not bool(torch.isfinite(q).all() and (q.sum(0) > 1e-10).all()):
            raise FloatingPointError("nonpositive or nonfinite density")

    def run(q, dist, wall):
        for _ in range(steps):
            check(q)
            q = step(q, dist, wall)
        check(q)
        return q

    if direction is None:
        return run(f, s, w)
    df, ds, dw = direction
    if not all(
        x.shape == y.shape
        and x.dtype == y.dtype
        and x.device == y.device
        and bool(torch.isfinite(x).all())
        for x, y in zip(direction, (f, s, w))
    ):
        raise ValueError("matching finite directions required")
    if backend == "fd":
        if not math.isfinite(fd_step) or fd_step <= 0:
            raise ValueError("positive finite FD step required")
        for sign in (-1, 1):
            sp = s + sign * fd_step * ds
            op._check(f, f, sp, w)
            if not torch.equal(op.signature(sp), op.signature(s)):
                raise ValueError("FD crosses BFL regime")
        a = run(f + fd_step * df, s + fd_step * ds, w + fd_step * dw)
        b = run(f - fd_step * df, s - fd_step * ds, w - fd_step * dw)
        return run(f, s, w), (a - b) / (2 * fd_step)
    if backend not in ("analytic", "ad"):
        raise ValueError("unknown rollout backend")
    for _ in range(steps):
        check(f)
        if backend == "ad":
            f, df = jvp(step, (f, s, w), (df, ds, dw))
        else:
            post = collision(f, op.solid, tau)
            dp = collision_action(f, df, op.solid, tau)
            a, da = stream(post), stream(dp)
            df = op.action(a, post, s, w, da, dp, ds, dw)
            f = op._value(a, post, s, w)
    check(f)
    return f, df
