"""Finite-window reverse-mode AD, D2Q9 TRT, fixed BFL topology. CPU, float64."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

CX = [0, 1, 0, -1, 0, 1, -1, -1, 1]
CY = [0, 0, 1, 0, -1, 1, 1, -1, -1]
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]
W = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
FP = torch.float64


class Replay:
    """Developed flow, constant velocity inlet and fixed density outlet."""

    def __init__(self, d=20, u=0.05):
        self.d, self.u = d, u
        self.nx, self.ny = nx, ny = 22 * d + 1, 41 * d // 10
        self.n = n = nx * ny
        self.omega = 1 / (0.5 + 3 * u * d / 100)
        self.odd = 1 / (0.5 + 0.1875 / (3 * u * d / 100))
        self.cx, self.cy, self.w = (torch.tensor(x, dtype=FP)[:, None] for x in (CX, CY, W))
        self.opp = torch.tensor(OPP)
        k = torch.arange(n)
        idx = (
            k[None, :] - torch.tensor(CX)[:, None] - nx * torch.tensor(CY)[:, None]
        ) % n + torch.arange(9)[:, None] * n
        for a in (2, 5, 6):
            idx[a, :nx] = OPP[a] * n + k[:nx]
            idx[OPP[a], -nx:] = a * n + k[-nx:]
        self.idx = idx.flatten()
        self.l = k[::nx]
        self.h = self.l + nx - 1
        z = (torch.arange(ny, dtype=FP) + 0.5) / ny
        self.inlet = 6 * u * z * (1 - z)
        x, y = (k % nx - 2 * d).double(), (k // nx + 0.5).double() - 2 * d
        fixed = x * x + y * y
        self.solid = k[fixed <= (d / 2) ** 2]
        # Always evaluate q on the actual fluid-solid edges, never differentiate a mask.
        self.a, self.i = torch.where(
            (fixed > (d / 2) ** 2) & ((x + self.cx) ** 2 + (y + self.cy) ** 2 <= (d / 2) ** 2)
        )
        a, i = self.a, self.i
        self.b = self.opp[a]
        self.dx = self.cx[a, 0]
        self.dy = self.cy[a, 0]
        self.neighbor = i - (self.dx + nx * self.dy).long()
        self.dot = x[i] * self.dx + y[i] * self.dy
        self.squared = self.dx**2 + self.dy**2
        self.dist = fixed[i]
        self.q = self.q_of(d / 2)
        self.dqdr = -(d / 2) / (self.dot**2 - self.squared * (self.dist - (d / 2) ** 2)).sqrt()
        if not ((self.q > 0) & (self.q <= 1)).all():
            raise ValueError("invalid links")

    def q_of(self, radius):
        return (
            -self.dot - torch.sqrt(self.dot**2 - self.squared * (self.dist - radius**2))
        ) / self.squared

    def step(self, f, q, extra=None, blend=None):
        g = f.flatten().index_select(0, self.idx).view(9, -1)
        # Read both end columns before overwriting unknown populations.
        p = g.index_select(1, self.l)
        h = g.index_select(1, self.h)
        u = self.inlet
        r = (p[0] + p[2] + p[4] + 2 * (p[3] + p[6] + p[7])) / (1 - u)
        v = (p[2] - p[4]) / 2
        g[1, self.l] = p[3] + 2 * r * u / 3
        g[5, self.l] = p[7] + r * u / 6 - v
        g[8, self.l] = p[6] + r * u / 6 + v
        m = h[0] + h[2] + h[4] + 2 * (h[1] + h[5] + h[8]) - 1
        v = (h[2] - h[4]) / 2
        g[3, self.h] = h[1] - 2 * m / 3
        g[7, self.h] = h[5] - m / 6 + v
        g[6, self.h] = h[8] - m / 6 - v
        a, b, i = self.a, self.b, self.i
        out = f[a, i]
        back = torch.where(
            q < 0.5,
            2 * q * out + (1 - 2 * q) * f[a, self.neighbor],
            (out + (2 * q - 1) * f[b, i]) / (2 * q),
        )
        if blend is not None:
            h = 2 * q
            quad = torch.where(
                q < 0.5,
                0.5 * h * (h + 1) * out
                + (1 - h * h) * f[a, self.neighbor]
                + 0.5 * h * (h - 1) * f[a, i - 2 * (i - self.neighbor)],
                2 * out / (h * (h + 1))
                + 2 * (h - 1) * f[b, i] / h
                - (h - 1) * f[b, self.neighbor] / (h + 1),
            )
            back = back + blend * (quad - back)
        if extra is not None:
            # At q = 1/2 both primal branches return out. Differentiate the
            # left formula via a zero auxiliary input, alongside right AD.
            back = back + extra * 2 * (out - f[a, self.neighbor])
        g[b, i] = back
        g[:, self.solid] = self.w
        cd = torch.dot(self.dx, back + out) * (2 / (self.u**2 * self.d))
        rho = g.sum(0)
        x = (g[1] - g[3] + g[5] - g[6] - g[7] + g[8]) / rho
        y = (g[2] - g[4] + g[5] + g[6] - g[7] - g[8]) / rho
        c = 1 - 1.5 * (x * x + y * y)
        cu = self.cx * x + self.cy * y
        flip = g.index_select(0, self.opp)
        even = 0.5 * (g + flip) - self.w * rho * (c + 4.5 * cu * cu)
        odd = 0.5 * (g - flip) - 3 * self.w * rho * cu
        return g - self.omega * even - self.odd * odd, cd


def forward(m, f, q, n, stride, block):
    if n <= 0 or block <= 0 or stride <= 0 or n % block or n % stride:
        raise ValueError("invalid replay schedule")
    checkpoints = []
    trace = []
    for t in range(n):
        if t % block == 0:
            checkpoints.append(f)
        f, cd = m.step(f, q)
        if (t + 1) % stride == 0:
            trace.append(cd.item())
    return checkpoints, np.array(trace)


def marker(weights, d, share=0.98):
    if (
        not (0 < share < 1)
        or np.min(weights) < 0
        or not np.isfinite(weights).all()
        or sum(weights) <= 0
    ):
        raise ValueError("invalid weights")
    # Tile index 0 covers [0,D). Keep at least 4D of fine mesh and a coarse outlet.
    return int(np.searchsorted(np.cumsum(weights), share * sum(weights)) + 1)


def reverse(m, f0, n, stride, block, tail, folder):
    checkpoints, obs = forward(m, f0, m.q, n, stride, block)
    if tail > n or tail <= 0 or tail % stride:
        raise ValueError("invalid objective window")
    folder.mkdir(exist_ok=False)
    q = m.q.detach().requires_grad_(True)
    lam = torch.zeros_like(f0)
    total_q = torch.zeros_like(q)
    aux = torch.zeros_like(q, requires_grad=True)
    total_aux = torch.zeros_like(q)
    leverage = torch.zeros(m.n, dtype=FP)
    defect = torch.zeros_like(leverage)
    maps = []
    time_data = []

    def region(v):
        return v.view(m.ny, m.nx)[:, :-1].reshape(m.ny, 22, m.d).sum((0, 2))

    for start in reversed(range(0, n, block)):
        f = checkpoints[start // block].detach().requires_grad_(True)
        states = []
        objective = torch.zeros((), dtype=FP)
        for t in range(start, start + block):
            states.append(f)
            f, cd = m.step(f, q, aux)
            if (t + 1) % stride == 0 and t + 1 > n - tail:
                objective = objective + cd * (stride / tail)
        # Include the cotangent propagated from later blocks exactly once.
        *adj, dq, left = torch.autograd.grad(objective + (lam * f).sum(), [*states, q, aux])
        total_aux += left
        lam = adj[0]
        total_q += dq
        # Sample postcollision perturbations once per block, including t=0.
        g = adj[0]
        momentum = (3 * m.cx * m.w * g).sum(0)
        momentum[m.solid] = 0
        leverage += momentum.abs()
        # Restrict to 2x2 means, inject back and contract the local defect with lambda.
        rows = 2 * (m.ny // 2)  # Leave any unpaired boundary row unchanged.
        v = states[0].detach().view(9, m.ny, m.nx)[:, :rows, :-1]
        tile = v.reshape(9, m.ny // 2, 2, (m.nx - 1) // 2, 2)
        delta = (tile.mean((2, 4), keepdim=True) - tile).reshape_as(v)
        contraction = torch.zeros((m.ny, m.nx), dtype=FP)
        contraction[:rows, :-1] = (delta * g.view(9, m.ny, m.nx)[:, :rows, :-1]).sum(0)
        contraction = contraction.flatten()
        contraction[m.solid] = 0
        defect += contraction.abs()
        time_data.append(
            [start, momentum.norm().item(), dq.norm().item(), *region(contraction.abs()).tolist()]
        )
        if start in (0, n // 4, n // 2, 3 * n // 4):
            maps.append((start, momentum.numpy()))
    steps = np.array(time_data[::-1])
    selected = marker(steps[:, 3:].sum(0), m.d)
    split = min(19, max(4, selected))
    np.savetxt(
        folder / "time.csv",
        steps,
        delimiter=",",
        fmt="%.13g",
        header="t,jx_norm,q_norm," + ",".join("x" + str(i) for i in range(22)),
        comments="",
    )
    lower = torch.where(m.q == 0.5, total_aux, total_q)
    np.savetxt(
        folder / "links.csv",
        np.stack(
            [
                m.i % m.nx,
                m.i // m.nx,
                m.a,
                m.q,
                m.dqdr,
                total_q,
                total_q * m.dqdr,
                total_q * (0.5 - m.q),
                lower,
                lower * m.dqdr,
            ],
            axis=1,
        ),
        delimiter=",",
        fmt="%.16g",
        comments="",
        header="x,y,a,q,dq_dr,dJ_dq,dJ_dr_minus,midpoint_slope,dJ_dq_left,dJ_dr_plus",
    )
    # Retain the full local map in a single file, along with signed cut-time maps.
    for key, arr in [("momentum", leverage.numpy()), ("defect", defect.numpy()), *maps]:
        np.savetxt(folder / (str(key) + ".csv"), arr.reshape(m.ny, m.nx), delimiter=",", fmt="%.9g")
    np.savetxt(folder / "replay.csv", obs, fmt="%.16g")
    return lam, total_q, lower, obs, split, selected


def campaign(snapshot, folder, n=1600, stride=10, block=16, tail=800):
    torch.set_num_threads(1)
    m = Replay()
    f = torch.from_numpy(np.fromfile(snapshot, dtype=np.float64).reshape(9, m.n))
    tic = time.perf_counter()
    lam, dq, lower, obs, split, selected = reverse(m, f, n, stride, block, tail, folder)
    ad_seconds = time.perf_counter() - tic
    print("reverse", ad_seconds, split, selected, flush=True)
    goal = obs[-(tail // stride) :].mean()

    def evaluate(z, q):
        return forward(m, z, q, n, stride, n)[1][-(tail // stride) :].mean()

    rng = np.random.default_rng(20261216)
    mode = torch.tensor(rng.choice([-1.0, 1.0], size=m.n), dtype=FP)
    mode[m.solid] = 0
    initial = 3 * m.w * m.cx * mode
    signs = torch.tensor(rng.choice([-1.0, 1.0], size=len(dq)), dtype=FP)
    checks = {}
    for name, direction, step, fun in [
        ("state", None, 1e-7, lambda h: evaluate(f + h * initial, m.q)),
        ("links", signs, 1e-5, lambda h: evaluate(f, m.q + h * signs)),
        ("radius", m.dqdr, 1e-5, lambda h: evaluate(f, m.q_of(m.d / 2 + h))),
    ]:
        vp = (
            float((lam * initial).sum())
            if direction is None
            else float(torch.where(direction < 0, lower, dq) @ direction)
        )
        vm = vp if direction is None else float(torch.where(direction > 0, lower, dq) @ direction)
        a, b = fun(step), fun(-step)
        # Second-order one-sided differences for the nonsmooth parameters.
        if direction is None:
            ah = bh = None
            fp = fm = (a - b) / (2 * step)
        else:
            ah, bh = fun(step / 2), fun(-step / 2)
            fp = (4 * (ah - goal) - (a - goal)) / step
            fm = (4 * (goal - bh) - (goal - b)) / step
        err = max(abs(vp - fp) / max(abs(fp), 1e-12), abs(vm - fm) / max(abs(fm), 1e-12))
        checks[name] = dict(
            ad_plus=vp,
            ad_minus=vm,
            plus=a,
            minus=b,
            half_plus=ah,
            half_minus=bh,
            h=step,
            fd_plus=fp,
            fd_minus=fm,
            relative=err,
        )
        print(name, checks[name], flush=True)
    slopes = []
    for fraction in (0.01, 0.005):
        predicted = float(dq @ (0.5 - m.q)) * fraction
        actual = evaluate(f, m.q + fraction * (0.5 - m.q)) - goal
        slopes.append(
            dict(fraction=fraction, linear=predicted, actual=actual, remainder=actual - predicted)
        )
    report = dict(
        start=40000,
        n=n,
        stride=stride,
        block=block,
        tail=tail,
        links=len(dq),
        goal=goal,
        share=0.98,
        selected=selected,
        split=split,
        seconds=ad_seconds,
        checks=checks,
        midpoint=slopes,
        gap_half=float((m.q - 0.5).abs().min()),
        q_min=float(m.q.min()),
        q_max=float(m.q.max()),
    )
    (folder / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if max(c["relative"] for c in checks.values()) > 1e-4:
        raise ArithmeticError("directional check")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    campaign(a.snapshot, a.folder)
