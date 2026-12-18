"""R33a. Infinite-lattice Stokes limit by continuous Brillouin-zone integration.

Use the same radially supported surface window as the periodic calculation.
There is no periodic cell or images, no inlet or outlet, and no inertia.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from continuum import moments
from extrapolate import combine
from scipy.integrate import lebedev_rule
from surface import FP, basis, bessel, real_harmonics, response

RADII = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
RULES = ((48, 23), (80, 35), (112, 47))


def kernel(nrad, nang, degree):
    dirs, w = lebedev_rule(nang)
    unit = dirs.T
    cols = basis(degree)
    axis = np.array([i for i, _, _ in cols])
    Y = real_harmonics(unit, cols) * np.array([(-1.0) ** (l // 2) for _, l, _ in cols])
    x, wx = np.polynomial.legendre.leggauss(nrad)
    q = 0.5 * np.pi * (1 + x)
    radial = 0.5 * np.pi * wx * q * q * np.cos(q / 2) ** 2 * np.pi / (2 * np.pi) ** 3
    T = []
    for z, c in zip(q, radial, strict=True):
        H = response(unit * z)[0]
        g = H[:, axis[:, None], axis[None, :]]
        T.append(c * np.einsum("n,ni,nj,nij->ij", w, Y, Y, g))
    return torch.tensor(q, dtype=FP), torch.tensor(np.array(T), dtype=FP)


def unbounded(a, degree, levels, quadrature):
    q, G = quadrature
    coeff = combine(levels)
    ell = [l // 2 for _, l, _ in basis(degree)]
    M = 0
    for h, c in zip(levels, coeff, strict=True):
        radius = a * (h / 4)
        b = bessel(q * radius, degree)[:, ell]
        M = M + c * radius * torch.sum(G * b[:, :, None] * b[:, None, :], 0)
    b = torch.zeros(len(M), dtype=FP)
    b[0] = 1
    f = torch.linalg.solve(M, b)
    n = torch.tensor(moments(degree)[0], dtype=FP) @ f
    # Dimensional force divided by 6 pi mu U. Its derivative must approach
    # [1,1/3,2/3]. The numerical operator is independent of these targets.
    return a * torch.stack((f[0], n, f[0] - n)), M


def calculate(r, degree, levels, quadrature):
    x = torch.tensor(r, dtype=FP, requires_grad=True)
    v, M = unbounded(x, degree, levels, quadrature)
    d = [torch.autograd.grad(z, x, retain_graph=True)[0].item() for z in v]
    step = 1.0e-4
    fd = [
        unbounded(torch.tensor(r + i * step, dtype=FP), degree, levels, quadrature)[0].tolist()
        for i in [-1, 1]
    ]
    return dict(
        radius=r,
        degree=degree,
        levels=levels,
        force=v.detach().tolist(),
        derivative=d,
        eigmin=torch.linalg.eigvalsh(M.detach())[0].item(),
        step=step,
        minus=fd[0],
        plus=fd[1],
    )


def run(out):
    with (out / "unbounded.jsonl").open("x") as f:
        for n, m in RULES:
            q = kernel(n, m, 4)
            for r in RADII:
                for levels in [(4,), (4, 2), (4, 3, 2, 1)]:
                    item = calculate(r, 4, levels, q)
                    print(json.dumps(dict(radial=n, angular=m, **item)), file=f, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
