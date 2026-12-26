"""Short differentiable trajectory through TensorLBM's actual Torch kernels."""

import math

import torch
from study import initial
from tensorlbm.d2q9 import W_EXACT, C

from tensorlbm.gemm_collision import collide_bgk_gemm
from tensorlbm.section_links import section_links


def step(f, links, tau, inlet):
    """Nonperiodic pull with stationary BFL, slip sides and Zou-He end planes."""
    post = collide_bgk_gemm(f, tau, lattice="D2Q9")
    j, p, reflected, force = links.bounce(post)
    new = torch.zeros_like(f)
    for i, (a, b) in enumerate(C.tolist()):
        new[
            i,
            max(b, 0) : min(new.shape[1] + b, new.shape[1]),
            max(a, 0) : min(new.shape[2] + a, new.shape[2]),
        ] = post[
            i,
            max(-b, 0) : min(new.shape[1] - b, new.shape[1]),
            max(-a, 0) : min(new.shape[2] - a, new.shape[2]),
        ]
    new.flatten(1)[j, p] = reflected
    new[:, links.solid] = new.new_tensor(W_EXACT)[:, None]
    new[[2, 5, 6], 0] = new[[4, 8, 7], 0]
    new[[4, 8, 7], -1] = new[[2, 5, 6], -1]
    for plane, sign, a, b, c, d, e, g in ((0, 1, 1, 5, 8, 3, 7, 6), (-1, -1, 3, 6, 7, 1, 8, 5)):
        v = new[:, :, plane].clone()
        s = v[0] + v[2] + v[4] + 2 * (v[d] + v[e] + v[g])
        normal = inlet * s / (1 - inlet) if sign == 1 else 1 - s
        half = (v[2] - v[4]) / 2
        new[a, :, plane] = v[d] + 2 * normal / 3
        new[b, :, plane] = v[e] + normal / 6 - half
        new[c, :, plane] = v[g] + normal / 6 + half
    return new, force


def reference(data, n, steps, u, re, shift, ramp_steps=0):
    x, h, dz, dt = data
    params = torch.zeros(2, dtype=h.dtype, requires_grad=True)
    links = section_links(x, h + params[0] * dz + params[1] * dt, n, shift)
    f = initial(links, 0 if ramp_steps else u)
    history = []
    for it in range(steps):
        r = (it + 1) / ramp_steps if ramp_steps else 1.0
        inlet = u if r >= 1 else 0.5 * u * (1 + math.erf(7 * (r - 0.5)))
        f, force = step(f, links, 0.5 + 3 * u * n / re, inlet)
        history.append(force * 2 / (n * u * u))
    hist = torch.stack(history)
    slope = torch.autograd.grad(hist[:, 0].mean(), params)[0]
    return f.detach().numpy(), hist.detach().numpy(), slope.numpy()
