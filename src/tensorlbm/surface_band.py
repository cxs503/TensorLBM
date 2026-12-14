"""Experimental 3-D D3Q19 TRT wave response to a translating volume distribution.

Single-valued surface, linearised at z=0. Independent of the production VOF
step. All fields have z,y,x order, with the highest layer at z=-dx/2.
"""

from __future__ import annotations

import math

import torch

from .d3q19 import OPPOSITE, W_EXACT64, C

_DIR = [tuple(c) for c in C.tolist()]
_OPP = OPPOSITE.tolist()
_Y = [_DIR.index((x, -y, z)) for x, y, z in _DIR]
_Z = [_DIR.index((x, y, -z)) for x, y, z in _DIR]


def _transfer(face, sign):
    """Tangential half-fine-spacing correction with specular span boundaries."""
    shifted = []
    for q, (x, y, _) in enumerate(_DIR):
        v = face[q].roll((-sign * y, -sign * x), (-2, -1))
        if y:
            edge = -1 if y * sign > 0 else 0
            v[edge] = face[_Y[q], edge]
        shifted.append(v)
    return 0.75 * face + 0.25 * torch.stack(shifted)


def _stream(f, bottom, top):
    if bottom is None:
        bottom = f[_Z, 0]
    if top is None:
        top = f[:, -1]  # incoming gas links will be reconstructed
    full = torch.cat((bottom[:, None], f, top[:, None]), dim=1)
    pulled = []
    for q, (x, y, z) in enumerate(_DIR):
        src = full[q, 1 - z : full.shape[1] - 1 - z]
        v = src.roll((y, x), (-2, -1))
        if y:
            edge = 0 if y == 1 else -1
            v[:, edge] = full[_Y[q], 1 - z : full.shape[1] - 1 - z, edge].roll(x, -1)
        pulled.append(v)
    return torch.stack(pulled)


def _dot(v, directions):
    return torch.einsum("qi,i...->q...", directions, v)


def _step(f, eta, dx, dt, nu, drag, source, old, flow, bottom, top, directions, weights):
    incoming = _stream(f, bottom, top)
    if eta is not None:
        # Anti-bounce-back at atmospheric pressure in a hydrostatic split.
        surface = torch.einsum("qi,qyx->iyx", directions, f[:, -1])
        base = 3 * 9.81 * (dt / dx) ** 2 * eta - 1.5 * surface.square().sum(0)
        even = base + 4.5 * _dot(surface, directions).square()
        for q, (_, _, z) in enumerate(_DIR):
            if z < 0:
                incoming[q, -1] = 2 * weights[q] * even[q] - f[_OPP[q], -1]
    density = incoming.sum(0) * (1 - drag)
    velocity = torch.einsum("qi,qzyx->izyx", directions, incoming)
    velocity[0] += flow - old
    velocity *= 1 - drag
    velocity[0] += drag * flow
    if eta is not None:
        w_lower = torch.einsum("q,qyx->yx", directions[:, 2], f[:, -2])
        w = 1.5 * velocity[2, -1] - 0.5 * w_lower
        eta = (eta + dx * w - flow * (eta.roll(-1, -1) - eta)) * (1 - drag)
    omega = 1 / (0.5 + 3 * nu * dt / dx**2)
    cu = _dot(velocity, directions)
    even = 0.5 * (incoming + incoming[_OPP])
    base = density - 1.5 * velocity.square().sum(0)
    post = (1 - omega) * even + weights[:, None, None, None] * (
        omega * (base + 4.5 * cu.square()) + 3 * cu + flow * source
    )
    return post, eta


@torch.no_grad()
def surface_response(
    volume,
    initial,
    *,
    dx,
    dt,
    steps,
    speed,
    lower_layers=0,
    viscosity=0.04,
    sponge=True,
    save_every=1,
):
    """Return eta [frames,ny,nx] in metres, first sample at save_every*dt.

    volume is the displaced fraction per fine cell (z,y,x). Use a smooth
    distribution confined to the fine block. initial is the z=0 perturbation
    (y,x) in metres. Lower cell spacing and step are doubled. The -x flow
    reaches speed (m/s) in 4 s. The artificial sound speed is dx/(sqrt(3) dt).
    viscosity is a numerical kinematic viscosity in m^2/s. The x boundaries
    are periodic, with an optional 8 m relaxation strip at each end.
    """
    if volume.ndim != 3 or volume.shape[-2:] != initial.shape or min(volume.shape) < 2:
        raise ValueError("need (nz,ny,nx) and (ny,nx), each size >= 2")
    if (
        volume.dtype not in (torch.float32, torch.float64)
        or initial.dtype != volume.dtype
        or initial.device != volume.device
    ):
        raise ValueError("use matching float32 or float64 tensors on one device")
    if (
        any(type(i) is not int for i in (steps, lower_layers, save_every))
        or lower_layers < 0
        or save_every < 1
        or steps < save_every
        or steps % save_every
    ):
        raise ValueError("invalid count or frame stride")
    if (
        not all(math.isfinite(v) for v in (dx, dt, speed, viscosity))
        or min(dx, dt, viscosity) <= 0
        or not 0 <= speed * dt / dx <= 0.12
    ):
        raise ValueError("positive scales and 0 <= U dt/dx <= .12 required")
    if not torch.isfinite(initial).all() or not ((volume >= 0) & (volume <= 1)).all():
        raise ValueError("invalid surface or displaced volume")
    _, ny, nx = volume.shape
    if lower_layers and (min(nx, ny) < 4 or nx % 2 or ny % 2 or steps % 2):
        raise ValueError("2:1 coupling requires even steps and even span/length >= 4")
    directions = C.to(volume)
    weights = W_EXACT64.to(volume)

    def pack(z, height):
        r = 3 * 9.81 * (dt / dx) ** 2 * height
        return (weights[:, None, None, None] * r).expand(-1, z, -1, -1)

    def ramp(i):
        t = min(i * dt / 4, 1.0)
        return -speed * (dt / dx) * t * t * (3 - 2 * t)

    def damping(n, h, interval):
        x = torch.arange(n, device=volume.device, dtype=volume.dtype) + 0.5
        r = (1 - torch.minimum(x, n - x) * h / 8).clamp_min(0) if sponge else torch.zeros_like(x)
        return -torch.expm1(-18 * interval * r.square())

    def restrict(a):
        return a.reshape(*a.shape[:-2], ny // 2, 2, nx // 2, 2).mean((-3, -1))

    source = (volume.roll(-1, -1) - volume.roll(1, -1)) * 0.5
    eta = initial
    fine = pack(len(volume), eta)
    drag = damping(nx, dx, dt)
    if lower_layers:
        coarse = pack(lower_layers, restrict(eta))
        deep_drag = damping(nx // 2, 2 * dx, 2 * dt)
    frames = []
    for t in range(steps):
        ghost = None
        if lower_layers:
            if not t % 2:
                ghost_coarse = _transfer(coarse[:, -1], -1)
                up = ghost_coarse.repeat_interleave(2, -2).repeat_interleave(2, -1)
                down = _transfer(restrict(fine[:, 0]), 1)
            else:
                down = 0.5 * (down + _transfer(restrict(fine[:, 0]), 1))
                coarse, _ = _step(
                    coarse,
                    None,
                    2 * dx,
                    2 * dt,
                    viscosity,
                    deep_drag,
                    0.0,
                    ramp(t - 1),
                    ramp(t + 1),
                    None,
                    down,
                    directions,
                    weights,
                )
            ghost = up
        fine, eta = _step(
            fine,
            eta,
            dx,
            dt,
            viscosity,
            drag,
            source,
            ramp(t),
            ramp(t + 1),
            ghost,
            None,
            directions,
            weights,
        )
        if (t + 1) % save_every == 0:
            frames.append(eta)
    result = torch.stack(frames)
    if (
        not torch.isfinite(result).all()
        or not torch.isfinite(fine).all()
        or (lower_layers and not torch.isfinite(coarse).all())
    ):
        raise FloatingPointError("unstable surface response")
    return result
