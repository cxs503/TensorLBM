"""D3Q7 link heat on a reversing section of a unit-depth periodic-y plate."""

import argparse
import json
import math

import torch

from tensorlbm import thermal_common as lbm


def measure(n, *, double_reversal=False):
    dx = 1 / n
    end = 0.025 if double_reversal else 0.012
    steps = math.ceil(8 * end / dx**2)
    dt = end / steps
    tau = 0.5 + 4 * dt / dx**2
    units = dict(dt=dt, spacing=dx)
    x = (torch.arange(n, dtype=torch.float64) + 0.5) * dx

    def mean_factor(k):
        return math.sin(k * dx / 2) / (k * dx / 2)

    a, b, c = 3 * math.pi, 4 * math.pi, 5 * math.pi
    sx = mean_factor(a) * torch.sin(a * x)
    cy = mean_factor(b) * torch.cos(b * x)[:, None]
    if double_reversal:
        # Select modal amplitudes so the exact width-integrated power vanishes
        # at two prescribed times: P(t)=1-A exp(-a²t)+B exp(-c²t).
        t1, t2 = 0.003, 0.015
        slow1, slow2 = math.exp(-a * a * t1), math.exp(-a * a * t2)
        fast1, fast2 = math.exp(-c * c * t1), math.exp(-c * c * t2)
        B = (slow1 - slow2) / (slow2 * fast1 - slow1 * fast2)
        A = (1 + B * fast1) / slow1
        slow = A / (a * math.cos(3 * a / 8))
        fast = -B / (c * math.cos(3 * c / 8))
        field = (1 - x + sx * cy + slow * sx + fast * mean_factor(c) * torch.sin(c * x))[None]
        gx = (
            -1
            + a * mean_factor(a) * torch.cos(a * x) * (cy + slow)
            + fast * c * mean_factor(c) * torch.cos(c * x)
        )
    else:
        field = (1 - x + sx * cy + 0.15 * mean_factor(c) * torch.sin(c * x))[None]
        gx = (
            -1
            + a * mean_factor(a) * torch.cos(a * x) * cy
            + 0.15 * c * mean_factor(c) * torch.cos(c * x)
        )
    zero = torch.zeros_like(field)
    gy = -b * mean_factor(b) * torch.sin(b * x)[:, None] * sx
    g = lbm.thermal_gradient_initialization_3d(
        field, zero, zero, zero, torch.stack((gx[None], gy[None], zero)), tau_T=tau, spacing=dx
    )
    initial = field
    face = 3 * n // 8
    powers = []
    incoming = field.new_zeros(2)
    balance = 0.0
    for _ in range(steps):
        post = lbm.thermal_collide_bgk_3d(g, field, zero, zero, zero, tau)
        g, walls = lbm.thermal_temperature_wall_pair_3d(
            lbm.thermal_stream_3d(post), "x", (1.0, 0.0), **units
        )
        fx, _, _ = lbm.thermal_link_fluxes_3d(post, streamed=g, periodic="y", **units)
        section = dx * fx[..., face - 1].sum()
        powers.append(section)
        west, east = walls
        incoming += dt * torch.stack((dx * west.sum() - section, dx * east.sum() + section))
        field = lbm.thermal_macroscopic_3d(g)
        delta = field - initial
        stored = dx**2 * torch.stack((delta[..., :face].sum(), delta[..., face:].sum()))
        balance = max(balance, (stored - incoming).abs().max().item())

    power = torch.stack(powers)
    # Each native stream transfers this signed heat in one lattice step.
    heat = dt * torch.stack(((-power).clamp_min(0).sum(), power.clamp_min(0).sum()))
    crossings = torch.nonzero((power[1:] > 0) != (power[:-1] > 0)).flatten()
    if double_reversal:
        assert len(crossings) == 2 and power[0] > 0 and power[-1] > 0
        roots = dt * (
            crossings.to(power.dtype)
            + 0.5
            - power[crossings] / (power[crossings + 1] - power[crossings])
        )

        def cumulative(t):
            return t + A * math.expm1(-a * a * t) / (a * a) - B * math.expm1(-c * c * t) / (c * c)

        # Integrate each lobe separately so cancellation between the two
        # positive lobes cannot hide an error in their individual energies.
        i, j = (crossings + 1).tolist()
        lobes = dt * torch.stack((power[:i].sum(), power[i:j].sum(), power[j:].sum()))
        exact_lobes = power.new_tensor(
            [cumulative(t1), cumulative(t2) - cumulative(t1), cumulative(end) - cumulative(t2)]
        )
        return dict(
            n=n,
            steps=steps,
            tau=tau,
            reversal_times_s=roots.tolist(),
            analytic_reversal_times_s=[t1, t2],
            reversal_error_s=(roots - power.new_tensor([t1, t2])).abs().max().item(),
            signed_lobe_heat_J=lobes.tolist(),
            analytic_signed_lobe_heat_J=exact_lobes.tolist(),
            directional_error_J=(lobes - exact_lobes).abs().max().item(),
            subdomain_balance_J=balance,
        )
    assert len(crossings) == 1 and power[0] < 0 < power[-1]
    i = crossings.item()
    reversal = dt * (i + 0.5 - power[i] / (power[i + 1] - power[i])).item()
    rate = 25 * math.pi**2
    amplitude = 0.75 * math.pi * math.cos(15 * math.pi / 8)
    root = math.log(amplitude) / rate

    def primitive(t):
        return t + amplitude * math.expm1(-rate * t) / rate

    leftward = -primitive(root)
    reference = heat.new_tensor([leftward, primitive(end) + leftward])
    return dict(
        n=n,
        steps=steps,
        tau=tau,
        left_right_heat_J=heat.tolist(),
        analytic_left_right_heat_J=reference.tolist(),
        reversal_s=reversal,
        analytic_reversal_s=root,
        reversal_error_s=abs(reversal - root),
        directional_error_J=(heat - reference).abs().max().item(),
        subdomain_balance_J=balance,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--double-reversal",
        action="store_true",
        help="test two distinct zero crossings and all three signed heat integrals",
    )
    args = parser.parse_args()
    runs = [measure(n, double_reversal=args.double_reversal) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for coarse, fine in zip(runs, runs[1:]):
        assert fine["directional_error_J"] < coarse["directional_error_J"] / 3.5
        assert fine["reversal_error_s"] < coarse["reversal_error_s"] / 3.0
    assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
