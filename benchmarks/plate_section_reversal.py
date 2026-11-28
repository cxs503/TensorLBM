"""D3Q7 link heat on a reversing section of a unit-depth periodic-y plate."""
import json
import math

import torch

from tensorlbm import thermal_common as lbm


def measure(n):
    dx, end = 1/n, .012
    steps = math.ceil(8*end/dx**2)
    dt = end/steps
    tau = .5+4*dt/dx**2
    units = dict(dt=dt, spacing=dx)
    x = (torch.arange(n, dtype=torch.float64)+.5)*dx
    def mean_factor(k):
        return math.sin(k*dx/2)/(k*dx/2)
    a, b, c = 3*math.pi, 4*math.pi, 5*math.pi
    sx = mean_factor(a)*torch.sin(a*x)
    cy = mean_factor(b)*torch.cos(b*x)[:, None]
    field = (1-x+sx*cy+.15*mean_factor(c)*torch.sin(c*x))[None]
    zero = torch.zeros_like(field)
    gx = -1+a*mean_factor(a)*torch.cos(a*x)*cy+.15*c*mean_factor(c)*torch.cos(c*x)
    gy = -b*mean_factor(b)*torch.sin(b*x)[:, None]*sx
    g = lbm.thermal_gradient_initialization_3d(field, zero, zero, zero,
        torch.stack((gx[None], gy[None], zero)), tau_T=tau, spacing=dx)
    initial = field
    face = 3*n//8
    powers = []
    incoming = field.new_zeros(2)
    balance = 0.
    for _ in range(steps):
        post = lbm.thermal_collide_bgk_3d(g, field, zero, zero, zero, tau)
        g, walls = lbm.thermal_temperature_wall_pair_3d(
            lbm.thermal_stream_3d(post), "x", (1., 0.), **units)
        fx, _, _ = lbm.thermal_link_fluxes_3d(post, streamed=g, periodic="y", **units)
        section = dx*fx[..., face-1].sum()
        powers.append(section)
        west, east = walls
        incoming += dt*torch.stack((dx*west.sum()-section, dx*east.sum()+section))
        field = lbm.thermal_macroscopic_3d(g)
        delta = field-initial
        stored = dx**2*torch.stack((delta[..., :face].sum(), delta[..., face:].sum()))
        balance = max(balance, (stored-incoming).abs().max().item())

    power = torch.stack(powers)
    # Each native stream transfers this signed heat in one lattice step.
    heat = dt*torch.stack(((-power).clamp_min(0).sum(), power.clamp_min(0).sum()))
    crossings = torch.nonzero((power[1:] > 0) != (power[:-1] > 0)).flatten()
    assert len(crossings) == 1 and power[0] < 0 < power[-1]
    i = crossings.item()
    reversal = dt*(i+.5-power[i]/(power[i+1]-power[i])).item()
    rate = 25*math.pi**2
    amplitude = .75*math.pi*math.cos(15*math.pi/8)
    root = math.log(amplitude)/rate
    def primitive(t):
        return t+amplitude*math.expm1(-rate*t)/rate
    leftward = -primitive(root)
    reference = heat.new_tensor([leftward, primitive(end)+leftward])
    return dict(n=n, steps=steps, tau=tau, left_right_heat_J=heat.tolist(),
                analytic_left_right_heat_J=reference.tolist(), reversal_s=reversal,
                analytic_reversal_s=root, reversal_error_s=abs(reversal-root),
                directional_error_J=(heat-reference).abs().max().item(), subdomain_balance_J=balance)


if __name__ == "__main__":
    runs = [measure(n) for n in (16, 32, 64)]
    print(json.dumps(runs, indent=2, allow_nan=False))
    for coarse, fine in zip(runs, runs[1:]):
        assert fine["directional_error_J"] < coarse["directional_error_J"]/3.5
        assert fine["reversal_error_s"] < coarse["reversal_error_s"]/3.
    assert max(row["subdomain_balance_J"] for row in runs) < 1e-12
