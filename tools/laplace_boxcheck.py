import torch, math
from tensorlbm.modelh_entry.config import CaseConfig, FluidConfig, BodyConfig, NumericsConfig
from tensorlbm.modelh_entry.solver import ModelH2D

def run(R, eta, n, steps=400, sigma=0.02):
    case = CaseConfig(nx=n, ny=n,
        fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=0.1, nu_g=0.1, sigma=sigma, eta=eta, mobility=0.05),
        body=BodyConfig(radius=0.0, depth=2.0*n, y_start=1e6),
        numerics=NumericsConfig(dt=0.02, gravity=0.0, force_mode="kort"))
    s = ModelH2D(case)
    cx = cy = n/2.0
    r = torch.sqrt((s.X-cx)**2 + (s.Y-cy)**2)
    s.phi = torch.tanh((r-R)/eta); s.p = torch.zeros_like(s.p)
    for _ in range(steps): s.step()
    phi = s.phi.detach()
    fg = torch.clamp((1.0-phi)*0.5, 0.0, 1.0)
    Re = math.sqrt(float(fg.sum())/math.pi)
    pin = float(s.p[r < R-1.5*eta].mean())
    sh = (r > R+3*eta+2) & (r < R+3*eta+8)
    pout = float(s.p[sh].mean())
    dp = abs(pin-pout)
    return Re, dp, dp*Re/sigma, s.max_speed()

for n in [88, 102, 130, 160]:
    Re, dp, rr, um = run(12, 2.0, n)
    print("n=%3d R_eff=%.3f dp=%.5f dpRe/s=%.4f umax=%.1e" % (n, Re, dp, rr, um), flush=True)
