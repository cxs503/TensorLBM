import torch, math
from tensorlbm.modelh_entry.config import CaseConfig, FluidConfig, BodyConfig, NumericsConfig
from tensorlbm.modelh_entry.solver import ModelH2D
from tensorlbm.modelh_entry import operators as O

def diag(R, eta, sigma=0.02, steps=400, nu=0.1, mob=0.05):
    n = int(4*R + 8*eta + 24)
    case = CaseConfig(nx=n, ny=n,
        fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=nu, nu_g=nu, sigma=sigma, eta=eta, mobility=mob),
        body=BodyConfig(radius=0.0, depth=2.0*n, y_start=1e6),
        numerics=NumericsConfig(dt=0.02, gravity=0.0, force_mode="kort"))
    s = ModelH2D(case)
    cx = cy = n/2.0
    r = torch.sqrt((s.X-cx)**2 + (s.Y-cy)**2)
    s.phi = torch.tanh((r-R)/eta)
    s.p = torch.zeros_like(s.p)
    for _ in range(steps):
        s.step()
    phi = s.phi.detach()
    # effective radius from the gas area (phi<0 == gas)
    fg = torch.clamp((1.0-phi)*0.5, 0.0, 1.0)
    Vg = float(fg.sum())
    R_eff = math.sqrt(Vg/math.pi)
    # interface energy  E = sum[ beta (phi^2-1)^2 + kappa/2 |grad phi|^2 ]
    beta, kappa = s.beta, s.kappa
    gx = torch.zeros_like(phi); gy = torch.zeros_like(phi)
    gx[:,1:-1] = 0.5*(phi[:,2:]-phi[:,:-2]); gy[1:-1,:] = 0.5*(phi[2:,:]-phi[:-2,:])
    dens = beta*(phi**2-1.0)**2 + 0.5*kappa*(gx**2+gy**2)
    E = float(dens.sum())
    A_set, A_eff = 2*math.pi*R, 2*math.pi*R_eff
    # pressures
    pin = float(s.p[r < R-1.5*eta].mean()) if bool((r < R-1.5*eta).any()) else float('nan')
    sh = (r > R+3*eta+2) & (r < R+3*eta+8)
    pout = float(s.p[sh].mean()) if bool(sh.any()) else float('nan')
    dp = abs(pin-pout)
    return dict(R=R, R_eff=R_eff, dp=dp, ref_set=sigma/R, ref_eff=sigma/R_eff,
                ratio_set=dp/(sigma/R), ratio_eff=dp/(sigma/R_eff),
                E=E, sigmaA_set=sigma*A_set, sigmaA_eff=sigma*A_eff,
                E_over_sigmaA_eff=E/(sigma*A_eff), E_over_sigmaA_set=E/(sigma*A_set),
                beta=beta, kappa=kappa, n=n, umax=s.max_speed())

print("%4s %7s %7s %9s %9s %9s %9s" % ("R/eta","R_eff","R_eff/R","dp","dpR/s","dpReff/s","E/sA"))
for Robs in [3,4,6,8,12]:
    R = Robs*2.0
    d = diag(R, 2.0)
    print("%4d %7.3f %7.4f %9.5f %9.4f %9.4f %9.4f" % (
        Robs, d['R_eff'], d['R_eff']/d['R'], d['dp'], d['ratio_set'], d['ratio_eff'], d['E_over_sigmaA_eff']))
