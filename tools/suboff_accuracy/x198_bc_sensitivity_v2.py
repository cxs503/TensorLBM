"""X198 v2: Optimized BC sensitivity micro-test."""
import json, math, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tensorlbm.boundary.boundaries_d3q27 import far_field_bc_27
from tensorlbm.cumulant_smag import collide_cumulant_smag_d3q27
from tensorlbm.d3q27 import correct_mass27, equilibrium27, stream27
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_resistance import _voxel_wetted_area
from tensorlbm.wall_model import wall_function_d3q27

def zero_grad_bc(f, u_in):
    f = f.clone()
    f[:, :, :, 0] = f[:, :, :, 1]
    f[:, :, :, -1] = f[:, :, :, -2]
    f[:, 0, :, :] = f[:, 1, :, :]
    f[:, -1, :, :] = f[:, -2, :, :]
    f[:, :, 0, :] = f[:, :, 1, :]
    f[:, :, -1, :] = f[:, :, -2, :]
    return f

def run_one(bc_fn, nx, ny, nz, u_in, nu, tau, solid, dpS, n_steps, warmup):
    device = solid.device
    rho0 = torch.ones(nz, ny, nx, device=device)
    ux0 = torch.full((nz, ny, nx), u_in, device=device)
    ux0[solid] = 0
    f = equilibrium27(rho0, ux0, torch.zeros_like(ux0), torch.zeros_like(ux0))
    initial_mass = float(rho0.sum().item())
    drag_fric, drag_pres = [], []
    t0 = time.time()
    for step in range(1, n_steps + 1):
        f = collide_cumulant_smag_d3q27(f, tau, C_s=0.0)
        f = stream27(f)
        f, df, dp = wall_function_d3q27(f, solid, nu, y_val=0.5)
        f = bc_fn(f, u_in)
        if step % 100 == 0: f = correct_mass27(f, initial_mass)
        if step > warmup and math.isfinite(df):
            drag_fric.append(df.item()); drag_pres.append(dp.item())
    n = len(drag_fric)
    if n == 0: return {"Ct": None, "stationary": False}
    win = max(1, n // 5)
    total = [(drag_fric[i]+drag_pres[i])/dpS for i in range(n)]
    late = total[-win:]; early = total[:-win]
    late_t = sum(late)/win; early_t = sum(early)/max(len(early),1)
    change = (late_t-early_t)/max(abs(early_t),1e-12)
    bs = max(1, win//5)
    blocks = [sum(total[i:i+bs])/bs for i in range(0,win,bs)]
    mb = sum(blocks)/len(blocks)
    vb = sum((b-mb)**2 for b in blocks)/max(len(blocks)-1,1)
    ci95 = 1.96*math.sqrt(vb)/math.sqrt(len(blocks))
    stat = abs(change)<0.02 and ci95 < 0.01*late_t
    return {"Ct": late_t, "stationary": stat, "change_pct": change*100, "ci95_pct": ci95*100, "dt": time.time()-t0}

def main():
    nx=ny=nz=20; u_in=0.05; re=1000; nu=u_in*20/re; tau=3*nu+0.5
    solid, _ = build_suboff_mask(SuboffHullType.BARE_HULL, nx, ny, nz, 7.0, 10.0, 10.0, 20.0, device='cpu')
    S = _voxel_wetted_area(solid, 1.0); dpS = 0.5*1.0*u_in**2*S
    print(f"Running baseline...")
    r_base = run_one(far_field_bc_27, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    print(f"Running variant...")
    r_var = run_one(zero_grad_bc, nx, ny, nz, u_in, nu, tau, solid, dpS, 300, 100)
    res = {"baseline": r_base, "variant": r_var}
    if r_base["Ct"] and r_var["Ct"]:
        rd = (r_var["Ct"]-r_base["Ct"])/r_base["Ct"]
        res["comparison"] = {"rel_diff_pct": rd*100, "lt_1pct": abs(rd)<0.01, "lt_2pct": abs(rd)<0.02}
    Path("/tmp/x198_bc_test/X198_results.json").parent.mkdir(parents=True, exist_ok=True)
    Path("/tmp/x198_bc_test/X198_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
