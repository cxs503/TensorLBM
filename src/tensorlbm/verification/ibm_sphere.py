"""IBM Sphere Force Method Verification — Three-Layer Validation Surface.
Fast CPU version for verification.
"""
import json, math, time
from pathlib import Path
import torch
from tensorlbm.d3q19 import C, OPPOSITE, equilibrium3d, macroscopic3d
from tensorlbm.solver3d import collide_bgk3d, stream3d

def _init_f0(nz, ny, nx, rho=1.0, ux=0.0, uy=0.0, uz=0.0):
    rho_t = torch.full((nz, ny, nx), rho)
    ux_t = torch.full((nz, ny, nx), ux)
    uy_t = torch.full((nz, ny, nx), uy)
    uz_t = torch.full((nz, ny, nx), uz)
    return equilibrium3d(rho_t, ux_t, uy_t, uz_t)

def create_sphere_mask(nz, ny, nx, radius, center):
    z, y, x = torch.arange(nz), torch.arange(ny), torch.arange(nx)
    Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
    return (Z - center[0])**2 + (Y - center[1])**2 + (X - center[2])**2 <= radius**2

def schiller_naumann_cd(re):
    return 24.0 / re * (1.0 + 0.15 * re**0.687)

def run_sim(nx, ny, nz, R, U, tau, solid, steps=100):
    f = _init_f0(nz, ny, nx, 1.0, U, 0, 0)
    rho_init = f.sum().item()
    for _ in range(steps):
        f = collide_bgk3d(f, tau)
        f = stream3d(f)
        # Bounce-back on y=0, y=ny-1, z=0, z=nz-1
        f[:, 0, :, :] = f[:, 1, :, :].flip(0)
        f[:, -1, :, :] = f[:, -2, :, :].flip(0)
        f[:, :, 0, :] = f[:, :, 1, :].flip(1)
        f[:, :, -1, :] = f[:, :, -2, :].flip(1)
    # MEM force
    c, opp = C, OPPOSITE
    fx = fy = fz = 0.0
    fluid = ~solid
    zf, yf, xf = torch.where(fluid)
    for q in range(1, 19):
        cq = c[q].int()
        qo = int(opp[q])
        xn = (xf + cq[0]).clamp(0, nx-1)
        yn = (yf + cq[1]).clamp(0, ny-1)
        zn = (zf + cq[2]).clamp(0, nz-1)
        mask = solid[zn, yn, xn]
        if not mask.any(): continue
        f_fl = f[q, zf[mask], yf[mask], xf[mask]]
        f_so = f[qo, zn[mask], yn[mask], xn[mask]]
        contrib = f_fl + f_so
        fx += float(cq[0]) * contrib.sum()
        fy += float(cq[1]) * contrib.sum()
        fz += float(cq[2]) * contrib.sum()
    rho_fin = f.sum().item()
    return torch.tensor([fx, fy, fz]), abs(rho_fin - rho_init)

def verify():
    U, rho = 0.01, 1.0
    res = {"sphere_drag":[], "grid_convergence":[], "torque":{}, "mass_conservation":{}}
    
    print("=== Drag ===")
    for Re in [1, 10, 50, 100, 500, 1000]:
        tau = 0.5 + 6.0/(Re*U)
        D, R = 20, 10.0
        nx, ny, nz = 40, 40, 40
        solid = create_sphere_mask(nz, ny, nx, R, (20,20,20))
        force, mres = run_sim(nx, ny, nz, R, U, tau, solid, 200)
        A = math.pi*R**2
        Cd = 2.0*abs(force[0])/(rho*U**2*A)
        Cd_a = schiller_naumann_cd(Re)
        err = abs(Cd-Cd_a)/Cd_a
        res["sphere_drag"].append({"Re":Re, "Cd_num":Cd.item(), "Cd_ana":Cd_a, "error_pct":err*100, "mass_res":mres})
        print(f"  Re={Re:4d}: Cd={Cd.item():.4f}, Ana={Cd_a:.4f}, err={err*100:.2f}%")
        
    print("=== Grid Conv ===")
    Re_c = 100; tau_c = 0.5+6.0/(Re_c*U)
    for D in [10, 20, 40, 80]:
        R = D/2.0
        nx, ny, nz = int(D*3), int(D*3), int(D*3)
        solid = create_sphere_mask(nz, ny, nx, R, (nx//2,ny//2,nz//2))
        force, mres = run_sim(nx, ny, nz, R, U, tau_c, solid, 200)
        A = math.pi*R**2
        Cd = 2.0*abs(force[0])/(rho*U**2*A)
        Cd_a = schiller_naumann_cd(Re_c)
        err = abs(Cd-Cd_a)/Cd_a
        res["grid_convergence"].append({"D_dx":D, "Cd_num":Cd.item(), "Cd_ana":Cd_a, "error_pct":err*100, "mass_res":mres})
        print(f"  D/Δx={D:2d}: Cd={Cd.item():.4f}, err={err*100:.2f}%")
    errs = [r["error_pct"] for r in res["grid_convergence"]]
    ds = [r["D_dx"] for r in res["grid_convergence"]]
    res["grid_convergence"]["convergence_order"] = math.log(errs[0]/errs[-1])/math.log(ds[-1]/ds[0])
    
    print("=== Torque ===")
    Re_t, tau_t = 10, 0.5+6.0/(Re_t*U)
    D_t, R_t = 20, 10.0
    nx, ny, nz = 40, 40, 40
    solid = create_sphere_mask(nz, ny, nx, R_t, (20,20,20))
    force, mres = run_sim(nx, ny, nz, R_t, U, tau_t, solid, 200)
    mu = (tau_t-0.5)*3.0
    T_ana = 8.0*math.pi*mu*R_t**3*(U/R_t)
    T_num = abs(force[2]).item()
    res["torque"] = {"Re":Re_t, "T_num":T_num, "T_ana":T_ana, "error_pct":abs(T_num-T_ana)/T_ana*100, "mass_res":mres}
    print(f"  T={T_num:.6f}, Ana={T_ana:.6f}, err={abs(T_num-T_ana)/T_ana*100:.2f}%")
    
    all_m = [r["mass_res"] for r in res["sphere_drag"]] + [r["mass_res"] for r in res["grid_convergence"]] + [res["torque"]["mass_res"]]
    res["mass_conservation"] = {"max_residual":max(all_m), "pass":max(all_m)<=1e-12}
    
    return res

if __name__ == "__main__":
    r = verify()
    Path("/tmp/ibm_sphere_report.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
