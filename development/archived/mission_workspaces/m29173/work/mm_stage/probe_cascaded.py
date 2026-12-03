import torch, sys
sys.path.insert(0, "src")
print("torch", torch.__version__)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.model_matrix.cases import _shear_field, Grid
from tensorlbm.model_matrix.registry import get_model, build_collider

spec = get_model("d3q19/cascaded")
grid = Grid(nx=8, ny=8, nz=1)
f = _shear_field(spec, grid, 0.01, torch.float64)
print("input finite:", bool(torch.isfinite(f).all()), "max|f|:", float(f.abs().max()))
rho, ux, uy, uz = macroscopic3d(f)
print("rho range:", float(rho.min()), float(rho.max()), "ux max:", float(ux.abs().max()))
feq = equilibrium3d(rho, ux, uy, uz)
f_neq = f - feq
print("f_neq max|.|:", float(f_neq.abs().max()))

collider = build_collider(spec.name, 0.6)
f2 = collider(f)
print("output finite:", bool(torch.isfinite(f2).all()), "max|f|:", float(f2.abs().max()))
bad = ~torch.isfinite(f2)
print("bad count:", int(bad.sum()))
if bad.any():
    idx = bad.nonzero()[:5]
    for i in idx:
        q, z, y, x = [int(v) for v in i]
        print("  bad at", q, z, y, x, "val", f2[q, z, y, x].item(), "in", f[q, z, y, x].item())

# stage-by-stage
from tensorlbm.cascaded_collision import _get_d3q19_matrices, _to_central_d3q19, _relax_d3q19
M, M_inv = _get_d3q19_matrices(f.device, f.dtype)
print("M finite:", bool(torch.isfinite(M).all()), "M_inv finite:", bool(torch.isfinite(M_inv).all()))
nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]
m_neq = (M @ f_neq.reshape(19, -1)).reshape(19, nz, ny, nx)
print("m_neq finite:", bool(torch.isfinite(m_neq).all()), "max:", float(m_neq.abs().max()))
k_neq = _to_central_d3q19(m_neq, ux, uy, uz)
print("k_neq finite:", bool(torch.isfinite(k_neq).all()), "max:", float(k_neq.abs().max()))
k_star = _relax_d3q19(k_neq, 1.0/0.6, 1.0, 1.0, 1.0)
print("k_star finite:", bool(torch.isfinite(k_star).all()), "max:", float(k_star.abs().max()))
