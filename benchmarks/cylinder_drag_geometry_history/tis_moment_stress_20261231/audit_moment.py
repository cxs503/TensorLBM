"""Compare gradient and collision-aware CE stress using actual checkpoints."""
import argparse
import json
import hashlib
import io
from pathlib import Path

import torch
from tensorlbm.cylinder_surface_diagnostic import (
    reconstruct_cylinder_surface_traction, planar_cumulant_viscous_stress,
)
from tensorlbm.d3q19 import macroscopic3d


def audit(path):
    raw = path.read_bytes()
    state = torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
    c = state["configuration"]
    f = state["populations"]
    _,ny,nx = c["shape_zyx"]
    R,U = c["radius"],c["lattice_speed"]
    if state["schema"]!="tensorlbm-cylinder-checkpoint-v4" or c["collision_model"]!="planar_cumulant_d2q9" or f.shape!=(19,1,ny,nx) or not torch.isfinite(f).all():
        raise ValueError("invalid planar checkpoint")
    count=state["step"]-c["warmup_steps"]
    if count<=0 or any(state[k].shape!=(count,) or state[k].dtype!=torch.float64 or not torch.isfinite(state[k]).all() for k in ("drag_force_history","bfl_drag_history","lift_force_history")):
        raise ValueError("invalid force histories")
    rho,ux,uy,_=macroscopic3d(f.double())
    nu=2*R*U/c["reynolds"]
    stress=planar_cumulant_viscous_stress(f,tau=.5+3*nu)
    cd=float(state["drag_force_history"][-1]/(R*U**2))
    out=[]
    for offsets in ((1.5,2.5),(2.,3.),(2.5,3.5)):
        row=reconstruct_cylinder_surface_traction(rho[0],torch.stack((ux[0],uy[0])),
            center_xy=(nx*c["center_x_fraction"],ny/2),radius=R,
            kinematic_viscosity=nu,lattice_speed=U,offsets=offsets,kinetic_stress_xy=stress)
        row["gradient_closure_pct"]=100*abs(row["total_coefficient_xy"][0]-cd)/max(abs(cd),1e-30)
        row["moment_closure_pct"]=100*abs(row["moment_stress"]["total_coefficient_xy"][0]-cd)/max(abs(cd),1e-30)
        out.append(row)
    return {"checkpoint_sha256":hashlib.sha256(raw).hexdigest(),"diameter":2*R,
        "step":state["step"],"kinetic_cd_last_step":cd,"probes":out,"physical_admission":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({"schema":"tis-moment-stress-snapshot-audit-v1",
        "snapshots":[audit(x) for x in a.checkpoint]},indent=2,allow_nan=False)+"\n")
