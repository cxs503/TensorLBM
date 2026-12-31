"""Compare temporal-midpoint wall stresses to real one-step kinetic forces.

Each pair is produced by the unchanged solver from a saved checkpoint; a
later checkpoint from the original long trajectory independently confirms
all three recorded forces on the replayed step.
"""
import argparse
import json
from pathlib import Path
import torch
from audit_moment import audit
from tensorlbm.cylinder_surface_diagnostic import discrete_cylinder_wall_impulse
from tensorlbm.bfl_d3q19 import compute_q_cylinder_d3q19
from tensorlbm.bfl_common import bfl_boundary_link_indices
from tensorlbm.planar_d3q19 import collide_planar_cumulant_d3q19

FIELDS=("drag_force_history","bfl_drag_history","lift_force_history")


def compare(before,after,reference):
    a=torch.load(before,weights_only=True,map_location="cpu")
    b=torch.load(after,weights_only=True,map_location="cpu")
    r=torch.load(reference,weights_only=True,map_location="cpu")
    if a["configuration"]!=b["configuration"] or a["configuration"]!=r["configuration"] or b["step"]!=a["step"]+1 or r["step"]<b["step"]:
        raise ValueError("not a same-configuration adjacent pair with later reference")
    index=b["step"]-b["configuration"]["warmup_steps"]-1
    if not all(torch.equal(a[k],b[k][:-1]) and torch.equal(b[k],r[k][:index+1]) for k in FIELDS):
        raise ValueError("replayed force history differs from original trajectory")
    cfg=a["configuration"]
    nz,ny,nx=cfg["shape_zyx"]
    R,U=cfg["radius"],cfg["lattice_speed"]
    cx,cy=nx*cfg["center_x_fraction"],ny/2
    if min(cx,nx-1-cx,cy,ny-1-cy) <= R+cfg["sponge_width"]+2:
        raise ValueError("wall too close to sponge or external boundary")
    f=a["populations"]
    tau=.5+6*R*U/cfg["reynolds"]
    post=collide_planar_cumulant_d3q19(f,tau)
    mask,q=compute_q_cylinder_d3q19(nx,ny,nz,cx,cy,R,f.device)
    links=bfl_boundary_link_indices(mask,q,lattice="D3Q19",allow_wrap=True)
    discrete=discrete_cylinder_wall_impulse(post,b["populations"],links,center_xy=(cx,cy),radius=R)
    discrete["cd"]=discrete["total_force"][0]/(R*U**2)
    discrete["closure_vs_cv_pct"]=100*abs(discrete["cd"]-float(b["drag_force_history"][-1]/(R*U**2)))/max(abs(float(b["drag_force_history"][-1]/(R*U**2))),1e-30)
    discrete["closure_vs_bfl_pct"]=100*abs(discrete["cd"]-float(b["bfl_drag_history"][-1]/(R*U**2)))/max(abs(float(b["bfl_drag_history"][-1]/(R*U**2))),1e-30)
    x,y=audit(before),audit(after)
    cd=y["kinetic_cd_last_step"]
    probes=[]
    for left,right in zip(x["probes"],y["probes"],strict=True):
        if left["offsets"]!=right["offsets"]:
            raise ValueError("probe mismatch")
        g=(left["total_coefficient_xy"][0]+right["total_coefficient_xy"][0])/2
        m=(left["moment_stress"]["total_coefficient_xy"][0]+right["moment_stress"]["total_coefficient_xy"][0])/2
        probes.append({"offsets":left["offsets"],"gradient_midpoint_cd":g,"moment_midpoint_cd":m,
            "gradient_closure_pct":100*abs(g-cd)/max(abs(cd),1e-30),
            "moment_closure_pct":100*abs(m-cd)/max(abs(cd),1e-30)})
    return {"before_sha256":x["checkpoint_sha256"],"after_sha256":y["checkpoint_sha256"],
        "step":b["step"],"reference_step":r["step"],"replayed_force_prefix_bitwise_equal":True,
        "kinetic_cd":cd,"discrete_wall_impulse":discrete,"probes":probes,"closure_1pct":all(max(q["gradient_closure_pct"],q["moment_closure_pct"])<=1 for q in probes)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,nargs=2,action="append",required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({"schema":"tis-cylinder-synchronized-stress-v1",
        "pairs":[compare(*pair,a.reference) for pair in a.pair],"physical_admission":False},indent=2,allow_nan=False)+"\n")
