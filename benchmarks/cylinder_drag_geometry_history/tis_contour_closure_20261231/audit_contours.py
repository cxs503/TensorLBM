"""Audit nested circular CVs on adjacent real cylinder states against original trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from tensorlbm.cylinder_contour_balance import cylinder_contour_balance
from tensorlbm.control_volume_force import observe_control_volume_force
from tensorlbm.planar_d3q19 import collide_planar_cumulant_d3q19

FIELDS=("drag_force_history","bfl_drag_history","lift_force_history")


def compare(before,after,reference):
    a,b,r=[torch.load(x,weights_only=True,map_location="cpu") for x in (before,after,reference)]
    cfg=a["configuration"]
    if cfg!=b["configuration"] or cfg!=r["configuration"] or a["step"]+1!=b["step"] or r["step"]<b["step"]:
        raise ValueError("not an adjacent same-config replay")
    index=b["step"]-cfg["warmup_steps"]-1
    if index<0 or not all(torch.equal(a[k],b[k][:-1]) and torch.equal(b[k],r[k][:index+1]) for k in FIELDS):
        raise ValueError("replay not identical to original trajectory")
    nz,ny,nx=cfg["shape_zyx"]
    R,U=cfg["radius"],cfg["lattice_speed"]
    cx,cy=nx*cfg["center_x_fraction"],ny/2
    tau=.5+6*R*U/cfg["reynolds"]
    f,g=a["populations"],b["populations"]
    post=collide_planar_cumulant_d3q19(f,tau)
    y,x=torch.meshgrid(torch.arange(ny),torch.arange(nx),indexing="ij")
    r2=(x-cx).square()+(y-cy).square()
    solid=(r2<=R**2)[None]
    cd=float(b["drag_force_history"][-1]/(R*U**2))
    rows=[]
    for offset in (2.,4.,8.,12.,16.):
        radius=R+offset
        if min(cx,nx-1-cx,cy,ny-1-cy)<=radius+cfg["sponge_width"]+2:
            raise ValueError("control contour too near sponge or external boundary")
        cv=(r2<=radius**2)[None]
        exact=observe_control_volume_force(f,g,post,cv,solid=solid,periodic_axes=("z",)).force_on_body
        kinetic=float(exact[0]/(R*U**2))
        rec=cylinder_contour_balance(f,g,center_xy=(cx,cy),radius=R,contour_radius=radius,tau=tau,lattice_speed=U)
        fine=cylinder_contour_balance(f,g,center_xy=(cx,cy),radius=R,contour_radius=radius,tau=tau,lattice_speed=U,angular_samples=2880)
        rec.update({"quadrature_refinement_difference_pct":100*abs(rec["total_coefficient_xy"][0]-fine["total_coefficient_xy"][0])/max(abs(cd),1e-30), "offset":offset,"kinetic_cd":kinetic,"reference_cv_cd":cd,
          "discrete_closure_pct":100*abs(kinetic-cd)/max(abs(cd),1e-30),
          "continuum_closure_pct":100*abs(rec["total_coefficient_xy"][0]-cd)/max(abs(cd),1e-30)})
        rows.append(rec)
    return {"step":b["step"],"reference_step":r["step"],"replayed_force_prefix_bitwise_equal":True,
        "checkpoint_sha256":[hashlib.sha256(x.read_bytes()).hexdigest() for x in (before,after,reference)],"contours":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,nargs=2,action="append",required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({"schema":"tis-nested-contour-closure-v1","pairs":[compare(*q,a.reference) for q in a.pair],"physical_admission":False},indent=2,allow_nan=False)+"\n")
