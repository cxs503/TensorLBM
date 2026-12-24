"""Compare real BGK kernels, including periodic streaming, without speed gates."""
import argparse
import json
import statistics
import time
import torch
from tensorlbm.gemm_collision import collide_bgk_gemm, collide_bgk_gemm_fused, _matrices


def run(lattice, n, device, dtype, repeats):
    if lattice == "D2Q9":
        from tensorlbm.solver import collide_bgk as direct, stream
        d=2
    elif lattice == "D3Q19":
        from tensorlbm.solver3d import collide_bgk3d as direct, stream3d as stream
        d=3
    else:
        from tensorlbm.d3q27 import collide_bgk27 as direct, stream27 as stream
        d=3
    p,a=_matrices(lattice,str(device),dtype)
    q=p.shape[1]
    torch.manual_seed(42)
    f=a[:,0].reshape(q,*([1]*d))*(1+.01*torch.rand((q,*([n]*d)),device=device,dtype=dtype))
    def sync():
        if device.type != "cpu":
            getattr(torch,device.type).synchronize()
    routes={"direct":lambda x:direct(x,.8),
            "gemm":lambda x:collide_bgk_gemm(x,.8,lattice=lattice),
            "fused":lambda x:collide_bgk_gemm_fused(x,.8,lattice=lattice)}
    rows=[]
    with torch.no_grad():
        ref=routes["direct"](f)
        for name,collision in routes.items():
            got=collision(f)
            err=float((got-ref).abs().max())
            for mode in ("collision","periodic_step"):
                op=collision if mode=="collision" else lambda x:stream(collision(x))
                for _ in range(5):
                    op(f)
                sync()
                times=[]
                for _ in range(repeats):
                    sync()
                    t=time.perf_counter()
                    out=op(f)
                    sync()
                    times.append(time.perf_counter()-t)
                median=statistics.median(times)
                rows.append(dict(lattice=lattice,n=n,route=name,mode=mode,
                                 median_s=median,min_s=min(times),max_s=max(times),
                                 mlups=n**d/median/1e6,max_abs_collision_error=err,
                                 finite=bool(torch.isfinite(out).all())))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--dtype",choices=["float32","float64"],default="float32")
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--repeats",type=int,default=20)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if args.repeats<3:
        ap.error("at least three repeats required")
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    rows=[]
    for lattice,sizes in (("D2Q9",(64,256,512)),("D3Q19",(16,32,64)),("D3Q27",(16,32,64))):
        for n in sizes:
            rows.extend(run(lattice,n,device,getattr(torch,args.dtype),args.repeats))
    report=dict(device=str(device),dtype=args.dtype,threads=args.threads,torch_version=str(torch.__version__),
                repeats=args.repeats,physical_validation=False,rows=rows)
    with open(args.out,"w") as fp:
        json.dump(report,fp,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
