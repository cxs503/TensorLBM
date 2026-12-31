#!/usr/bin/env python3
"""X304 minimal torch.save heap-corruption probe (audit of SP1-D1).

SP1-D1 stability-gate jobs on the loongarch64 99-cluster node repeatedly
aborted with "glibc heap corruption (malloc/free corrupted) at the first
torch.save of the checkpoint".  This probe isolates the checkpoint write:

* builds a fp64 tensor at the L=60 D3Q19 population scale (19 x 60^3)
  plus the 1-D history arrays the production runner stores,
* writes it through the repo's ``atomic_torch_save`` (the same path the
  production runner uses),
* reloads it and verifies the digest,
* then runs a second save/load cycle to catch delayed heap corruption.

Exit codes: 0 = clean; non-zero = the probe itself failed (the stderr
text is the evidence).  No solver step, no C_T.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def main() -> int:
    out = Path(os.environ.get("X304_OUT", "x304_probe.json"))
    L = int(os.environ.get("X304_L", "60"))
    ncomp = 19
    nsteps_hist = 50
    t0 = time.time()
    info: dict = {
        "probe": "x304_torchsave",
        "L": L,
        "ncomp": ncomp,
        "dtype": "float64",
        "arch": os.uname().machine,
        "pid": os.getpid(),
    }
    # population-scale tensor: 19 x L^3 fp64 (L=60 -> 4.1M elems, ~33 MB)
    pop = torch.randn(ncomp, L, L, L, dtype=torch.float64)
    hist = torch.randn(nsteps_hist, dtype=torch.float64)
    info["pop_bytes"] = pop.numel() * 8
    info["hist_bytes"] = hist.numel() * 8

    from tensorlbm.checkpoint_io import atomic_torch_save

    payload = {
        "schema": "x304-probe-v1",
        "populations": pop,
        "friction_history": hist,
    }
    d0 = _digest(pop)
    p1 = atomic_torch_save(payload, out.parent / "ckpt1.pt")
    info["save1_s"] = round(time.time() - t0, 3)
    info["save1_bytes"] = p1.stat().st_size

    # reload + digest check
    st = torch.load(p1, map_location="cpu", weights_only=True)
    d1 = _digest(st["populations"])
    info["digest_match_1"] = d0 == d1
    info["digest0"] = d0[:16]
    info["digest1"] = d1[:16]

    # second cycle (catch delayed corruption / free-path issues)
    t1 = time.time()
    p2 = atomic_torch_save(payload, out.parent / "ckpt2.pt")
    st2 = torch.load(p2, map_location="cpu", weights_only=True)
    d2 = _digest(st2["populations"])
    info["digest_match_2"] = d0 == d2
    info["save2_s"] = round(time.time() - t1, 3)

    # numpy path (the alternative the fix would use)
    np_path = out.parent / "ckpt_np.npy"
    torch.save(payload, np_path)  # torch.save of the dict (not np)
    info["torch_save_dict_bytes"] = np_path.stat().st_size

    info["rc"] = 0
    info["ok"] = info["digest_match_1"] and info["digest_match_2"]
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return 0 if info["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
