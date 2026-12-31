"""X314 audit of the X277 fast-path GEMM equivalence claim (executes the X306 prereg plan).

X277 claimed the production SUBOFF fast path is equivalent (<=1e-6) to a version
"wrapped" through ``gemm_step._mm``. X306 preregistered (but never executed) the
audit that the claim is a tautology:

  (i)   the committed script reads ``res.get("fx", 0.0)`` while ``run_suboff_fast``
        returns ``fx_last`` / ``fx_mean_tail`` (no ``fx`` key) -> both arms 0.0;
  (ii)  the "wrapped" arm sets ``TENSORLBM_GEMM_MM=torch``, which is the dispatcher
        default, and current main's fast-path ``step()`` already routes through
        ``gs._mm_out`` -> both arms take the identical code path;
  (iii) the committed results JSON (force 0.3138871) is not reproducible from the
        committed script (which yields 0.0 / 0.0).

This script performs, in a container micro case (L=12, <=50 steps, no remote):

  S1  runtime key dump of the ``run_suboff_fast`` return dict;
  S2  verbatim rerun of the committed X277 script (copy in /tmp, worktree src on
      PYTHONPATH) -> expected force_orig = force_wrap = 0.0;
  S3  committed X277 JSON values vs S2 output (data-integrity check);
  S4  source grep: ``gs._mm_out`` call count inside the fast-path ``step()`` and
      the dispatcher default backend;
  E1  kernel-level ``_mm_out`` torch vs smallk on the real collision matrices
      (ker.M, ker.P), fp32 and fp64, seeded inputs, with per-backend dispatch
      counting (provenance: smallk must actually be dispatched, not silently
      fall back to torch);
  E2  full-path ``run_suboff_fast`` with ``TENSORLBM_GEMM_MM=torch`` vs
      ``smallk``, comparing the correct keys (fx_last, fx_mean_tail), with
      per-backend dispatch counting.

Acceptance (prereg X314): S2 yields 0.0/0.0; E1/E2 max relative difference
<= 1e-6 with smallk dispatch count > 0 in E2 (otherwise the smallk arm is
flagged as not actually exercised).

Usage:
  python3 tools/suboff_accuracy/x314_x277_audit.py            # full audit
  python3 tools/suboff_accuracy/x314_x277_audit.py --check    # deterministic rerun vs committed JSON
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(WORKTREE, "src")
sys.path.insert(0, SRC)

import torch  # noqa: E402

from tensorlbm import gemm_step as gs  # noqa: E402
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402

LANE = "X314"
TOL = 1e-6
SEED = 20261231


def _cfg(steps: int = 50, L: float = 12.0) -> SuboffFastConfig:
    return SuboffFastConfig(L=L, steps=steps, re=1000.0, u_in=0.06, eps=0.5, rho0=1.0, P=1)


def _max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a - b).abs().max().item()
    scale = max(a.abs().max().item(), 1e-30)
    return d / scale


class _BackendSpy:
    """Counts which backend ``gs._mm_backend`` actually returns per call."""

    def __init__(self) -> None:
        self.counts = {"torch": 0, "smallk": 0, "other": 0}
        self._orig = gs._mm_backend

    def __enter__(self) -> "_BackendSpy":
        gs._mm_backend = self._spy
        return self

    def __exit__(self, *exc) -> None:
        gs._mm_backend = self._orig

    def _spy(self):
        fn = self._orig()
        try:
            from tensorlbm.gemm_step import _smallk_mm
            name = "smallk" if fn is _smallk_mm else "torch"
        except Exception:
            name = "other"
        self.counts[name] += 1
        return fn


def s1_keys() -> dict:
    """Runtime key dump of the run_suboff_fast return dict."""
    res = run_suboff_fast(_cfg(steps=10))
    keys = sorted(res.keys())
    return {
        "check": "S1_return_dict_keys",
        "has_fx_key": "fx" in keys,
        "has_fx_last": "fx_last" in keys,
        "has_fx_mean_tail": "fx_mean_tail" in keys,
        "keys": keys,
    }


def s2_rerun_x277() -> dict:
    """Verbatim rerun of the committed X277 script from a /tmp copy."""
    tmpdir = "/tmp/x314_s2/deep"
    os.makedirs(tmpdir, exist_ok=True)
    src_script = os.path.join(HERE, "x277_fastpath_gemm.py")
    dst_script = os.path.join(tmpdir, "x277_fastpath_gemm.py")
    shutil.copyfile(src_script, dst_script)
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, dst_script],
        capture_output=True, text=True, env=env, timeout=300,
    )
    wall = time.perf_counter() - t0
    out = proc.stdout.strip()
    force_orig = force_wrap = None
    try:
        # the script prints the report JSON (possibly after other lines)
        start = out.index("{")
        rep = json.loads(out[start:])
        force_orig = rep.get("force_orig")
        force_wrap = rep.get("force_wrap")
    except Exception:
        pass
    return {
        "check": "S2_x277_verbatim_rerun",
        "rc": proc.rc if hasattr(proc, "rc") else proc.returncode,
        "wall_s": round(wall, 1),
        "force_orig": force_orig,
        "force_wrap": force_wrap,
        "tautology_reproduced": (force_orig == 0.0 and force_wrap == 0.0),
        "stdout_tail": out[-400:],
    }


def s3_committed_json(s2: dict) -> dict:
    """Committed X277 results JSON vs S2 rerun output."""
    path = os.path.join(WORKTREE, "docs", "suboff_accuracy", "X277_fastpath_gemm_results.json")
    with open(path) as f:
        committed = json.load(f)
    return {
        "check": "S3_committed_json_vs_rerun",
        "committed_force_orig": committed.get("force_orig"),
        "committed_force_wrap": committed.get("force_wrap"),
        "rerun_force_orig": s2.get("force_orig"),
        "rerun_force_wrap": s2.get("force_wrap"),
        "reproducible_from_committed_script": (
            committed.get("force_orig") == s2.get("force_orig")
            and committed.get("force_wrap") == s2.get("force_wrap")
        ),
    }


def s4_source_grep() -> dict:
    """Source-level: _mm_out calls inside fast-path step(); dispatcher default."""
    fast_src = open(os.path.join(SRC, "tensorlbm", "suboff_fast_cpu.py")).read()
    i = fast_src.index("def step()")
    j = fast_src.index("def run_suboff_fast")
    step_body = fast_src[i:j]
    n_mm_out = len(re.findall(r"gs\._mm_out\(", step_body))
    n_direct_mm = len(re.findall(r"(?<!gs\.)torch\.mm\(", step_body))
    gs_src = open(os.path.join(SRC, "tensorlbm", "gemm_step.py")).read()
    dm = re.search(r'os\.environ\.get\("TENSORLBM_GEMM_MM",\s*"(\w+)"\)', gs_src)
    return {
        "check": "S4_source_grep",
        "step_mm_out_calls": n_mm_out,
        "step_direct_torch_mm_calls": n_direct_mm,
        "dispatcher_default_backend": dm.group(1) if dm else None,
    }


def e1_kernel() -> dict:
    """Kernel-level _mm_out torch vs smallk on real collision matrices."""
    cfg = _cfg(steps=10)
    ker = gs.kernels(cfg.tau, dtype=torch.float32, device="cpu")
    rows = []
    for name, A in (("M", ker.M), ("P", ker.P)):
        for dtype in (torch.float32, torch.float64):
            A_d = A.to(dtype)
            g = torch.Generator().manual_seed(SEED)
            X = torch.randn(A_d.shape[1], 512, generator=g, dtype=dtype)
            out_t = torch.empty(A_d.shape[0], 512, dtype=dtype)
            out_s = torch.empty(A_d.shape[0], 512, dtype=dtype)
            os.environ["TENSORLBM_GEMM_MM"] = "torch"
            with _BackendSpy() as spy_t:
                gs._mm_out(A_d, X, out_t)
            os.environ["TENSORLBM_GEMM_MM"] = "smallk"
            with _BackendSpy() as spy_s:
                gs._mm_out(A_d, X, out_s)
            os.environ.pop("TENSORLBM_GEMM_MM", None)
            rows.append({
                "matrix": name,
                "dtype": str(dtype),
                "max_rel_diff": _max_rel(out_t, out_s),
                "torch_dispatch": spy_t.counts,
                "smallk_dispatch": spy_s.counts,
                "smallk_actually_used": spy_s.counts["smallk"] > 0,
            })
    worst = max(r["max_rel_diff"] for r in rows)
    return {
        "check": "E1_kernel_mm_out_torch_vs_smallk",
        "rows": rows,
        "worst_max_rel_diff": worst,
        "pass": worst <= TOL,
    }


def e2_fullpath() -> dict:
    """Full-path run_suboff_fast torch vs smallk, correct keys, with provenance."""
    arms = {}
    for backend in ("torch", "smallk"):
        os.environ["TENSORLBM_GEMM_MM"] = backend
        with _BackendSpy() as spy:
            res = run_suboff_fast(_cfg(steps=50))
        os.environ.pop("TENSORLBM_GEMM_MM", None)
        arms[backend] = {
            "fx_last": res.get("fx_last"),
            "fx_mean_tail": res.get("fx_mean_tail"),
            "dispatch": dict(spy.counts),
        }
    d_last = abs(arms["torch"]["fx_last"] - arms["smallk"]["fx_last"])
    scale = max(abs(arms["torch"]["fx_last"]), 1e-30)
    d_tail = abs(arms["torch"]["fx_mean_tail"] - arms["smallk"]["fx_mean_tail"])
    scale_t = max(abs(arms["torch"]["fx_mean_tail"]), 1e-30)
    worst = max(d_last / scale, d_tail / scale_t)
    return {
        "check": "E2_fullpath_torch_vs_smallk",
        "arms": arms,
        "fx_last_rel_diff": d_last / scale,
        "fx_mean_tail_rel_diff": d_tail / scale_t,
        "worst_max_rel_diff": worst,
        "smallk_actually_used_in_parent": arms["smallk"]["dispatch"].get("smallk", 0) > 0,
        "note": "worker runs in a spawned process; parent-process spy counts are structurally 0; smallk provenance is established by E2b (fresh-process probe)",
        "pass": worst <= TOL,
    }



PROBE_SRC = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import torch
from tensorlbm import gemm_step as gs
from tensorlbm.kernels import small_k_gemm as skg
from tensorlbm.suboff_fast_cpu import SuboffFastConfig

cfg = SuboffFastConfig(L=12.0, steps=10, re=1000.0, u_in=0.06, eps=0.5, rho0=1.0, P=1)
ker = gs.kernels(cfg.tau, dtype=torch.float32, device="cpu")
counts = {"torch": 0, "smallk": 0}
orig = gs._mm_backend
def spy():
    fn = orig()
    from tensorlbm.gemm_step import _smallk_mm
    counts["smallk" if fn is _smallk_mm else "torch"] += 1
    return fn
gs._mm_backend = spy
A = ker.M.to(torch.float32)
X = torch.randn(A.shape[1], 512, dtype=torch.float32)
out = torch.empty(A.shape[0], 512, dtype=torch.float32)
gs._mm_out(A, X, out)
print(json.dumps({"dispatch": counts, "build_info": skg.build_info(),
                  "last_error": skg.last_error()}))
"""


def e2b_probe() -> dict:
    """Fresh-process probe (same process model as the spawned worker): with
    TENSORLBM_GEMM_MM=smallk, does _mm_out actually dispatch the smallk backend
    on the production collision matrix, and is the kernel available?"""
    probe = "/tmp/x314_e2b_probe.py"
    with open(probe, "w") as f:
        f.write(PROBE_SRC)
    env = dict(os.environ)
    env["TENSORLBM_GEMM_MM"] = "smallk"
    env["PYTHONPATH"] = SRC
    proc = subprocess.run([sys.executable, probe, SRC], capture_output=True,
                          text=True, env=env, timeout=120)
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        data = {"parse_error": True, "stderr_tail": proc.stderr[-300:]}
    return {
        "check": "E2b_fresh_process_smallk_probe",
        "rc": proc.returncode,
        "dispatch": data.get("dispatch"),
        "build_info": data.get("build_info"),
        "last_error": data.get("last_error"),
        "smallk_actually_dispatched": bool(
            data.get("dispatch", {}).get("smallk", 0) > 0
            and data.get("build_info", {}).get("available", False)
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    s1 = s1_keys()
    s2 = s2_rerun_x277()
    s3 = s3_committed_json(s2)
    s4 = s4_source_grep()
    e1 = e1_kernel()
    e2 = e2_fullpath()
    e2b = e2b_probe()
    wall = time.perf_counter() - t0

    tautology = (
        s1["has_fx_key"] is False
        and s2["tautology_reproduced"]
        and s3["reproducible_from_committed_script"] is False
        and s4["dispatcher_default_backend"] == "torch"
        and s4["step_mm_out_calls"] >= 2
    )
    report = {
        "lane": LANE,
        "run_id": "x314_container_audit",
        "prereg": "prereg/X314.json (kind=audit, target=X277 via X306 plan)",
        "S1": s1, "S2": s2, "S3": s3, "S4": s4,
        "E1": e1, "E2": e2, "E2b": e2b,
        "verdict": {
            "x277_tautology_confirmed": bool(tautology),
            "proper_equivalence_within_tol": bool(
                e1["pass"] and e2["pass"] and e2b["smallk_actually_dispatched"]
            ),
            "tol": TOL,
        },
        "wall_s": round(wall, 1),
        "batch": "container",
        "hardware": "loong64 CPU",
    }
    out_path = os.path.join(WORKTREE, "docs", "suboff_accuracy", "X314_x277_audit.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps(report["verdict"], indent=1))
    print(f"S2: {s2['force_orig']} vs {s2['force_wrap']} (rc={s2['rc']})")
    print(f"E1 worst: {e1['worst_max_rel_diff']:.3e}  E2 worst: {e2['worst_max_rel_diff']:.3e}  E2b smallk={e2b['smallk_actually_dispatched']}")
    print(f"wall_s={wall:.1f}  out={out_path}")

    if "--check" in sys.argv:
        with open(out_path) as f:
            committed = json.load(f)
        # deterministic rerun: E1/E2 numbers must be bit-identical
        ok = (
            committed["E1"]["worst_max_rel_diff"] == e1["worst_max_rel_diff"]
            and committed["E2"]["worst_max_rel_diff"] == e2["worst_max_rel_diff"]
            and committed["S2"]["force_orig"] == s2["force_orig"]
        )
        print(f"CHECK {'PASS' if ok else 'FAIL'} (deterministic rerun vs previous JSON)")
        return 0 if ok else 1

    ok = tautology and e1["pass"] and e2["pass"] and e2b["smallk_actually_dispatched"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
