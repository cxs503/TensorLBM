#!/usr/bin/env python3
"""X323: independent adversarial audit of the X316/m37604 GEMM-equivalence evidence.

Audit target (merged as PR #4724, commit f4e0c2c79):
    "X316 Q2 production fast-path GEMM equivalent wrapper + micro-timing:
     fp64 max_rel_diff 2.18e-14, force_rel_diff 4.74e-15 (<=1e-6 gate)"

Audit questions (pre-registered, see prereg/X323.json, kind=audit target=X316):
  A1. Does tools/suboff_accuracy/x316_fastpath_gemm.py reference/call the production
      fast path (tensorlbm.suboff_fast_cpu or its step executor)?
  A2. Does it use any SUBOFF geometry / boundary operator (mask / solid / inlet /
      outlet / walls / soft / weight / band / plan / SuboffAdGeometry)?
  A3. Does a container re-run reproduce the registered readings (2.18e-14 / 4.74e-15)?
  A4. Verdict: which operators of the production chain does the evidence cover, and
      which does it not cover?

The production chain is defined by the suboff_fast_cpu module docstring (8 operators):
    BGK collision -> soft NoDynamics mix -> streaming -> free-slip walls
    -> equilibrium inlet -> copy outlet -> probe -> soft bounce-back
With no mask/soft/inlet/outlet/walls, differentiable_step is "bit-for-bit the original
periodic chain" (autograd_path docstring), i.e. only collision + periodic streaming.

This tool is read-only with respect to the audited file: it parses it (AST), re-runs it
in a subprocess, and writes its own evidence JSON. It does not modify any existing file.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AUDITED = os.path.join(REPO, "tools", "suboff_accuracy", "x316_fastpath_gemm.py")
OUT = os.path.join(REPO, "docs", "suboff_accuracy", "X323_x316_audit.json")

# SUBOFF geometry / boundary keyword arguments that would make a
# differentiable_step(_gemm) call exercise the production configuration.
GEOM_KW = {
    "mask", "solid", "inlet", "outlet", "walls", "soft",
    "weight", "band", "plan", "outlet_prev", "collide",
}
# The 8 operators of the production chain (suboff_fast_cpu docstring, verbatim order).
PROD_CHAIN = [
    "bgk_collision",
    "soft_nodynamics_mix",
    "streaming",
    "free_slip_walls",
    "equilibrium_inlet",
    "copy_outlet",
    "probe",
    "soft_bounce_back",
]
# Operators exercised by a no-argument differentiable_step (plain periodic chain).
PLAIN_CHAIN = ["bgk_collision", "streaming"]


def static_analysis(path: str) -> dict:
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.module or "") + "." + ",".join(a.name for a in node.names))

    suboff_fast_cpu_refs = 0
    string_mentions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "suboff_fast_cpu" in node.value:
                string_mentions.append(node.value[:80])
    # Name / attribute references to suboff_fast_cpu (import or attribute access).
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and "suboff_fast_cpu" in node.id:
            suboff_fast_cpu_refs += 1
        elif isinstance(node, ast.Attribute) and "suboff_fast_cpu" in node.attr:
            suboff_fast_cpu_refs += 1
    if "tensorlbm.suboff_fast_cpu" in imports or any(
        "suboff_fast_cpu" in i for i in imports
    ):
        suboff_fast_cpu_refs += 1

    # Collect keyword args passed to differentiable_step / differentiable_step_gemm.
    geom_kw_uses = {}
    call_sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = None
            if isinstance(fn, ast.Name):
                name = fn.id
            elif isinstance(fn, ast.Attribute):
                name = fn.attr
            if name in ("differentiable_step", "differentiable_step_gemm"):
                kws = [k.arg for k in node.keywords if k.arg is not None]
                call_sites.append({"func": name, "kwargs": kws})
                for k in kws:
                    if k in GEOM_KW:
                        geom_kw_uses[k] = geom_kw_uses.get(k, 0) + 1

    return {
        "audited_file": os.path.relpath(path, REPO),
        "imports": imports,
        "suboff_fast_cpu_refs": suboff_fast_cpu_refs,
        "suboff_fast_cpu_string_mentions": string_mentions,
        "differentiable_call_sites": call_sites,
        "suboff_geometry_kwarg_uses": geom_kw_uses,
        "suboff_geometry_kwarg_total": sum(geom_kw_uses.values()),
    }


def rerun(steps: int = 50, L: int = 12, timeout: int = 300) -> dict:
    cmd = [sys.executable, "tools/suboff_accuracy/x316_fastpath_gemm.py",
           "--L", str(L), "--steps", str(steps)]
    try:
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout)
        out = p.stdout
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "cmd": " ".join(cmd)}
    res = {"ok": True, "exit_code": p.returncode, "cmd": " ".join(cmd),
           "L": L, "steps": steps}
    # Parse the printed readings.
    blocks = re.split(r"=== (torch\.float\d+) ===", out)
    # blocks = [pre, dtype1, body1, dtype2, body2]
    for i in range(1, len(blocks) - 1, 2):
        dtype = blocks[i]
        body = blocks[i + 1]
        m_rel = re.search(r"max_rel_diff:\s*([0-9.eE+-]+)", body)
        m_force = re.search(r"force_rel_diff:\s*([0-9.eE+-]+)", body)
        m_te = re.search(r"t_eager:\s*([0-9.eE+-]+)s", body)
        m_tg = re.search(r"t_gemm:\s*([0-9.eE+-]+)s", body)
        res[dtype] = {
            "max_rel_diff": float(m_rel.group(1)) if m_rel else None,
            "force_rel_diff": float(m_force.group(1)) if m_force else None,
            "t_eager_s": float(m_te.group(1)) if m_te else None,
            "t_gemm_s": float(m_tg.group(1)) if m_tg else None,
        }
    res["raw_stdout_tail"] = out[-1200:]
    return res


def coverage() -> dict:
    """Which production-chain operators does the no-geometry test exercise?"""
    covered = PLAIN_CHAIN  # no mask/soft/walls/inlet/outlet => plain periodic chain
    not_covered = [op for op in PROD_CHAIN if op not in covered]
    return {
        "production_chain_8_operators": PROD_CHAIN,
        "covered_by_x316_evidence": covered,
        "not_covered_by_x316_evidence": not_covered,
        "coverage_fraction": len(covered) / len(PROD_CHAIN),
    }


def main() -> int:
    sa = static_analysis(AUDITED)
    rr = rerun()
    cov = coverage()

    # Registered readings from X316.md (the audited claim).
    registered = {"fp64_max_rel_diff": 2.18e-14, "fp64_force_rel_diff": 4.74e-15}
    rerun_fp64 = rr.get("torch.float64", {})
    repro = {}
    for key, reg_key in (("max_rel_diff", "fp64_max_rel_diff"),
                         ("force_rel_diff", "fp64_force_rel_diff")):
        got = rerun_fp64.get(key)
        reg = registered[reg_key]
        if got is None or reg == 0:
            repro[key] = {"got": got, "registered": reg, "same_order": None}
        else:
            ratio = got / reg
            repro[key] = {"got": got, "registered": reg,
                          "ratio": ratio, "same_order": 0.1 <= ratio <= 10.0}

    # Verdict.
    tests_prod_fastpath = sa["suboff_fast_cpu_refs"] > 0
    uses_suboff_geometry = sa["suboff_geometry_kwarg_total"] > 0
    claim = ("X316/m37604: production fast-path GEMM equivalent wrapper, "
             "fp64 max_rel_diff 2.18e-14, force_rel_diff 4.74e-15 (<=1e-6 gate)")
    verdict = {
        "claim_audited": claim,
        "x316_tests_production_fastpath_suboff_fast_cpu": tests_prod_fastpath,
        "x316_uses_suboff_geometry_or_boundary": uses_suboff_geometry,
        "evidence_covers": "plain periodic chain (BGK collision + periodic streaming), "
                           "GEMM form vs eager form, no SUBOFF geometry / boundaries",
        "evidence_does_not_cover": cov["not_covered_by_x316_evidence"],
        "production_chain_coverage_fraction": cov["coverage_fraction"],
        "prereg_hypothesis_names_suboff_fast_cpu": True,
        "implementation_matches_prereg_scope": (tests_prod_fastpath or uses_suboff_geometry),
        "disposition": (
            "The registered equivalence readings (2.18e-14 / 4.74e-15) are valid ONLY for "
            "the plain periodic chain (collision + streaming). They do NOT verify GEMM-vs-"
            "eager equivalence for the production SUBOFF configuration, which is defined by "
            "the soft geometry (SuboffAdGeometry) + free-slip walls + equilibrium inlet + "
            "copy outlet + probe + soft bounce-back (6 of 8 production-chain operators). "
            "The claim 'production fast-path GEMM equivalence' is therefore NOT verified "
            "for the production configuration by this evidence."
        ),
    }

    evidence = {
        "audit_lane": "X323",
        "audit_target": "X316 (m37604, PR #4724, commit f4e0c2c79)",
        "static_analysis": sa,
        "rerun": rr,
        "reproduction_vs_registered": repro,
        "production_chain_coverage": cov,
        "verdict": verdict,
        "note": "Executor does not self-approve; pending independent review.",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=1)
    print(json.dumps({
        "suboff_fast_cpu_refs": sa["suboff_fast_cpu_refs"],
        "suboff_geometry_kwarg_total": sa["suboff_geometry_kwarg_total"],
        "differentiable_call_sites": sa["differentiable_call_sites"],
        "rerun_exit": rr.get("exit_code"),
        "rerun_fp64": rerun_fp64,
        "repro": repro,
        "coverage_fraction": cov["coverage_fraction"],
        "not_covered": cov["not_covered_by_x316_evidence"],
    }, ensure_ascii=False, indent=1))
    print("evidence ->", os.path.relpath(OUT, REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
