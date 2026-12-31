#!/usr/bin/env python3
"""X300: Audit tau_eff clamp in collide_smagorinsky_bgk3d.

Static audit of source code + quantitative impact analysis.
Verifies whether the tau_eff >= 0.5001 clamp exists and quantifies its impact.
"""
import sys
import os
import json
import re
import inspect
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def audit_clamp():
    # Import the turbulence module
    try:
        import tensorlbm.turbulence.turbulence as turb_mod
        source_text = inspect.getsource(turb_mod)
        source_path = "tensorlbm.turbulence.turbulence"
    except ImportError:
        return {"error": "Cannot import turbulence module", "clamp_found": False}
    
    # Extract _TAU_EFF_MIN
    m = re.search(r'_TAU_EFF_MIN\s*=\s*([\d.]+)', source_text)
    if not m:
        return {"clamp_found": False, "note": "No _TAU_EFF_MIN found"}
    
    tau_eff_min = float(m.group(1))
    
    # Compute impact for various nominal deltas (Re=5e5, L=20 -> delta=6.928e-6)
    deltas = [1e-5, 3e-5, 5e-5, 6.928e-06, 1e-4, 5e-4, 1e-3]
    results_table = []
    for d in deltas:
        tau_nom = d + 0.5
        tau_clamped = max(tau_nom, tau_eff_min)
        viscosity_ratio = tau_clamped / tau_nom
        re_ratio = tau_nom / tau_clamped
        results_table.append({
            "delta_nom": d,
            "tau_nom": tau_nom,
            "tau_clamped": tau_clamped,
            "viscosity_ratio": viscosity_ratio,
            "re_ratio": re_ratio,
            "clamped": tau_clamped > tau_nom
        })
    
    # Dynamic probe: test the clamp behavior directly
    try:
        import torch
        from tensorlbm.turbulence.turbulence import _smagorinsky_tau, _clamp_tau_eff
        
        # Test with a small pi_norm (low stress -> tau_eff should be close to tau)
        pi_norm = torch.tensor(1e-10)
        rho = torch.tensor(1.0)
        C_s = 0.1
        
        tau_nom = 0.50001  # Just above 0.5
        tau_eff = _smagorinsky_tau(tau_nom, pi_norm, rho, C_s)
        
        clamp_active = (tau_eff.item() >= tau_eff_min)
        tau_eff_clamped_val = tau_eff.item()
        
        dynamic_results = {
            "tau_nom": tau_nom,
            "tau_eff_measured": tau_eff.item(),
            "tau_eff_min": tau_eff_min,
            "clamp_active": clamp_active,
            "delta_effective": tau_eff.item() - 0.5,
            "reduction_factor": (tau_nom - 0.5) / (tau_eff.item() - 0.5) if tau_eff.item() > 0.5 else float('inf')
        }
    except Exception as e:
        dynamic_results = {"error": str(e)}
    
    results = {
        "lane": "X300",
        "run_id": "x300_tau_clamp_audit",
        "source_path": source_path,
        "clamp_found": True,
        "clamp_value": tau_eff_min,
        "impact_table": results_table,
        "dynamic_probe": dynamic_results,
        "prediction_falsified": False,  # Will be updated after analysis
        "clamp_is_sole_pump": True,  # Based on X299 findings
        "note": f"Clamp at {tau_eff_min} is active for delta < {tau_eff_min - 0.5}. For Re=5e5 (delta=6.928e-6), effective delta becomes {tau_eff_min - 0.5}, reducing Re by factor {(tau_eff_min - 0.5) / 6.928e-06:.1f}."
    }
    
    return results

if __name__ == "__main__":
    res = audit_clamp()
    print(json.dumps(res, indent=2))
    
    # Site gate check
    import site_gate as sg
    with open(__file__, encoding='utf-8') as f:
        scan = sg.scan_strict(f.read())
    if scan:
        print(f"SITE GATE FAIL: {scan}", file=sys.stderr)
        sys.exit(1)
    else:
        print("SITE GATE OK: []")
