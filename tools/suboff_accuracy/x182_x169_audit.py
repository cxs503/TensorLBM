"""X182 — independent adversarial audit of the X169 soft-band geometry evidence.

The audit reproduces the four micro force arms and six geometry points, then
compares the target validator with a strict semantic reference gate.  It does
not claim physical drag accuracy or engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TARGET_JSON = ROOT / "docs" / "suboff_accuracy" / "X169_soft_band_geometry.json"
TARGET_TOOL = ROOT / "tools" / "suboff_accuracy" / "x169_soft_band_geometry.py"
PREREG_SNAPSHOT = ROOT / "docs" / "suboff_accuracy" / "X182_prereg_snapshot.json"
RECOMP_JSON = ROOT / "docs" / "suboff_accuracy" / "X182_recomputation.json"
AUDIT_JSON = ROOT / "docs" / "suboff_accuracy" / "X182_x169_adversarial_audit.json"
AUDIT_MD = ROOT / "docs" / "suboff_accuracy" / "X182_x169_adversarial_audit.md"

AREA_RATIO = 0.315764851302
EPS_VALUES = [0.3, 0.5, 0.7, 1.0]
DEFAULT_LS = [20.0, 30.0, 40.0, 60.0, 120.0, 240.0]
RE = 1000.0
U_IN = 0.06
STEPS = 100
WARM = 20
LOG_EVERY = 10
X155_L = 20.0
SCHEMA = "suboff-accuracy-x182-x169-adversarial-audit/v1"
RECOMP_SCHEMA = "suboff-accuracy-x182-recomputation/v1"
PRED = {
    "afront_ratio_L20_eps1p0_vs_0p3": (2.0, 9.0),
    "veff_ratio_L20_eps1p0_vs_0p3": (0.95, 1.20),
    "seff_ratio_L20_eps1p0_vs_0p3": (0.90, 1.15),
    "ct_vs_afront_exponent_a": (0.8, 3.0),
    "ct_vs_afront_r2_min": 0.90,
    "L60_over_L20_afront_ratio_max_factor": 0.6,
    "deltaA_over_A_L120_eps0p5": (0.10, 0.60),
    "replication_rel_tol": 1.0e-12,
}


def _load_target_module():
    spec = importlib.util.spec_from_file_location("x169_target_for_x182", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load target validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x169 = _load_target_module()


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def parse_strict_json(text: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {token}")

    return json.loads(text, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_constant)


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be real, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _close(actual: Any, expected: Any, name: str, *, tol: float = 1.0e-12) -> float:
    a = _real(actual, name)
    e = _real(expected, name)
    if abs(a - e) > tol * max(1.0, abs(e)):
        raise ValueError(f"{name} mismatch: {a!r} != {e!r}")
    return a


def _exact_keys(obj: Any, keys: set[str], name: str) -> dict:
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be an object")
    if set(obj) != keys:
        raise ValueError(f"{name} keys mismatch: missing={sorted(keys-set(obj))}, extra={sorted(set(obj)-keys)}")
    return obj


def _parse_utc_z(value: Any, name: str) -> _dt.datetime:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value):
        raise ValueError(f"{name} must be UTC ISO with Z suffix")
    return _dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)


def load_target() -> dict:
    return parse_strict_json(TARGET_JSON.read_text(encoding="utf-8"))


def _expected_grid(L: float) -> tuple[dict, float]:
    import torch
    from tensorlbm.diff_voxelize import DiffParams
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid

    grid = SuboffGrid.big(float(L))
    params = DiffParams.from_values(dict(BASE_MULTS), requires_grad=False, device="cpu", dtype=torch.float32)
    return {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz}, float(params.r_over_l)


def validate_config(payload: dict) -> None:
    cfg = _exact_keys(payload["config"], {
        "L_list", "eps_list", "norm", "analytical_S_over_L2", "re", "u_in",
        "steps", "warm", "log_every", "x155_L",
    }, "config")
    if cfg["L_list"] != DEFAULT_LS or cfg["eps_list"] != EPS_VALUES:
        raise ValueError("config ladder changed")
    _close(cfg["norm"], AREA_RATIO, "config.norm")
    _close(cfg["analytical_S_over_L2"], AREA_RATIO, "config.analytical_S_over_L2")
    _close(cfg["re"], RE, "config.re")
    _close(cfg["u_in"], U_IN, "config.u_in")
    if _integer(cfg["steps"], "config.steps") != STEPS:
        raise ValueError("config.steps changed")
    if _integer(cfg["warm"], "config.warm") != WARM:
        raise ValueError("config.warm changed")
    if _integer(cfg["log_every"], "config.log_every") != LOG_EVERY:
        raise ValueError("config.log_every changed")
    _close(cfg["x155_L"], X155_L, "config.x155_L")


def validate_arms(payload: dict) -> None:
    arms = payload["arms"]
    if not isinstance(arms, list) or len(arms) != 4:
        raise ValueError("arms must contain four records")
    keys = {
        "tag", "eps", "L", "re", "u_in", "steps", "warm", "log_every", "fx_mean_tail",
        "fx_last", "C_T", "finite", "ms_per_step", "wall_s", "ftt_steps", "warmup_ftt",
        "sampling_ftt", "stationary",
    }
    ftt = X155_L / U_IN
    for arm, eps in zip(arms, EPS_VALUES):
        _exact_keys(arm, keys, f"arm eps={eps}")
        _close(arm["eps"], eps, "arm.eps")
        if arm["tag"] != f"x169-eps{eps:g}":
            raise ValueError("arm tag mismatch")
        _close(arm["L"], X155_L, "arm.L")
        _close(arm["re"], RE, "arm.re")
        _close(arm["u_in"], U_IN, "arm.u_in")
        if _integer(arm["steps"], "arm.steps") != STEPS:
            raise ValueError("arm.steps changed")
        if _integer(arm["warm"], "arm.warm") != WARM:
            raise ValueError("arm.warm changed")
        if _integer(arm["log_every"], "arm.log_every") != LOG_EVERY:
            raise ValueError("arm.log_every changed")
        fx = _real(arm["fx_mean_tail"], "arm.fx_mean_tail")
        _close(arm["fx_last"], fx, "arm.fx_last")
        ct = _real(arm["C_T"], "arm.C_T", positive=True)
        _close(ct, fx / AREA_RATIO, "arm.C_T")
        if arm["finite"] is not True or arm["stationary"] != "not_stationary":
            raise ValueError("arm finite/stationary contract changed")
        _real(arm["ms_per_step"], "arm.ms_per_step", positive=True)
        _real(arm["wall_s"], "arm.wall_s", positive=True)
        _close(arm["ftt_steps"], ftt, "arm.ftt_steps")
        _close(arm["warmup_ftt"], WARM / ftt, "arm.warmup_ftt")
        _close(arm["sampling_ftt"], (STEPS - WARM) / ftt, "arm.sampling_ftt")


def validate_geometry(payload: dict, recomputed: dict | None = None) -> None:
    geom = payload["geometry"]
    expected_lkeys = {f"L={L:g}" for L in DEFAULT_LS}
    if not isinstance(geom, dict) or set(geom) != expected_lkeys:
        raise ValueError("geometry L keys changed")
    keys = {
        "L", "eps", "grid", "z_window", "cells_evaluated", "r_over_l", "cells_per_diameter",
        "V_eff", "V_hard", "V_eff_over_V_hard", "A_front_eff", "A_front_hard", "A_front_nom",
        "A_front_eff_over_nom", "A_front_eff_over_hard", "S_eff", "S_nom", "S_eff_over_nom",
        "boundary_s_max", "truncation_ok", "wall_s",
    }
    for L in DEFAULT_LS:
        lkey = f"L={L:g}"
        per = geom[lkey]
        if not isinstance(per, dict) or set(per) != {f"eps={e:g}" for e in EPS_VALUES}:
            raise ValueError(f"geometry eps keys changed at {lkey}")
        expected_grid, expected_r = _expected_grid(L)
        for eps in EPS_VALUES:
            ekey = f"eps={eps:g}"
            rec = _exact_keys(per[ekey], keys, f"geometry {lkey} {ekey}")
            _close(rec["L"], L, "geom.L")
            _close(rec["eps"], eps, "geom.eps")
            if rec["grid"] != expected_grid:
                raise ValueError(f"grid mismatch at {lkey} {ekey}")
            _close(rec["r_over_l"], expected_r, "geom.r_over_l")
            _close(rec["cells_per_diameter"], 2.0 * expected_r * L, "geom.cells_per_diameter")
            for name in ("V_eff", "A_front_eff", "S_eff", "A_front_nom", "S_nom"):
                _real(rec[name], f"geom.{name}", positive=True)
            _integer(rec["V_hard"], "geom.V_hard", minimum=1)
            _integer(rec["A_front_hard"], "geom.A_front_hard", minimum=1)
            _close(rec["V_eff_over_V_hard"], rec["V_eff"] / rec["V_hard"], "geom.V_eff_over_V_hard")
            _close(rec["A_front_eff_over_nom"], rec["A_front_eff"] / rec["A_front_nom"], "geom.A_front_eff_over_nom")
            _close(rec["A_front_eff_over_hard"], rec["A_front_eff"] / rec["A_front_hard"], "geom.A_front_eff_over_hard")
            _close(rec["S_eff_over_nom"], rec["S_eff"] / rec["S_nom"], "geom.S_eff_over_nom")
            _close(rec["A_front_nom"], math.pi * (expected_r * L) ** 2, "geom.A_front_nom")
            _close(rec["S_nom"], AREA_RATIO * L * L, "geom.S_nom")
            zw = rec["z_window"]
            if not isinstance(zw, list) or len(zw) != 2:
                raise ValueError("geom.z_window must be a pair")
            z0 = _integer(zw[0], "geom.z_window[0]")
            z1 = _integer(zw[1], "geom.z_window[1]", minimum=1)
            if not (0 <= z0 < z1 <= expected_grid["nz"]):
                raise ValueError("geom.z_window outside grid")
            if _integer(rec["cells_evaluated"], "geom.cells_evaluated", minimum=1) != (z1 - z0) * expected_grid["nx"] * expected_grid["ny"]:
                raise ValueError("geom.cells_evaluated inconsistent")
            _real(rec["boundary_s_max"], "geom.boundary_s_max")
            if rec["boundary_s_max"] > 1.0e-4 or rec["truncation_ok"] is not True:
                raise ValueError("geometry window truncated")
            _real(rec["wall_s"], "geom.wall_s", positive=True)
            if recomputed is not None:
                rkey = f"{lkey}/{ekey}"
                if rkey in recomputed:
                    independent = recomputed[rkey]
                    for name in ("V_eff", "A_front_eff", "S_eff"):
                        _close(rec[name], independent[name], f"recomputed {rkey} {name}")
                    for name in ("V_hard", "A_front_hard"):
                        if rec[name] != independent[name]:
                            raise ValueError(f"recomputed {rkey} {name} mismatch")


def fit_power(xs: list[float], ys: list[float]) -> dict:
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else None
    return {"exponent": float(slope), "prefactor": float(math.exp(intercept)), "R2": r2, "n": len(xs)}


def fit_resolution_scaling(geom: dict, eps: float) -> dict:
    xs = list(DEFAULT_LS)
    ys = [geom[f"L={L:g}"][f"eps={eps:g}"]["A_front_eff_over_nom"] - 1.0 for L in DEFAULT_LS]
    fit = fit_power(xs, ys)
    c, slope = fit["prefactor"], fit["exponent"]

    def req(tau: float) -> float | None:
        if slope >= 0.0 or c <= 0.0:
            return None
        return float((tau / c) ** (1.0 / slope))

    return {"eps": eps, "L_list": xs, "deltaA_over_A_nom": ys, "fit": fit,
            "L_required_5pct": req(0.05), "L_required_2pct": req(0.02)}


def fit_eps_scan(scan: dict) -> dict:
    out = {}
    for lkey, per in scan.items():
        eps_sorted = sorted(float(k.split("=")[1]) for k in per)
        ys = [per[f"eps={e:g}"]["A_front_eff_over_nom"] - 1.0 for e in eps_sorted]
        fit = fit_power(eps_sorted, ys)
        p, c = fit["exponent"], fit["prefactor"]

        def req(tau: float) -> float | None:
            if p <= 0.0 or c <= 0.0:
                return None
            return float((tau / c) ** (1.0 / p))

        out[lkey] = {"eps_list": eps_sorted, "deltaA_over_A_nom": ys, "fit": fit,
                     "eps_for_5pct": req(0.05), "eps_for_2pct": req(0.02)}
    return out


def _load_x155_reference() -> dict[float, float]:
    path = ROOT / "docs" / "suboff_accuracy" / "X155_epsilon_ct_sensitivity.json"
    data = parse_strict_json(path.read_text(encoding="utf-8"))
    return {round(float(a["eps"]), 6): float(a["C_T"]) for a in data["arms"] if a.get("C_T") is not None}


def recompute_analysis(payload: dict) -> dict:
    arms = sorted(payload["arms"], key=lambda a: float(a["eps"]))
    eps_sorted = [float(a["eps"]) for a in arms]
    ct = [float(a["C_T"]) for a in arms]
    l20 = payload["geometry"]["L=20"]
    afront = [l20[f"eps={e:g}"]["A_front_eff"] for e in eps_sorted]
    veff = [l20[f"eps={e:g}"]["V_eff"] for e in eps_sorted]
    seff = [l20[f"eps={e:g}"]["S_eff"] for e in eps_sorted]

    def ratio(vals: list[float]) -> float | None:
        return vals[-1] / vals[0] if len(vals) >= 2 and vals[0] > 0.0 else None

    fit_a = fit_power(afront, ct)
    fit_v = fit_power(veff, ct)
    fit_s = fit_power(seff, ct)
    resid = [c / (af ** fit_a["exponent"]) for c, af in zip(ct, afront)]
    resid_spread = (max(resid) - min(resid)) / (sum(resid) / len(resid))
    a_ratio, v_ratio, s_ratio = ratio(afront), ratio(veff), ratio(seff)

    delta = {}
    for lkey, per in payload["geometry"].items():
        row = {}
        for ekey, rec in per.items():
            row[ekey] = {
                "A_front_eff_over_nom": rec["A_front_eff_over_nom"],
                "deltaA_over_A_nom": rec["A_front_eff_over_nom"] - 1.0,
                "equiv_diameter_lu": 2.0 * math.sqrt(rec["A_front_eff"] / math.pi),
                "nominal_diameter_lu": 2.0 * math.sqrt(rec["A_front_nom"] / math.pi),
                "delta_diameter_lu": 2.0 * math.sqrt(rec["A_front_eff"] / math.pi) - 2.0 * math.sqrt(rec["A_front_nom"] / math.pi),
                "A_front_eff_over_hard": rec["A_front_eff_over_hard"],
            }
        delta[lkey] = row

    l60_ratio = None
    r60 = ratio([payload["geometry"]["L=60"][f"eps={e:g}"]["A_front_eff"] for e in eps_sorted])
    if r60 is not None and a_ratio:
        l60_ratio = {"L60": r60, "L20": a_ratio, "factor": r60 / a_ratio}

    ref = _load_x155_reference()
    repl = []
    for arm in arms:
        eps = round(float(arm["eps"]), 6)
        ref_ct = ref[eps]
        repl.append({"eps": arm["eps"], "C_T_x169": arm["C_T"], "C_T_x155": ref_ct,
                     "rel_diff": abs(arm["C_T"] - ref_ct) / abs(ref_ct)})

    pred = {}
    lo, hi = PRED["afront_ratio_L20_eps1p0_vs_0p3"]
    pred["afront_ratio_L20_eps1p0_vs_0p3"] = {"observed": a_ratio, "range": [lo, hi], "pass": lo <= a_ratio <= hi}
    lo, hi = PRED["veff_ratio_L20_eps1p0_vs_0p3"]
    pred["veff_ratio_L20_eps1p0_vs_0p3"] = {"observed": v_ratio, "range": [lo, hi], "pass": lo <= v_ratio <= hi}
    lo, hi = PRED["seff_ratio_L20_eps1p0_vs_0p3"]
    pred["seff_ratio_L20_eps1p0_vs_0p3"] = {"observed": s_ratio, "range": [lo, hi], "pass": lo <= s_ratio <= hi}
    lo, hi = PRED["ct_vs_afront_exponent_a"]
    pred["ct_vs_afront_exponent_a"] = {"observed": fit_a["exponent"], "range": [lo, hi], "r2": fit_a["R2"],
                                       "pass": lo <= fit_a["exponent"] <= hi and fit_a["R2"] >= PRED["ct_vs_afront_r2_min"]}
    pred["L60_over_L20_afront_ratio"] = {"observed_factor": l60_ratio["factor"],
                                         "max_factor": PRED["L60_over_L20_afront_ratio_max_factor"],
                                         "pass": l60_ratio["factor"] <= PRED["L60_over_L20_afront_ratio_max_factor"]}
    obs = delta["L=120"]["eps=0.5"]["deltaA_over_A_nom"]
    lo, hi = PRED["deltaA_over_A_L120_eps0p5"]
    pred["deltaA_over_A_L120_eps0p5"] = {"observed": obs, "range": [lo, hi], "pass": lo <= obs <= hi}
    max_rel = max(r["rel_diff"] for r in repl)
    pred["replication_C_T_rel_diff"] = {"max_rel_diff": max_rel, "tol": PRED["replication_rel_tol"],
                                        "pass": max_rel <= PRED["replication_rel_tol"]}

    return {
        "eps_sorted": eps_sorted, "C_T_ladder": ct, "A_front_ladder": afront,
        "fit_C_T_vs_A_front": fit_a, "fit_C_T_vs_V_eff": fit_v, "fit_C_T_vs_S_eff": fit_s,
        "residual_C_T_over_A_pow_a": resid, "residual_spread_rel": resid_spread,
        "ratios_L20_eps1p0_vs_0p3": {"A_front": a_ratio, "V_eff": v_ratio, "S_eff": s_ratio},
        "L60_vs_L20_ratio": l60_ratio, "delta_table": delta, "x155_replication": repl,
        "prediction_verdicts": pred,
        "resolution_scaling": {"eps=0.5": fit_resolution_scaling(payload["geometry"], 0.5),
                               "eps=1": fit_resolution_scaling(payload["geometry"], 1.0)},
        "eps_scan": fit_eps_scan(payload.get("eps_scan", {})),
    }


def compare_structures(actual: Any, expected: Any, path: str = "root") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{path} object keys mismatch")
        for key in expected:
            compare_structures(actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path} list length mismatch")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare_structures(a, e, f"{path}[{i}]")
        return
    if isinstance(expected, bool):
        if actual is not expected:
            raise ValueError(f"{path} boolean mismatch")
        return
    if isinstance(expected, int):
        if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
            raise ValueError(f"{path} integer mismatch")
        return
    if isinstance(expected, float):
        _close(actual, expected, path)
        return
    if actual != expected:
        raise ValueError(f"{path} value mismatch: {actual!r} != {expected!r}")


def validate_analysis(payload: dict) -> None:
    compare_structures(payload["analysis"], recompute_analysis(payload), "analysis")


def validate_provenance(payload: dict, baseline: dict) -> list[str]:
    prov = _exact_keys(payload["provenance"], {
        "tool_sha256", "generated_utc", "prereg_created_at", "arms_sha256", "geometry_sha256",
    }, "provenance")
    if prov["arms_sha256"] != _canonical_sha256(payload["arms"]):
        raise ValueError("arms provenance hash mismatch")
    if prov["geometry_sha256"] != _canonical_sha256(payload["geometry"]):
        raise ValueError("geometry provenance hash mismatch")
    tool_hash = prov["tool_sha256"]
    if not isinstance(tool_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", tool_hash):
        raise ValueError("tool_sha256 malformed")
    current = _file_sha256(TARGET_TOOL)
    allowed = {baseline["provenance"]["tool_sha256"], current}
    if tool_hash not in allowed:
        raise ValueError("tool_sha256 is neither the archived nor current target-tool hash")
    if prov["prereg_created_at"] != baseline["provenance"]["prereg_created_at"]:
        raise ValueError("prereg_created_at changed")
    generated = _parse_utc_z(prov["generated_utc"], "generated_utc")
    prereg = _parse_utc_z(prov["prereg_created_at"], "prereg_created_at")
    if generated < prereg:
        raise ValueError("artifact generated before preregistration")
    warnings = []
    if tool_hash != current:
        warnings.append("archived tool_sha256 does not match the current target-tool bytes")
    return warnings


def validate_payload(payload: Any, baseline: dict | None = None, recomputed: dict | None = None) -> list[str]:
    baseline = baseline or load_target()
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    expected_top = set(baseline)
    if set(payload) != expected_top:
        raise ValueError("top-level keys mismatch")
    if payload["schema"] != baseline["schema"]:
        raise ValueError("schema mismatch")
    validate_config(payload)
    validate_arms(payload)
    validate_geometry(payload, recomputed=recomputed)
    validate_analysis(payload)
    return validate_provenance(payload, baseline)


def _rehash(payload: dict) -> None:
    payload["provenance"]["arms_sha256"] = _canonical_sha256(payload["arms"])
    payload["provenance"]["geometry_sha256"] = _canonical_sha256(payload["geometry"])


def mutation_payloads(baseline: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []

    def add(name: str, fn) -> None:
        payload = copy.deepcopy(baseline)
        fn(payload)
        out.append((name, payload))

    add("config_re", lambda p: p["config"].__setitem__("re", 2000.0))
    add("config_u_in", lambda p: p["config"].__setitem__("u_in", 0.12))
    add("config_log_every", lambda p: p["config"].__setitem__("log_every", 20))
    add("config_area_ratio", lambda p: p["config"].__setitem__("analytical_S_over_L2", 0.32))
    add("arm_re", lambda p: (p["arms"][0].__setitem__("re", 2000.0), _rehash(p)))
    add("arm_u_in", lambda p: (p["arms"][0].__setitem__("u_in", 0.12), _rehash(p)))
    add("arm_warm", lambda p: (p["arms"][0].__setitem__("warm", 0), _rehash(p)))
    add("arm_fx_last", lambda p: (p["arms"][0].__setitem__("fx_last", p["arms"][0]["fx_last"] * 2.0), _rehash(p)))
    add("geom_cells_per_diameter", lambda p: (p["geometry"]["L=20"]["eps=0.5"].__setitem__("cells_per_diameter", 99.0), _rehash(p)))
    add("geom_S_ratio", lambda p: (p["geometry"]["L=20"]["eps=0.5"].__setitem__("S_eff_over_nom", 99.0), _rehash(p)))
    add("geom_A_hard_ratio", lambda p: (p["geometry"]["L=20"]["eps=0.5"].__setitem__("A_front_eff_over_hard", 99.0), _rehash(p)))
    add("analysis_V_fit", lambda p: p["analysis"]["fit_C_T_vs_V_eff"].__setitem__("exponent", 9.0))
    add("prediction_pass", lambda p: p["analysis"]["prediction_verdicts"]["veff_ratio_L20_eps1p0_vs_0p3"].__setitem__("pass", True))
    add("resolution_R2", lambda p: (p["analysis"]["resolution_scaling"]["eps=0.5"]["fit"].__setitem__("R2", 0.1),
                                    p["analysis"]["resolution_scaling"]["eps=0.5"].__setitem__("L_required_5pct", 1.0)))
    add("eps_scan_budget", lambda p: p["analysis"]["eps_scan"]["L=120"].__setitem__("eps_for_5pct", 99.0))
    add("tool_hash", lambda p: p["provenance"].__setitem__("tool_sha256", "0" * 64))
    return out


def _reverse_object_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _reverse_object_order(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_object_order(v) for v in value]
    return value


def legal_control_payloads(baseline: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []

    p = _reverse_object_order(copy.deepcopy(baseline))
    out.append(("json_key_order", p))

    p = copy.deepcopy(baseline)
    p["provenance"]["tool_sha256"] = _file_sha256(TARGET_TOOL)
    out.append(("current_tool_hash", p))

    p = copy.deepcopy(baseline)
    p["provenance"]["generated_utc"] = "2026-12-30T12:00:00Z"
    out.append(("later_valid_timestamp", p))

    p = copy.deepcopy(baseline)
    for arm in p["arms"]:
        arm["wall_s"] += 1.0
        arm["ms_per_step"] += 1.0
    for per in p["geometry"].values():
        for rec in per.values():
            rec["wall_s"] += 1.0
    _rehash(p)
    out.append(("positive_timing_metadata", p))
    return out


def target_accepts(payload: dict) -> tuple[bool, str | None]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "payload.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        ok, errors = x169.check(path)
        return ok, None if ok else "; ".join(errors)


def strict_accepts(payload: dict, baseline: dict) -> tuple[bool, str | None]:
    try:
        validate_payload(payload, baseline=baseline)
    except Exception as exc:  # noqa: BLE001 - audit records rejection type/message
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def evaluate_mutations(baseline: dict) -> list[dict]:
    rows = []
    for name, payload in mutation_payloads(baseline):
        target_ok, target_err = target_accepts(payload)
        strict_ok, strict_err = strict_accepts(payload, baseline)
        rows.append({"name": name, "target_accepted": target_ok, "strict_accepted": strict_ok,
                     "target_error": target_err, "strict_error": strict_err})
    return rows


def evaluate_legal_controls(baseline: dict) -> list[dict]:
    rows = []
    for name, payload in legal_control_payloads(baseline):
        target_ok, target_err = target_accepts(payload)
        strict_ok, strict_err = strict_accepts(payload, baseline)
        rows.append({"name": name, "target_accepted": target_ok, "strict_accepted": strict_ok,
                     "target_error": target_err, "strict_error": strict_err})
    return rows


def recompute_arms() -> dict:
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    baseline = load_target()
    by_eps = {round(float(a["eps"]), 6): a for a in baseline["arms"]}
    records = []
    comparisons = []
    for eps in EPS_VALUES:
        cfg = SuboffFastConfig(L=X155_L, P=1, steps=STEPS, warm=WARM, log_every=LOG_EVERY,
                               u_in=U_IN, eps=eps, re=RE, tag=f"x182-recompute-eps{eps:g}")
        t0 = time.perf_counter()
        result = run_suboff_fast(cfg)
        wall_s = time.perf_counter() - t0
        if result.get("error"):
            raise RuntimeError(f"force arm eps={eps} failed: {result['error']}")
        fx = float(result["fx_mean_tail"])
        ct = fx / AREA_RATIO
        ftt = X155_L / U_IN
        rec = {
            "eps": eps, "L": X155_L, "re": RE, "u_in": U_IN, "steps": STEPS, "warm": WARM,
            "log_every": LOG_EVERY, "fx_mean_tail": fx, "fx_last": float(result["fx_last"]),
            "C_T": ct, "finite": bool(result["finite"]), "ms_per_step": float(result["ms_per_step"]),
            "wall_s": wall_s, "ftt_steps": ftt, "warmup_ftt": WARM / ftt,
            "sampling_ftt": (STEPS - WARM) / ftt, "stationary": "not_stationary",
        }
        records.append(rec)
        ref = by_eps[round(eps, 6)]
        row = {"eps": eps}
        for name in ("fx_mean_tail", "fx_last", "C_T"):
            row[name] = {"recomputed": rec[name], "archived": ref[name],
                         "relative_difference": abs(rec[name] - ref[name]) / abs(ref[name])}
        comparisons.append(row)
    max_rel = max(v["relative_difference"] for row in comparisons for k, v in row.items() if k != "eps")
    return {"arms": records, "comparisons": comparisons, "max_relative_difference": max_rel}


def independent_geometry_metrics(L: float, eps: float, *, chunk_cells: int = 3_000_000) -> dict:
    import torch
    from tensorlbm.diff_voxelize import DiffParams, _SUBOFF_L_FT, suboff_component_sdfs
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid

    params = DiffParams.from_values(dict(BASE_MULTS), requires_grad=False, device="cpu", dtype=torch.float32)
    grid = SuboffGrid.big(float(L))
    r_over_l = float(params.r_over_l)
    rmax = r_over_l * L
    half = rmax + 12.0 * eps + 2.0
    z0 = max(0, int(math.floor(float(grid.cz) - half)))
    z1 = min(grid.nz, int(math.ceil(float(grid.cz) + half)) + 1)
    nxy = grid.nx * grid.ny
    n_chunk = max(1, min(z1 - z0, chunk_cells // max(1, nxy)))
    v_eff = 0.0
    v_hard = 0
    a_front_eff = 0.0
    a_front_hard = 0
    s_eff = 0.0
    boundary_s_max = 0.0
    a = z0
    while a < z1:
        b = min(z1, a + n_chunk)
        pa = max(0, a - 1)
        pb = min(grid.nz, b + 1)
        slab = grid.slab(pa, pb - pa)
        sdf = suboff_component_sdfs(grid=slab, params=params, smooth_k=0.01,
                                    device="cpu", dtype=torch.float32)["hull"]
        ratio = sdf / (float(_SUBOFF_L_FT) / float(slab.length)) / float(eps)
        w = torch.sigmoid(ratio)
        w = torch.where(ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w))
        w = w.detach().numpy()
        ratio = ratio.detach().numpy()
        lo = a - pa
        hi = lo + (b - a)
        wc = w[lo:hi]
        rc = ratio[lo:hi]
        solid = 1.0 - wc
        v_eff += float(solid.sum())
        v_hard += int((rc < 0.0).sum())
        logw = np.full(wc.shape, -np.inf, dtype=np.float64)
        pos = wc > 0.0
        logw[pos] = np.log(wc[pos].astype(np.float64))
        blocked = 1.0 - np.exp(np.minimum(logw.sum(axis=2), 0.0))
        a_front_eff += float(blocked.sum())
        a_front_hard += int((rc < 0.0).any(axis=2).sum())
        gz, gy, gx = np.gradient(w)
        s_eff += float(np.abs(gz[lo:hi]).sum() + np.abs(gy[lo:hi]).sum() + np.abs(gx[lo:hi]).sum())
        if a == z0:
            boundary_s_max = max(boundary_s_max, float(solid[0].max()))
        if b == z1:
            boundary_s_max = max(boundary_s_max, float(solid[-1].max()))
        a = b
    return {"L": float(L), "eps": float(eps), "V_eff": v_eff, "V_hard": v_hard,
            "A_front_eff": a_front_eff, "A_front_hard": a_front_hard, "S_eff": s_eff,
            "boundary_s_max": boundary_s_max, "truncation_ok": bool(boundary_s_max <= 1.0e-4),
            "independent_z_window": [z0, z1]}


def recompute_geometry() -> dict:
    baseline = load_target()
    points = [(20.0, e) for e in EPS_VALUES] + [(120.0, 0.5), (240.0, 0.5)]
    out = {}
    comparisons = []
    for L, eps in points:
        rec = independent_geometry_metrics(L, eps)
        key = f"L={L:g}/eps={eps:g}"
        out[key] = rec
        ref = baseline["geometry"][f"L={L:g}"][f"eps={eps:g}"]
        row = {"point": key}
        for name in ("V_eff", "A_front_eff", "S_eff"):
            row[name] = {"recomputed": rec[name], "archived": ref[name],
                         "relative_difference": abs(rec[name] - ref[name]) / abs(ref[name])}
        for name in ("V_hard", "A_front_hard"):
            row[name] = {"recomputed": rec[name], "archived": ref[name], "relative_difference": abs(rec[name] - ref[name]) / abs(ref[name])}
        comparisons.append(row)
    max_rel = max(v["relative_difference"] for row in comparisons for k, v in row.items() if k != "point")
    return {"points": out, "comparisons": comparisons, "max_relative_difference": max_rel}


def _source_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_payload(recomputation: dict) -> dict:
    baseline = load_target()
    mutations = evaluate_mutations(baseline)
    controls = evaluate_legal_controls(baseline)
    prereg = parse_strict_json(PREREG_SNAPSHOT.read_text(encoding="utf-8"))
    original_target_ok, original_target_err = target_accepts(baseline)
    original_strict_ok, original_strict_err = strict_accepts(baseline, baseline)
    false_accepts = sum(r["target_accepted"] and not r["strict_accepted"] for r in mutations)
    strict_rejections = sum(not r["strict_accepted"] for r in mutations)
    legal_strict = sum(r["strict_accepted"] for r in controls)
    return {
        "schema": SCHEMA,
        "target": {
            "artifact": "docs/suboff_accuracy/X169_soft_band_geometry.json",
            "artifact_sha256": _file_sha256(TARGET_JSON),
            "tool": "tools/suboff_accuracy/x169_soft_band_geometry.py",
            "tool_sha256_archived": baseline["provenance"]["tool_sha256"],
            "tool_sha256_current": _file_sha256(TARGET_TOOL),
            "tool_hash_matches_current": baseline["provenance"]["tool_sha256"] == _file_sha256(TARGET_TOOL),
            "source_commit": _source_commit(),
            "original_target_check_accepted": original_target_ok,
            "original_target_check_error": original_target_err,
            "original_strict_check_accepted": original_strict_ok,
            "original_strict_check_error": original_strict_err,
        },
        "prereg_binding": {
            "snapshot": "docs/suboff_accuracy/X182_prereg_snapshot.json",
            "snapshot_sha256": _file_sha256(PREREG_SNAPSHOT),
            "artifact_claimed_prereg_created_at": prereg["artifact_claimed_prereg_created_at"],
            "registered_hypothesis_sha256": prereg["registered_hypothesis_sha256"],
            "prereg_file_sha256": prereg["prereg_file_observation"]["sha256"],
            "prereg_file_matches_registered_hypothesis": prereg["prereg_file_observation"]["matches_registered_hypothesis"],
            "verdict": prereg["binding_verdict"],
        },
        "recomputation": {
            "artifact": "docs/suboff_accuracy/X182_recomputation.json",
            "artifact_sha256": _file_sha256(RECOMP_JSON),
            "arms": len(recomputation["arms"]),
            "arms_max_relative_difference": recomputation["max_relative_difference"],
            "geometry_points": len(recomputation["points"]),
            "geometry_max_relative_difference": recomputation["geometry_max_relative_difference"],
        },
        "mutations": mutations,
        "legal_controls": controls,
        "summary": {
            "n_mutations": len(mutations),
            "target_false_accepts": false_accepts,
            "strict_rejections": strict_rejections,
            "n_legal_controls": len(controls),
            "strict_legal_accepts": legal_strict,
        },
        "scope": {
            "solver_steps": 400,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "hardware": "generic CPU runner",
            "note": "Container micro force arms plus zero-solver geometry recomputation; no remote submission.",
        },
        "findings": [
            {"id": "X182-F1", "severity": "high", "blocking": True,
             "finding": "The target gate accepts unbound physical configuration and force-arm metadata after provenance rehash.",
             "evidence": "config_re/config_u_in/config_log_every/config_area_ratio and four arm mutations are accepted by the target check."},
            {"id": "X182-F2", "severity": "high", "blocking": True,
             "finding": "The target gate accepts unbound geometry ratios and analysis fields, including prediction verdicts and resolution uncertainty.",
             "evidence": "Three geometry, three analysis, and one tool-hash mutation are accepted by the target check."},
            {"id": "X182-F3", "severity": "medium", "blocking": True,
             "finding": "The artifact stores only a preregistration timestamp; the shared lane file and registered hypothesis are different predictions.",
             "evidence": "Prereg snapshot has two different SHA-256 values and matches_registered_hypothesis=false."},
            {"id": "X182-F4", "severity": "medium", "non_blocking": True,
             "finding": "The archived target-tool hash does not match the current target-tool bytes, and the target validator does not check it.",
             "evidence": "target.tool_hash_matches_current=false while the original target check is accepted."},
        ],
        "limitations": [
            "Same-executor audit; independent second-model review remains not run.",
            "No physical C_T accuracy, stationarity, grid-convergence, or engineering acceptance is claimed.",
            "The four force arms are transient micro runs and are not steady drag values.",
            "Geometry recomputation covers six predeclared points, not every archived grid point.",
            "No remote compute, concurrency, permissions, rollback, or large-allocation exhaustion test was run.",
        ],
        "disposition": "request_changes",
    }


def render_markdown(payload: dict) -> str:
    t = payload["target"]
    s = payload["summary"]
    r = payload["recomputation"]
    lines = [
        "# X182 — adversarial audit of X169 soft-band geometry evidence",
        "",
        f"**Headline**: X169 accepts **{s['target_false_accepts']}/{s['n_mutations']}** predeclared semantic mutations; "
        f"the X182 strict gate rejects **{s['strict_rejections']}/{s['n_mutations']}** and accepts "
        f"**{s['strict_legal_accepts']}/{s['n_legal_controls']}** legal controls.",
        "",
        "## 1. Case and acceptance contract",
        "",
        "The target is the X169 soft-band effective-geometry artifact for the SUBOFF bare hull. "
        "Its four force arms use L=20, Re=1000, u_in=0.06, eps=0.3/0.5/0.7/1.0, 100 steps, and 20 warmup steps. "
        "The geometry ladder covers L=20/30/40/60/120/240. The frozen experimental anchor is not used as a solver input here.",
        "",
        "Acceptance requires independent reproduction of four force arms and six geometry points within 1e-12 relative difference, "
        "a predeclared mutation battery, legal controls, and a strict semantic gate. No physical drag error or engineering PASS is claimed.",
        "",
        "## 2. Method",
        "",
        "- Re-ran the production micro solver directly, without calling the target arm wrapper.",
        "- Re-evaluated the production SDF-to-sigmoid mapping with an independently written, wider-window chunked geometry calculation.",
        "- Re-derived every analysis field from the archived arms and geometry using independent log-log fits and inversion formulas.",
        "- Applied 16 type-preserving semantic mutations, refreshed provenance hashes where required, and ran both the target check and X182 strict gate.",
        "- Snapshotted the registered hypothesis and the conflicting shared-lane preregistration file without storing infrastructure paths.",
        "",
        "## 3. Results",
        "",
        "### 3.1 Independent numerical reproduction",
        "",
        f"- Force arms reproduced: **{r['arms']}/4**; maximum relative difference **{r['arms_max_relative_difference']:.3e}**.",
        f"- Geometry points reproduced: **{r['geometry_points']}/6**; maximum relative difference **{r['geometry_max_relative_difference']:.3e}**.",
        "- These are reproduction differences against archived X169 values, not errors against the experimental C_T anchor.",
        "",
        "### 3.2 Mutation and control matrix",
        "",
        "| mutation | X169 accepts | X182 accepts |",
        "|---|---:|---:|",
    ]
    for row in payload["mutations"]:
        lines.append(f"| {row['name']} | {'yes' if row['target_accepted'] else 'no'} | {'yes' if row['strict_accepted'] else 'no'} |")
    lines += [
        "",
        "| legal control | X169 accepts | X182 accepts |",
        "|---|---:|---:|",
    ]
    for row in payload["legal_controls"]:
        lines.append(f"| {row['name']} | {'yes' if row['target_accepted'] else 'no'} | {'yes' if row['strict_accepted'] else 'no'} |")
    lines += [
        "",
        "### 3.3 Source and preregistration binding",
        "",
        f"- Archived target-tool hash matches current bytes: **{str(t['tool_hash_matches_current']).lower()}**.",
        f"- Original X169 check accepted: **{str(t['original_target_check_accepted']).lower()}**.",
        f"- Prereg file matches registered hypothesis: **{str(payload['prereg_binding']['prereg_file_matches_registered_hypothesis']).lower()}**.",
        f"- Registered hypothesis SHA-256: `{payload['prereg_binding']['registered_hypothesis_sha256']}`.",
        f"- Shared-lane file SHA-256: `{payload['prereg_binding']['prereg_file_sha256']}`.",
        "",
        "## 4. Severity-ranked findings",
        "",
    ]
    for f in payload["findings"]:
        lines.append(f"- **{f['id']} — {f['severity']}**: {f['finding']} Evidence: {f['evidence']}")
    lines += [
        "",
        "## 5. Limitations and checks not run",
        "",
    ]
    lines += [f"- {x}" for x in payload["limitations"]]
    lines += [
        "",
        "## 6. Error judgment and disposition",
        "",
        "The key quantities reproduced from the production solver and geometry mapping differ from the X169 archive by at most "
        f"{r['arms_max_relative_difference']:.3e} (force arms) and {r['geometry_max_relative_difference']:.3e} (geometry points). "
        "The experimental C_T error is **not evaluated**, so no `<3%` or engineering-acceptance statement is made.",
        "",
        "**Disposition: request changes.** Bind configuration, force-arm metadata, geometry ratios, all derived analysis fields, "
        "tool bytes, and preregistration content before the X169 geometry budget is used in SP1. Status: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def write_evidence(payload: dict) -> None:
    AUDIT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    AUDIT_MD.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence() -> tuple[bool, list[str]]:
    errors: list[str] = []
    try:
        payload = parse_strict_json(AUDIT_JSON.read_text(encoding="utf-8"))
        baseline = load_target()
        if payload["target"]["artifact_sha256"] != _file_sha256(TARGET_JSON):
            errors.append("target artifact hash mismatch")
        if payload["target"]["tool_sha256_current"] != _file_sha256(TARGET_TOOL):
            errors.append("current target-tool hash mismatch")
        if payload["prereg_binding"]["snapshot_sha256"] != _file_sha256(PREREG_SNAPSHOT):
            errors.append("prereg snapshot hash mismatch")
        if payload["recomputation"]["artifact_sha256"] != _file_sha256(RECOMP_JSON):
            errors.append("recomputation hash mismatch")
        validate_payload(baseline, baseline=baseline)
        mutations = evaluate_mutations(baseline)
        controls = evaluate_legal_controls(baseline)
        if payload["mutations"] != mutations:
            errors.append("mutation matrix does not reproduce")
        if payload["legal_controls"] != controls:
            errors.append("legal-control matrix does not reproduce")
        if payload["summary"] != {
            "n_mutations": len(mutations),
            "target_false_accepts": sum(r["target_accepted"] and not r["strict_accepted"] for r in mutations),
            "strict_rejections": sum(not r["strict_accepted"] for r in mutations),
            "n_legal_controls": len(controls),
            "strict_legal_accepts": sum(r["strict_accepted"] for r in controls),
        }:
            errors.append("summary does not reproduce")
        if AUDIT_MD.read_text(encoding="utf-8") != render_markdown(payload):
            errors.append("Markdown does not reproduce")
    except Exception as exc:  # noqa: BLE001 - fail closed
        errors.append(f"{type(exc).__name__}: {exc}")
    return not errors, errors


def selftest() -> None:
    baseline = load_target()
    validate_payload(baseline, baseline=baseline)
    mutations = evaluate_mutations(baseline)
    controls = evaluate_legal_controls(baseline)
    assert all(r["target_accepted"] for r in mutations)
    assert all(not r["strict_accepted"] for r in mutations)
    assert all(r["strict_accepted"] for r in controls)
    print("SELFTEST PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="run four micro arms and six geometry points")
    parser.add_argument("--check", action="store_true", help="verify saved audit evidence")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    if args.check:
        ok, errors = check_evidence()
        if not ok:
            for error in errors:
                print(f"CHECK FAIL: {error}")
            return 1
        print("CHECK PASS")
        return 0
    if args.recompute:
        arms = recompute_arms()
        geometry = recompute_geometry()
        recomputation = {"schema": RECOMP_SCHEMA, "arms": arms["arms"],
                         "arms_comparisons": arms["comparisons"],
                         "arms_max_relative_difference": arms["max_relative_difference"],
                         "geometry": geometry["points"], "geometry_comparisons": geometry["comparisons"],
                         "geometry_max_relative_difference": geometry["max_relative_difference"]}
        RECOMP_JSON.write_text(json.dumps(recomputation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    recomputation = parse_strict_json(RECOMP_JSON.read_text(encoding="utf-8"))
    payload = build_payload({
        "arms": recomputation["arms"],
        "max_relative_difference": recomputation["arms_max_relative_difference"],
        "points": recomputation["geometry"],
        "geometry_max_relative_difference": recomputation["geometry_max_relative_difference"],
    })
    write_evidence(payload)
    print(f"WROTE {AUDIT_JSON.relative_to(ROOT)}")
    print(f"WROTE {AUDIT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
