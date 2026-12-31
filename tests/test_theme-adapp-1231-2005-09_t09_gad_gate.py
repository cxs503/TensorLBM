"""Fail-closed gate for the T09 geometry-sensitivity ranking artifact.

Background (defect fixed by this task)
--------------------------------------
The merged artifact ``docs/evidence/ad_opt1/sensitivity_ranking_m37518.json`` carried the
*same* ``g_ad`` value (``-95.50743917870153``, the ``stern_len_mult`` gradient) in all four
rows.  Root cause: in ``test_t09_sensitivity_ranking_m37518.py`` the loop variable ``g_ad``
from the extraction loop leaked into the artifact-writing loop (which only iterates
``(param, g_scaled)``), so every row was written with the *last* parameter's gradient.
The ranking order (driven by ``g_scaled``) was correct; only the ``g_ad`` column was
corrupted.

What this gate does
-------------------
1. Recomputes the audited configuration from scratch through the production
   ``Evaluator(mode="audit")`` (AD gradient + central-difference FD cross-check).
2. ``gate_check`` re-derives every recorded column and emits findings:
   * ``D01`` (blocking): two rows share an identical ``g_ad`` (the stale-variable symptom).
   * ``C14`` (blocking): a recorded ``g_ad`` differs from the fresh recomputation by >1e-9.
   * ``C15`` (blocking): AD vs FD relative error > 1e-5 for any parameter.
   * ``C16`` (blocking): the recorded ranking order is not the descending ``|g_scaled|``
     order of the recomputed values.
   * ``C17`` (blocking): a derived column (``g_scaled``/``abs_g_scaled``/``worth_optimizing``)
     cannot be re-derived from the recorded scalars.
3. ``test_gate_accepts_corrected_artifact`` asserts the corrected artifact passes with zero
   blocking findings.
4. ``test_gate_rejects_original_defect`` reconstructs the original corruption (all rows set
   to the last parameter's ``g_ad``) and asserts the gate emits >=1 blocking finding --
   i.e. the gate would have caught the shipped defect.

The gate is fail-closed: a missing artifact or a missing recomputed scalar is a failure,
never a skip.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.suboff_shape_opt import Evaluator, HULL_PARAMS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "docs", "evidence", "ad_opt1", "sensitivity_ranking_m37518.json")

TOL_REPRO = 1e-9   # recorded vs fresh recomputation (FP64 determinism)
TOL_AD_FD = 1e-5   # AD vs central-difference FD (FP64)
TOL_IDENT = 1e-12  # re-derivation of derived columns

# --------------------------------------------------------------------------- #
# configuration (mirrors the audited test)
# --------------------------------------------------------------------------- #

def _make_cfg():
    return {
        "L": 12.0,
        "n_steps": 10,
        "re": 100.0,
        "u_in": 0.05,
        "rho0": 1.0,
        "epsilon": 0.3,
        "probe_start": 0,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "weight_mode": "sdf",
        "checkpoint": False,
        "wall_method": "free-slip",
        "device": "cpu",
        "dtype": "float64",
        "mults": {},
        "backward_precision": "float64",
    }


def _theta():
    return {
        "r_over_l": 0.15,
        "l_over_d_mult": 1.0,
        "nose_len_mult": 1.0,
        "stern_len_mult": 1.0,
    }


_RECOMPUTE_CACHE: dict = {}


def _recompute() -> dict:
    """Fresh AD + FD recomputation through the production Evaluator (cached)."""
    if _RECOMPUTE_CACHE:
        return _RECOMPUTE_CACHE
    cfg = _make_cfg()
    theta = _theta()
    with tempfile.TemporaryDirectory() as out_dir:
        ev = Evaluator(cfg, world_size=1, out_dir=out_dir)
        res = ev(
            mode="audit",
            theta=theta,
            n_steps=10,
            grad=True,
            fd={"groups": [{"params": list(HULL_PARAMS), "rel_steps": ["1e-4"]}]},
        )
    fd = res.get("fd") or {}
    per_param = {}
    for name in HULL_PARAMS:
        entries = fd.get(name) or {}
        assert entries, f"no FD entry recomputed for {name}"
        key = min(entries.keys(), key=lambda k: float(k))
        row = entries[key]
        per_param[name] = {
            "g_ad": float(row["g_ad"]),
            "g_fd": float(row["g_fd"]),
            "rel_err": float(row["rel_err"]),
        }
    _RECOMPUTE_CACHE.update({"theta": theta, "per_param": per_param})
    return _RECOMPUTE_CACHE


# --------------------------------------------------------------------------- #
# gate logic
# --------------------------------------------------------------------------- #

def gate_check(artifact: dict, recomputed: dict) -> list[dict]:
    """Return a list of findings; empty list == pass.  Fail-closed on missing data."""
    findings: list[dict] = []
    ranking = artifact.get("ranking")
    if not isinstance(ranking, list) or len(ranking) != len(HULL_PARAMS):
        return [{"code": "C00", "severity": "blocking",
                 "detail": "artifact has no well-formed 4-row ranking"}]

    theta = recomputed["theta"]
    per_param = recomputed["per_param"]

    # D01: distinctness of the recorded g_ad column (the stale-variable symptom).
    gads = [float(r["g_ad"]) for r in ranking]
    if len(set(gads)) != len(gads):
        findings.append({
            "code": "D01",
            "severity": "blocking",
            "detail": (
                "duplicate g_ad values across rows: "
                + ", ".join(f"{r['parameter']}={r['g_ad']}" for r in ranking)
            ),
        })

    for r in ranking:
        name = r["parameter"]
        rec_gad = float(r["g_ad"])
        # C14: recorded g_ad must match the fresh recomputation.
        ref_gad = per_param[name]["g_ad"]
        if abs(rec_gad - ref_gad) > TOL_REPRO * max(1.0, abs(ref_gad)):
            findings.append({
                "code": "C14",
                "severity": "blocking",
                "detail": (
                    f"row {r['rank']} ({name}) recorded g_ad={rec_gad} differs from "
                    f"recomputed {ref_gad} by more than {TOL_REPRO:g}"
                ),
            })
        # C15: AD vs FD cross-check on the recomputed scalars.
        if per_param[name]["rel_err"] > TOL_AD_FD:
            findings.append({
                "code": "C15",
                "severity": "blocking",
                "detail": (
                    f"{name}: AD vs FD rel_err={per_param[name]['rel_err']:g} > {TOL_AD_FD:g}"
                ),
            })
        # C17: derived columns must re-derive from the recorded g_ad.
        g_scaled = rec_gad * theta[name]
        if abs(g_scaled - float(r["g_scaled"])) > TOL_IDENT * max(1.0, abs(g_scaled)):
            findings.append({
                "code": "C17",
                "severity": "blocking",
                "detail": f"{name}: g_scaled not re-derivable from recorded g_ad",
            })
        if abs(abs(g_scaled) - float(r["abs_g_scaled"])) > TOL_IDENT * max(1.0, abs(g_scaled)):
            findings.append({
                "code": "C17",
                "severity": "blocking",
                "detail": f"{name}: abs_g_scaled not re-derivable from recorded g_ad",
            })
        if bool(r["worth_optimizing"]) != (abs(g_scaled) > float(artifact.get("threshold", 1e-4))):
            findings.append({
                "code": "C17",
                "severity": "blocking",
                "detail": f"{name}: worth_optimizing inconsistent with |g_scaled| and threshold",
            })

    # C16: recorded ranking order must equal descending |g_scaled| of recomputed values.
    expected_order = sorted(
        HULL_PARAMS, key=lambda n: abs(per_param[n]["g_ad"] * theta[n]), reverse=True
    )
    recorded_order = [r["parameter"] for r in sorted(ranking, key=lambda r: r["rank"])]
    if recorded_order != expected_order:
        findings.append({
            "code": "C16",
            "severity": "blocking",
            "detail": (
                f"ranking order {recorded_order} != recomputed order {expected_order}"
            ),
        })
    return findings


def _blocking(findings: list[dict]) -> list[dict]:
    return [f for f in findings if f["severity"] == "blocking"]


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #

def test_gate_accepts_corrected_artifact():
    """The corrected artifact must pass the gate with zero blocking findings."""
    assert os.path.exists(ARTIFACT), f"fail-closed: artifact missing at {ARTIFACT}"
    with open(ARTIFACT) as fh:
        artifact = json.load(fh)
    recomputed = _recompute()
    findings = gate_check(artifact, recomputed)
    bad = _blocking(findings)
    assert not bad, "corrected artifact rejected by gate: " + json.dumps(bad)


def test_gate_rejects_original_defect():
    """Reconstruct the shipped corruption and assert the gate catches it.

    The original bug wrote the *last* parameter's ``g_ad`` into every row.  We reproduce
    exactly that on a copy of the corrected artifact and require >=1 blocking finding.
    """
    assert os.path.exists(ARTIFACT), f"fail-closed: artifact missing at {ARTIFACT}"
    with open(ARTIFACT) as fh:
        artifact = json.load(fh)
    recomputed = _recompute()

    corrupted = copy.deepcopy(artifact)
    last_param = HULL_PARAMS[-1]
    last_gad = recomputed["per_param"][last_param]["g_ad"]
    for r in corrupted["ranking"]:
        r["g_ad"] = last_gad
        r["g_scaled"] = last_gad * recomputed["theta"][r["parameter"]]
        r["abs_g_scaled"] = abs(r["g_scaled"])

    findings = gate_check(corrupted, recomputed)
    bad = _blocking(findings)
    assert bad, "gate failed to reject the reconstructed original defect (fail-open!)"
    codes = {f["code"] for f in bad}
    assert "D01" in codes, f"expected D01 (duplicate g_ad) among {sorted(codes)}"


def test_recomputed_gradients_are_distinct_and_fd_verified():
    """Sanity: the production Evaluator yields distinct, FD-verified per-param gradients."""
    recomputed = _recompute()
    gads = [recomputed["per_param"][n]["g_ad"] for n in HULL_PARAMS]
    assert len(set(gads)) == len(gads), f"recomputed g_ad not distinct: {gads}"
    for n in HULL_PARAMS:
        assert recomputed["per_param"][n]["rel_err"] <= TOL_AD_FD, (
            f"{n}: AD vs FD rel_err={recomputed['per_param'][n]['rel_err']:g} > {TOL_AD_FD:g}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
