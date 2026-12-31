"""X304 -- boundary-factor audit of the SP1 period-2 boundary-pump claim (fp64 micro arms).

SP1 (prereg/SP1.json 2026-12-31T13:41:31Z, findings/SP1.md 2026-12-31T13:43:48Z) ranks the
period-2 (Nyquist) instability of the SUBOFF wall-model LES runner as a *boundary-driven*
grid-scale mode and proposes two candidate lines in the far-field block: the sponge faces
miss ``x-`` and the non-equilibrium far-field BC is applied a second time after the sponge.
X299 (findings/X299.md 2026-12-31T14:42:29Z) ran the field-level fp32/fp64 control; its own
fp64 arms B (no sponge) and C (inlet sponge) leave the full-domain ux Nyquist maximum
unchanged (4.551e-05 -> 4.636e-05), but it did not adjudicate SP1's claim, and SP1's second
candidate line (single far-field application) has never been run by any lane.

This tool runs the predeclared five-arm fp64 factorial (prereg/X304.json, written before any
arm was run):

======  =========  ============  ============  ==========================================
arm     geometry   inlet sponge  far-field     role
======  =========  ============  ============  ==========================================
P0      hull       no            twice (prod)  baseline = reproduction of X299 arm B
P1      hull       no            once          SP1 candidate line 2 alone
P2      hull       yes           once          both SP1 candidate lines
P3      channel    no            twice (prod)  geometry factor (no hull)
P4      channel    yes           once          minimal boundary + no hull = interior pump
======  =========  ============  ============  ==========================================

Every arm is executed by the *unmodified* SP1 micro harness
(``tools/suboff_accuracy/sp1_micro.py``); the only injected elements are

* a passive ``Recorder`` subclass that records the dtype of the population tensors seen by
  the control-volume observer hook (the harness hard-codes ``precision: "fp32"`` in its
  configuration block, so the dtype has to be evidenced, not read off that field);
* a counting wrapper around the far-field BC function, so the number of far-field
  applications per step is measured rather than assumed;
* for the single-far-field arms, an *in-memory* copy of the runner module whose source is
  the checked-in source with exactly one line replaced (the post-sponge ``f = outer(f)``
  call).  The checked-in file is never modified; the unified diff is emitted as the minimal
  fix proposal.

Metrics and the decision rules are predeclared in ``prereg/X304.json``; nothing in the
evidence JSON is hand-entered.  ``--check`` recomputes the comparison from the stored arm
JSONs and fails closed on any mismatch.

CLI
---
``--run --arm P0..P4 --out <json>``   run one arm and write its JSON
``--compare``                          build the evidence JSON + markdown from the arm JSONs
``--check``                            recompute and compare with the stored evidence
``--diff``                             print the minimal single-far-field patch
``--report``                           render the interpretation markdown from the evidence
``--ledger --ledger-path <jsonl>``     append protocol-5 ledger rows for the arms
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

SCHEMA = "suboff-accuracy/x304-boundary-factor/v1"
LANE = "X304"
RUNNER_REL = "src/tensorlbm/suboff_wallmodel_les_runner.py"
FARFIELD_FN = "non_equilibrium_far_field_bc_3d"
PATCH_PATTERN = "        f = outer(f)\n"
PATCH_REPLACEMENT = (
    "        f = f  # X304 variant: post-sponge far-field application skipped (single outer)\n"
)
FIRST_OUTER = "f = outer(stream3d(post))"

# --- predeclared constants (prereg/X304.json, created 2026-12-31T15:59:41Z) ------------
PREREG_CREATED_AT = "2026-12-31T15:59:41Z"
G_RATIO_WINDOW = (0.5, 2.0)
AMP_RATIO_WINDOW = (0.33, 3.0)
SUPPRESSION_RATIO = 0.1
REPRO_G_WINDOW = (0.5, 2.0)
REPRO_AMP_WINDOW = (0.33, 3.0)
REQUIRED_STEPS = 600
ARM_ORDER = ("P0", "P1", "P2", "P3", "P4")
ARMS: dict[str, dict[str, Any]] = {
    "P0": {"geometry": "suboff", "inlet_sponge": False, "single_outer": False},
    "P1": {"geometry": "suboff", "inlet_sponge": False, "single_outer": True},
    "P2": {"geometry": "suboff", "inlet_sponge": True, "single_outer": True},
    "P3": {"geometry": "channel", "inlet_sponge": False, "single_outer": False},
    "P4": {"geometry": "channel", "inlet_sponge": True, "single_outer": True},
}
X299_REFERENCE_ARMS = {
    "B": "docs/suboff_accuracy/X299_arm_B_L20_fp64.json",
    "C": "docs/suboff_accuracy/X299_arm_C_L20_fp64_sponge.json",
}
DEFAULT_ARM_DIR = "docs/suboff_accuracy"
EVIDENCE_JSON = "docs/suboff_accuracy/X304_boundary_factor.json"
EVIDENCE_MD = "docs/suboff_accuracy/X304_boundary_factor.md"

LEDGER_KEYS = (
    "lane",
    "run_id",
    "source_path",
    "hull_cells_L",
    "cells_total",
    "levels",
    "Re",
    "Ma",
    "collision",
    "wall_treatment",
    "domain_Lf",
    "viscosity_floor",
    "steps",
    "flow_through",
    "C_T",
    "C_T_ref",
    "rel_err",
    "stationary",
    "ci95_pct",
    "batch",
    "hardware",
    "procs",
    "s_per_step",
    "wall_s",
    "job_id",
    "prereg_before_run",
    "date",
    "note",
)


# --------------------------------------------------------------------------------------
# source patch (single far-field application)
# --------------------------------------------------------------------------------------
def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def runner_path() -> Path:
    return ROOT / RUNNER_REL


def patched_source() -> tuple[str, str, list[str]]:
    """Return ``(patched, original, unified_diff)`` for the single-far-field variant."""
    src = runner_path().read_text(encoding="utf-8")
    if src.count(PATCH_PATTERN) != 1 or src.count(FIRST_OUTER) != 1:
        raise RuntimeError("runner source does not match the expected boundary block")
    patched = src.replace(PATCH_PATTERN, PATCH_REPLACEMENT)
    diff = list(
        difflib.unified_diff(
            src.splitlines(),
            patched.splitlines(),
            fromfile="a/" + RUNNER_REL,
            tofile="b/" + RUNNER_REL,
            lineterm="",
            n=2,
        )
    )
    return patched, src, diff


def load_runner(single_outer: bool) -> tuple[Any, bool]:
    """Return the production runner module or an in-memory single-far-field variant."""
    import tensorlbm  # noqa: F401  (make the package importable for the relative imports)

    if not single_outer:
        import tensorlbm.suboff_wallmodel_les_runner as R

        return R, False
    patched, _, _ = patched_source()
    mod = types.ModuleType("tensorlbm._x304_runner_single_outer")
    mod.__package__ = "tensorlbm"
    mod.__file__ = str(runner_path())
    # the dataclass machinery resolves annotations through sys.modules[cls.__module__]
    sys.modules[mod.__name__] = mod
    exec(compile(patched, mod.__file__, "exec"), mod.__dict__)
    return mod, True


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def extract_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Pull the predeclared metrics out of one sp1-micro arm JSON."""
    import x299_fp64_period2_control as X299

    analysis = payload.get("analysis", {})
    ux = analysis.get("roi_field", {}).get("ux", {})
    blocks = ux.get("blocks", {}) if isinstance(ux, dict) else {}
    fdn = analysis.get("full_domain_nyquist", {}).get("ux", {})
    fdn = fdn if isinstance(fdn, dict) else {}
    far = fdn.get("far_field", {}) if isinstance(fdn.get("far_field"), dict) else {}
    near = fdn.get("near_wall", {}) if isinstance(fdn.get("near_wall"), dict) else {}
    series = payload.get("series", {})
    run = payload.get("run", {})
    amp = fdn.get("max_nyquist_amplitude_fluid")
    if amp is None:
        amp = far.get("max_nyquist_amplitude")
    return {
        "steps_completed": int(run.get("steps_completed", 0)),
        "rc": int(run.get("rc", -1)),
        "s_per_step": float(run.get("s_per_step", float("nan"))),
        "wall_s": float(run.get("wall_s", float("nan"))),
        "field_ux_late_growth_rate_per_step": blocks.get("late_growth_rate_per_step"),
        "field_ux_late_growth_r2": blocks.get("late_growth_r2"),
        "field_ux_block": blocks.get("block"),
        "field_ux_n_blocks": blocks.get("n_blocks"),
        "field_ux_mode_rms_per_block": blocks.get("mode_rms_per_block"),
        "field_ux_mode_max_per_block": blocks.get("mode_max_per_block"),
        "full_domain_ux_nyquist_max": amp,
        "full_domain_ux_nyquist_max_far_field": far.get("max_nyquist_amplitude"),
        "full_domain_ux_nyquist_max_near_wall": near.get("max_nyquist_amplitude"),
        "full_domain_ux_nyquist_rms_far_field": far.get("rms_nyquist_amplitude"),
        "full_domain_ux_nyquist_argmax_zyx": fdn.get("argmax_zyx"),
        "tail3_ct_cv_rate_per_step": X299.tail_growth(series.get("ct_cv", [])).get(
            "rate_per_step"
        ),
        "tail3_ke_roi_rate_per_step": X299.tail_growth(series.get("ke_roi", [])).get(
            "rate_per_step"
        ),
        "gate_label_full_window": analysis.get("gate", {}).get("full_window", {}).get("label"),
        "series_finite": bool(
            all(
                np.all(np.isfinite(np.asarray(v, dtype=np.float64)))
                for v in series.values()
                if isinstance(v, list) and v
            )
        ),
    }


def _ratio(num: Any, den: Any) -> float | None:
    if num is None or den is None:
        return None
    num = float(num)
    den = float(den)
    if not np.isfinite(num) or not np.isfinite(den) or den == 0.0:
        return None
    return num / den


def _within(value: float | None, window: tuple[float, float]) -> bool:
    return value is not None and window[0] <= value <= window[1]


# --------------------------------------------------------------------------------------
# arm execution
# --------------------------------------------------------------------------------------
def run_arm(
    arm: str,
    out: str,
    *,
    steps: int = REQUIRED_STEPS,
    budget_s: float = 105.0,
    threads: int = 7,
    L: float = 20.0,
    re: float = 5.0e5,
    ma: float = 0.1,
) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    spec = ARMS[arm]
    torch.set_default_dtype(torch.float64)
    import sp1_micro as M

    R, is_patched = load_runner(bool(spec["single_outer"]))
    orig_R = M.R
    orig_ff = getattr(R, FARFIELD_FN)
    counter = {"n": 0}

    def counting_farfield(*args: Any, **kwargs: Any) -> Any:
        counter["n"] += 1
        return orig_ff(*args, **kwargs)

    setattr(R, FARFIELD_FN, counting_farfield)
    recorders: list[Any] = []

    class DtypeRecorder(M.Recorder):  # type: ignore[misc, valid-type]
        """Passive subclass: records the dtype of the tensors seen by the observer hook."""

        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.dtype_samples: list[dict[str, str]] = []
            self.dtype_set: set[str] = set()
            recorders.append(self)

        def _observer(self, old, f, post, cv, solid=None, periodic_axes=(), **kw):  # noqa: ANN001
            for label, tensor in (("old", old), ("f", f), ("post", post)):
                if torch.is_tensor(tensor):
                    self.dtype_set.add(f"{label}:{tensor.dtype}")
                    if len(self.dtype_samples) < 3:
                        self.dtype_samples.append({"tensor": label, "dtype": str(tensor.dtype)})
            return super()._observer(old, f, post, cv, solid=solid, periodic_axes=periodic_axes, **kw)

    orig_recorder = M.Recorder
    M.R = R
    M.Recorder = DtypeRecorder
    t0 = time.time()
    try:
        M.run_micro(
            name=f"X304_{arm}_L20_fp64",
            L=L,
            re=re,
            ma=ma,
            steps=steps,
            kernel="bgk_smag",
            nu_scale=1.0,
            ramp_steps=300,
            wall_mode="wall_model_slip",
            solid_handling="marine_bounce",
            geometry=spec["geometry"],
            inlet_sponge=bool(spec["inlet_sponge"]),
            threads=threads,
            budget_s=budget_s,
            roi_margin=6,
            max_roi_cells=12000,
            out=out,
            purpose=(
                f"X304 arm {arm} (fp64, L={L:g}): geometry={spec['geometry']}, "
                f"inlet_sponge={spec['inlet_sponge']}, single_outer={spec['single_outer']}"
            ),
        )
    finally:
        M.Recorder = orig_recorder
        M.R = orig_R
        setattr(R, FARFIELD_FN, orig_ff)
        torch.set_default_dtype(torch.float32)
    wall_total = time.time() - t0

    payload = json.loads(Path(out).read_text(encoding="utf-8"))
    rec = recorders[-1] if recorders else None
    steps_completed = int(payload["run"]["steps_completed"])
    expected = 1 if spec["single_outer"] else 2
    patched_src, src, diff = patched_source()
    payload["x304"] = {
        "lane": LANE,
        "arm": arm,
        "spec": spec,
        "prereg_created_at": PREREG_CREATED_AT,
        "dtype_evidence": {
            "dtype_set": sorted(rec.dtype_set) if rec else [],
            "samples": rec.dtype_samples if rec else [],
        },
        "precision_harness_field": payload["configuration"].get("precision"),
        "precision_actual": "fp64",
        "farfield_applications_total": counter["n"],
        "farfield_applications_per_step": counter["n"] / max(steps_completed, 1),
        "farfield_applications_expected_per_step": expected,
        "runner_source_sha256": _sha256(src),
        "patched_source_sha256": _sha256(patched_src) if is_patched else None,
        "patch_diff": diff if is_patched else [],
        "wall_s_including_setup": wall_total,
        "metrics": extract_metrics(payload),
    }
    Path(out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return payload


# --------------------------------------------------------------------------------------
# comparison + predeclared decision
# --------------------------------------------------------------------------------------
def load_arm(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decide(metrics: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the predeclared rules of prereg/X304.json to the arm metrics."""
    reasons: list[str] = []
    present = [a for a in ARM_ORDER if a in metrics]
    steps_ok = all(metrics[a]["steps_completed"] == REQUIRED_STEPS for a in present)
    finite_ok = all(metrics[a].get("series_finite", False) for a in present)

    def g(arm: str) -> float | None:
        return metrics[arm]["field_ux_late_growth_rate_per_step"] if arm in metrics else None

    def amp(arm: str) -> float | None:
        return metrics[arm]["full_domain_ux_nyquist_max"] if arm in metrics else None

    repro = {
        "g_ratio_P0_over_X299_B": _ratio(g("P0"), reference["B"]["field_ux_late_growth_rate_per_step"]),
        "amp_ratio_P0_over_X299_B": _ratio(amp("P0"), reference["B"]["full_domain_ux_nyquist_max"]),
    }
    repro_ok = _within(repro["g_ratio_P0_over_X299_B"], REPRO_G_WINDOW) and _within(
        repro["amp_ratio_P0_over_X299_B"], REPRO_AMP_WINDOW
    )
    ratios = {
        "g_ratio_P1_over_P0": _ratio(g("P1"), g("P0")),
        "g_ratio_P2_over_P0": _ratio(g("P2"), g("P0")),
        "g_ratio_P3_over_P0": _ratio(g("P3"), g("P0")),
        "g_ratio_P4_over_P2": _ratio(g("P4"), g("P2")),
        "amp_ratio_P1_over_P0": _ratio(amp("P1"), amp("P0")),
        "amp_ratio_P2_over_P0": _ratio(amp("P2"), amp("P0")),
        "amp_ratio_P3_over_P0": _ratio(amp("P3"), amp("P0")),
        "amp_ratio_P4_over_P2": _ratio(amp("P4"), amp("P2")),
    }
    def _clauses(arm: str) -> dict[str, bool]:
        g_value = g(arm)
        amp_ratio = ratios[f"amp_ratio_{arm}_over_P0"]
        return {
            "growth_rate_clause": bool(g_value is not None and g_value <= 0.0),
            "amplitude_clause": bool(
                amp_ratio is not None and amp_ratio <= SUPPRESSION_RATIO
            ),
        }

    clauses_p1 = _clauses("P1")
    clauses_p2 = _clauses("P2")
    suppressed_p1 = clauses_p1["growth_rate_clause"] or clauses_p1["amplitude_clause"]
    suppressed_p2 = clauses_p2["growth_rate_clause"] or clauses_p2["amplitude_clause"]
    invariance_p2 = _within(ratios["g_ratio_P2_over_P0"], G_RATIO_WINDOW) and _within(
        ratios["amp_ratio_P2_over_P0"], AMP_RATIO_WINDOW
    )
    residual_p4 = g("P4") is not None and g("P4") > 0.0

    if len(present) != len(ARM_ORDER):
        verdict = "inconclusive"
        reasons.append(f"arm set incomplete: {sorted(present)}")
    elif not steps_ok:
        verdict = "inconclusive"
        reasons.append("at least one arm did not complete the predeclared 600 steps")
    elif not finite_ok:
        verdict = "inconclusive"
        reasons.append("at least one arm has a non-finite series")
    elif not repro_ok:
        verdict = "inconclusive"
        reasons.append("P0 does not reproduce X299 arm B within the predeclared windows")
    elif suppressed_p2 or suppressed_p1:
        verdict = "falsified"
        which = [name for name, flag in (("P1", suppressed_p1), ("P2", suppressed_p2)) if flag]
        reasons.append(
            "boundary treatment suppresses the field mode in arm(s) "
            + ",".join(which)
            + ": SP1's boundary-pump claim is supported at fp64, X304's hypothesis is falsified"
        )
    elif invariance_p2 and residual_p4:
        verdict = "supported"
        reasons.append(
            "both SP1 candidate lines leave the fp64 field-mode growth rate and Nyquist "
            "amplitude inside the predeclared invariance windows, and the mode still grows "
            "in the hull-free minimal-boundary arm P4"
        )
    elif invariance_p2 and not residual_p4:
        verdict = "falsified_narrowed_to_geometry"
        reasons.append(
            "boundary invariance holds but the mode does not grow in the hull-free arm P4: "
            "the pump is the hull staircase / wall model, not the far-field block"
        )
    else:
        verdict = "inconclusive"
        reasons.append(
            "no suppression, but the P2/P0 ratios fall outside the predeclared invariance "
            "windows: neither supported nor falsified"
        )
    return {
        "verdict": verdict,
        "reasons": reasons,
        "reproduction": repro,
        "reproduction_ok": repro_ok,
        "ratios": ratios,
        "suppressed_P1": suppressed_p1,
        "suppressed_P2": suppressed_p2,
        "suppression_clauses": {"P1": clauses_p1, "P2": clauses_p2},
        "invariance_P2": invariance_p2,
        "residual_growth_P4": residual_p4,
        "steps_ok": steps_ok,
        "finite_ok": finite_ok,
        "predeclared": {
            "g_ratio_window": list(G_RATIO_WINDOW),
            "amp_ratio_window": list(AMP_RATIO_WINDOW),
            "suppression_ratio": SUPPRESSION_RATIO,
            "repro_g_window": list(REPRO_G_WINDOW),
            "repro_amp_window": list(REPRO_AMP_WINDOW),
            "required_steps": REQUIRED_STEPS,
        },
    }


def rerun_determinism(arm_paths: dict[str, str], previous_dir: str | Path) -> dict[str, Any]:
    """Compare the checked-in arms with an earlier execution of the same arms.

    Used once, when the lane was renamed and the five arms were re-executed so that the
    checked-in tool is the tool that produced the checked-in arm JSONs.
    """
    out: dict[str, Any] = {
        "note": "earlier execution of the same five arms (lane label of the first run differs)",
        "arms": {},
    }
    for arm, path in arm_paths.items():
        candidates = sorted(Path(previous_dir).glob(f"*_arm_{arm}.json"))
        if not candidates:
            out["arms"][arm] = {"available": False}
            continue
        current = load_arm(path)
        previous = load_arm(candidates[0])
        series_identical = True
        series_max = 0.0
        for key, values in current.get("series", {}).items():
            other = previous.get("series", {}).get(key, [])
            if len(other) != len(values):
                series_identical = False
                continue
            for a, b in zip(values, other):
                if a != b:
                    series_identical = False
                    series_max = max(series_max, abs(float(a) - float(b)))
        out["arms"][arm] = {
            "available": True,
            "previous_file": candidates[0].name,
            "steps_completed_equal": current["run"]["steps_completed"]
            == previous["run"]["steps_completed"],
            "series_identical": series_identical,
            "series_max_abs_diff": series_max,
            "analysis_identical": current.get("analysis") == previous.get("analysis"),
        }
    out["all_identical"] = all(
        entry.get("available")
        and entry.get("steps_completed_equal")
        and entry.get("series_identical")
        and entry.get("analysis_identical")
        for entry in out["arms"].values()
    )
    return out


def _post_hoc_diagnostics(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Descriptive diagnostics computed after the arms were run (NOT predeclared).

    The predeclared amplitude metric is the maximum of the run-averaged coherent Nyquist
    map, which is dominated by the early high-amplitude phase and is therefore insensitive
    to late-time behaviour.  These diagnostics resolve the mode in time so that the
    predeclared verdict can be read correctly.
    """
    out: dict[str, Any] = {
        "note": (
            "post-hoc, descriptive only; not part of the predeclared decision rules of "
            "prereg/X304.json"
        ),
        "last_block_mode_max": {},
        "last_block_mode_rms": {},
        "last_block_mode_max_ratio_over_P0": {},
        "last_block_mode_rms_ratio_over_P0": {},
        "max_rel_diff_blocks_1_to_8_vs_P0": {},
        "first_block_with_rel_diff_above_1pct_vs_P0": {},
    }
    base_max = metrics.get("P0", {}).get("field_ux_mode_max_per_block") or []
    base_rms = metrics.get("P0", {}).get("field_ux_mode_rms_per_block") or []
    for arm, m in metrics.items():
        mx = m.get("field_ux_mode_max_per_block") or []
        rms = m.get("field_ux_mode_rms_per_block") or []
        if mx:
            out["last_block_mode_max"][arm] = mx[-1]
        if rms:
            out["last_block_mode_rms"][arm] = rms[-1]
        if mx and base_max:
            out["last_block_mode_max_ratio_over_P0"][arm] = _ratio(mx[-1], base_max[-1])
        if rms and base_rms:
            out["last_block_mode_rms_ratio_over_P0"][arm] = _ratio(rms[-1], base_rms[-1])
        if arm != "P0" and rms and base_rms:
            diffs = [
                abs(a - b) / b
                for a, b in zip(rms[:8], base_rms[:8])
                if b not in (0, None)
            ]
            out["max_rel_diff_blocks_1_to_8_vs_P0"][arm] = max(diffs) if diffs else None
            first = None
            for i, (a, b) in enumerate(zip(rms, base_rms)):
                if b and abs(a - b) / b > 0.01:
                    first = i + 1
                    break
            out["first_block_with_rel_diff_above_1pct_vs_P0"][arm] = first
    return out


def build_comparison(
    arm_payloads: dict[str, dict[str, Any]],
    reference_payloads: dict[str, dict[str, Any]],
    arm_paths: dict[str, str] | None = None,
    previous_dir: str | None = None,
) -> dict[str, Any]:
    metrics = {arm: extract_metrics(p) for arm, p in arm_payloads.items()}
    reference = {key: extract_metrics(p) for key, p in reference_payloads.items()}
    decision = decide(metrics, reference)
    ref_ratios = {
        "g_ratio_X299_C_over_B": _ratio(
            reference["C"]["field_ux_late_growth_rate_per_step"],
            reference["B"]["field_ux_late_growth_rate_per_step"],
        ),
        "amp_ratio_X299_C_over_B": _ratio(
            reference["C"]["full_domain_ux_nyquist_max"],
            reference["B"]["full_domain_ux_nyquist_max"],
        ),
    }
    ref_ratios["sponge_invariance_in_archived_evidence"] = bool(
        _within(ref_ratios["g_ratio_X299_C_over_B"], G_RATIO_WINDOW)
        and _within(ref_ratios["amp_ratio_X299_C_over_B"], AMP_RATIO_WINDOW)
    )
    post_hoc = _post_hoc_diagnostics(metrics)
    determinism = (
        rerun_determinism(arm_paths, previous_dir)
        if arm_paths is not None and previous_dir
        else None
    )
    patched_src, src, diff = patched_source()
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "prereg": {
            "created_at": PREREG_CREATED_AT,
            "kind": "audit",
            "target": "SP1 boundary-pump claim + X299 fp64 sponge invariance",
        },
        "arms": metrics,
        "arm_specs": {arm: ARMS[arm] for arm in arm_payloads},
        "arm_variants": {
            arm: {
                "farfield_applications_per_step": p.get("x304", {}).get(
                    "farfield_applications_per_step"
                ),
                "farfield_applications_expected_per_step": p.get("x304", {}).get(
                    "farfield_applications_expected_per_step"
                ),
                "dtype_set": p.get("x304", {}).get("dtype_evidence", {}).get("dtype_set"),
                "patched_source_sha256": p.get("x304", {}).get("patched_source_sha256"),
            }
            for arm, p in arm_payloads.items()
        },
        "x299_archived_reference": reference,
        "x299_archived_ratios": ref_ratios,
        "decision": decision,
        "post_hoc_diagnostics": post_hoc,
        "rerun_determinism": determinism,
        "patch": {
            "runner_source_sha256": _sha256(src),
            "patched_source_sha256": _sha256(patched_src),
            "unified_diff": diff,
        },
        "notes": [
            "All arms are container micro runs (L=20, grid 40x20x20, fp64, <=600 steps, "
            "wall-clock budget <=105 s): flow-through is 0.87, every run is non-stationary, "
            "no C_T accuracy claim is made and no reference value is used.",
            "The harness hard-codes precision='fp32' in its configuration block; the actual "
            "dtype is evidenced by the recorder dtype set of every arm.",
            "The metric 'field_ux_late_growth_rate_per_step' is X299's late-window growth "
            "rate of the roi-field ux Nyquist mode; the per-block envelopes are reported "
            "next to it because a late-window rate can be driven by a transient regrowth.",
        ],
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)):
        return str(value)
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def render_markdown(evidence: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# X304 -- boundary-factor audit of the SP1 period-2 boundary-pump claim")
    add("")
    add(
        f"Preregistered {evidence['prereg']['created_at']} (kind: audit; target: "
        f"{evidence['prereg']['target']}). Generated {evidence['generated_utc']}."
    )
    add("")
    add("## Verdict (machine decision, predeclared rules)")
    add("")
    dec = evidence["decision"]
    add(f"- verdict: **{dec['verdict']}**")
    for reason in dec["reasons"]:
        add(f"- {reason}")
    add(
        f"- reproduction P0 vs X299 arm B: g ratio {_fmt(dec['reproduction']['g_ratio_P0_over_X299_B'])}, "
        f"amplitude ratio {_fmt(dec['reproduction']['amp_ratio_P0_over_X299_B'])} "
        f"(windows {list(REPRO_G_WINDOW)} / {list(REPRO_AMP_WINDOW)})"
    )
    add("")
    add("## Arms (all fp64, L=20, grid 40x20x20, Re=5e5, Ma=0.1, bgk_smag)")
    add("")
    add(
        "| arm | geometry | inlet sponge | far-field/step | steps | rc | s/step | "
        "field ux g (/step) | g r2 | full-domain ux Nyquist max | argmax (z,y,x) | "
        "tail3 C_T-CV (/step) |"
    )
    add("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARM_ORDER:
        if arm not in evidence["arms"]:
            continue
        m = evidence["arms"][arm]
        spec = evidence["arm_specs"][arm]
        var = evidence["arm_variants"][arm]
        add(
            "| {arm} | {geo} | {sponge} | {ff} | {steps} | {rc} | {sps} | {g} | {r2} | "
            "{amp} | {arg} | {tail} |".format(
                arm=arm,
                geo=spec["geometry"],
                sponge="yes" if spec["inlet_sponge"] else "no",
                ff=_fmt(var["farfield_applications_per_step"], 3),
                steps=m["steps_completed"],
                rc=m["rc"],
                sps=_fmt(m["s_per_step"], 3),
                g=_fmt(m["field_ux_late_growth_rate_per_step"]),
                r2=_fmt(m["field_ux_late_growth_r2"], 3),
                amp=_fmt(m["full_domain_ux_nyquist_max"]),
                arg=m["full_domain_ux_nyquist_argmax_zyx"],
                tail=_fmt(m["tail3_ct_cv_rate_per_step"]),
            )
        )
    add("")
    add("## Predeclared ratios")
    add("")
    add("| ratio | value |")
    add("|---|---|")
    for key, value in dec["ratios"].items():
        add(f"| {key} | {_fmt(value)} |")
    for key, value in evidence["x299_archived_ratios"].items():
        add(f"| {key} (archived X299 B/C) | {_fmt(value)} |")
    add("")
    add("## Per-block field-mode envelopes (diagnostic, not part of the decision)")
    add("")
    for arm in ARM_ORDER:
        if arm not in evidence["arms"]:
            continue
        m = evidence["arms"][arm]
        add(f"- {arm} mode_rms_per_block: {m['field_ux_mode_rms_per_block']}")
        add(f"- {arm} mode_max_per_block: {m['field_ux_mode_max_per_block']}")
    add("")
    add("## Post-hoc diagnostics (descriptive, NOT predeclared)")
    add("")
    ph = evidence["post_hoc_diagnostics"]
    add("| arm | last-block mode max | ratio over P0 | last-block mode rms | ratio over P0 |")
    add("|---|---|---|---|---|")
    for arm in ARM_ORDER:
        if arm not in evidence["arms"]:
            continue
        add(
            "| {arm} | {mx} | {mxr} | {rms} | {rmsr} |".format(
                arm=arm,
                mx=_fmt(ph["last_block_mode_max"].get(arm)),
                mxr=_fmt(ph["last_block_mode_max_ratio_over_P0"].get(arm)),
                rms=_fmt(ph["last_block_mode_rms"].get(arm)),
                rmsr=_fmt(ph["last_block_mode_rms_ratio_over_P0"].get(arm)),
            )
        )
    add("")
    add(
        "- max relative difference of the per-block mode rms against P0 over blocks 1-8: "
        + json.dumps(ph["max_rel_diff_blocks_1_to_8_vs_P0"], ensure_ascii=False)
    )
    add(
        "- first block whose mode rms differs from P0 by more than 1%: "
        + json.dumps(ph["first_block_with_rel_diff_above_1pct_vs_P0"], ensure_ascii=False)
    )
    add("")
    add("## Minimal patch under test (single far-field application)")
    add("")
    add("```diff")
    for line in evidence["patch"]["unified_diff"]:
        add(line)
    add("```")
    add("")
    add("## Notes and limits")
    add("")
    for note in evidence["notes"]:
        add(f"- {note}")
    add("")
    return "\n".join(lines)


def render_report(evidence: dict[str, Any]) -> str:
    """Hand-written reading of the evidence, with every number injected from the JSON."""
    arms = evidence["arms"]
    dec = evidence["decision"]
    ph = evidence["post_hoc_diagnostics"]
    ref = evidence["x299_archived_ratios"]
    g = {arm: arms[arm]["field_ux_late_growth_rate_per_step"] for arm in arms}
    r2 = {arm: arms[arm]["field_ux_late_growth_r2"] for arm in arms}
    amp = {arm: arms[arm]["full_domain_ux_nyquist_max"] for arm in arms}
    lines: list[str] = []
    add = lines.append
    add("# X304 audit report -- boundary-factor audit of the SP1 period-2 boundary-pump claim")
    add("")
    add(
        "Executor reading of `X304_boundary_factor.json` (machine evidence). Every number below "
        "is injected from that file; the prose is the executor's interpretation and is "
        "**pending independent review** (the executor does not self-approve)."
    )
    add("")
    add("## 1. What was audited")
    add("")
    add(
        "SP1 ranks the period-2 (Nyquist) instability of the SUBOFF wall-model LES runner as a "
        "boundary-driven grid-scale mode and proposes two candidate lines in the far-field block "
        "(sponge faces miss `x-`; the non-equilibrium far-field BC is applied a second time after "
        "the sponge). X299 ran the field-level fp32/fp64 control but did not adjudicate the "
        "boundary claim, and the second candidate line had never been run. X304 runs the "
        f"predeclared five-arm fp64 factorial (prereg created {evidence['prereg']['created_at']}, "
        "before any arm)."
    )
    add("")
    add("## 2. Machine verdict and what fired")
    add("")
    add(f"- predeclared verdict: **{dec['verdict']}**")
    for reason in dec["reasons"]:
        add(f"- {reason}")
    add(
        "- clause detail (the rule is a disjunction, so it fired on the growth-rate clause "
        f"only): P1 {json.dumps(dec['suppression_clauses']['P1'])}, "
        f"P2 {json.dumps(dec['suppression_clauses']['P2'])}"
    )
    add(
        f"- baseline reproduction against the archived X299 arm B: g ratio "
        f"{_fmt(dec['reproduction']['g_ratio_P0_over_X299_B'], 6)}, amplitude ratio "
        f"{_fmt(dec['reproduction']['amp_ratio_P0_over_X299_B'], 6)} (harness comparison valid)"
    )
    add(
        f"- archived X299 sponge invariance (arms C/B): g ratio {_fmt(ref['g_ratio_X299_C_over_B'])}, "
        f"amplitude ratio {_fmt(ref['amp_ratio_X299_C_over_B'])} -> "
        f"{_fmt(ref['sponge_invariance_in_archived_evidence'])}"
    )
    add("")
    add("## 3. What the evidence supports")
    add("")
    add(
        f"1. **The far-field block is a late-time amplifier in the hull arms.** The production "
        f"configuration P0 regrows in the last two 40-step blocks "
        f"(late-window rate {_fmt(g['P0'])}/step, r2 {_fmt(r2['P0'], 3)}); removing the post-sponge "
        f"far-field application (P1) turns this into a clean decay "
        f"({_fmt(g['P1'])}/step, r2 {_fmt(r2['P1'], 3)}) and adding the inlet sponge on top (P2) "
        f"decays faster ({_fmt(g['P2'])}/step, r2 {_fmt(r2['P2'], 3)}). The last-block peak Nyquist "
        f"amplitude is {_fmt(ph['last_block_mode_max_ratio_over_P0'].get('P1'))} (P1) and "
        f"{_fmt(ph['last_block_mode_max_ratio_over_P0'].get('P2'))} (P2) of the P0 value."
    )
    add(
        f"2. **The block is not the pump of the mode over the bulk of the run.** P1 and P0 agree to "
        f"{_fmt(100.0 * (ph['max_rel_diff_blocks_1_to_8_vs_P0'].get('P1') or 0.0), 3)}% over the "
        f"first eight blocks and first differ by more than 1% in block "
        f"{ph['first_block_with_rel_diff_above_1pct_vs_P0'].get('P1')}; the run-averaged coherent "
        f"Nyquist map maximum is unchanged "
        f"({_fmt(dec['ratios']['amp_ratio_P1_over_P0'], 5)} for P1, "
        f"{_fmt(dec['ratios']['amp_ratio_P2_over_P0'], 5)} for P2)."
    )
    add(
        f"3. **The inlet sponge acts immediately but weakly.** P2 differs from P0 from block "
        f"{ph['first_block_with_rel_diff_above_1pct_vs_P0'].get('P2')} and is up to "
        f"{_fmt(100.0 * (ph['max_rel_diff_blocks_1_to_8_vs_P0'].get('P2') or 0.0), 3)}% lower over "
        "the first eight blocks."
    )
    add(
        f"4. **The hull-free channel does not remove the mode.** P3 saturates at a last-block rms "
        f"of {_fmt(ph['last_block_mode_rms'].get('P3'))} "
        f"({_fmt(ph['last_block_mode_rms_ratio_over_P0'].get('P3'))}x the hull baseline) and the two "
        f"candidate lines together (P4) give {_fmt(ph['last_block_mode_rms'].get('P4'))} "
        f"({_fmt(ph['last_block_mode_rms_ratio_over_P0'].get('P4'))}x). See the confound in section 5."
    )
    add("")
    det = evidence.get("rerun_determinism")
    if det:
        add(
            f"- re-execution determinism (arms re-run under the final lane label): all identical = "
            f"{_fmt(det['all_identical'])}; per arm "
            + json.dumps(
                {
                    arm: {
                        "series_identical": entry.get("series_identical"),
                        "analysis_identical": entry.get("analysis_identical"),
                    }
                    for arm, entry in det["arms"].items()
                },
                ensure_ascii=False,
            )
        )
    add("")
    add("## 4. Reading for the SP1 mechanism ranking and the D1 stability gate")
    add("")
    add(
        "- The two SP1 candidate lines are a *late-time amplifier* fix, not a cure: at fp64 they "
        "change the sign of the late-window growth in the hull arms and lower the last-block peak "
        "amplitude by an order of magnitude, but they leave the first ~360 steps statistically "
        "identical and they do not reduce the mode in the hull-free channel."
    )
    add(
        "- The residual pump is interior (collision kernel at the clamped tau_eff, wall-model "
        "forcing or the startup transient); X299/X302's tau_eff floor 0.5001 (delta_eff = 1e-4) is "
        "the prime suspect, not the far-field block."
    )
    add(
        "- Consequence for D1 (for the coordinator, not a change of any registered standard): the "
        "stability gate must not be judged on the boundary fix alone; a 600-step micro run cannot "
        "show whether the P0 regrowth would continue past step 600."
    )
    add("")
    add("## 5. Limits, confounds and what was not done")
    add("")
    add(
        f"- 600 steps = {_fmt(arms['P0']['steps_completed'] / 692.8203230275508, 3)} flow-through; "
        "every arm is non-stationary, no C_T is reported and no reference value is used "
        "(stationarity triple: not applicable / non-stationary)."
    )
    add(
        "- L=20 (about 2.3 cells per hull diameter): the mode amplitude is resolution dependent and "
        "nothing here is extrapolated to L=60 or L=90."
    )
    add(
        "- The predeclared amplitude metric is the maximum of the run-averaged coherent Nyquist map, "
        "which is dominated by the early high-amplitude phase; that is why the predeclared amplitude "
        "clause did not fire while the post-hoc time-resolved diagnostic shows a large last-block "
        "reduction. This is a defect of the predeclared rule (a disjunction over a transient-sensitive "
        "growth rate and a time-averaged amplitude), recorded here rather than silently repaired."
    )
    add(
        "- The channel arms are confounded: the harness channel mask puts two-cell walls at y=2..4, "
        "inside the y- sponge layer (width 8), so the channel arms mix the geometry factor with a "
        "sponge/wall overlap that the hull arms do not have. The channel comparison is therefore "
        "indicative only."
    )
    add("- fp64 only; the fp32 arms are X299's.")
    add(
        "- The single-far-field variant is an in-memory one-line source patch; the checked-in runner "
        "is untouched and the patch is emitted as a minimal fix proposal for the coordinator."
    )
    add("")
    add("## 6. Files")
    add("")
    add("- `tools/suboff_accuracy/x304_boundary_factor.py` (harness, metrics, decision, check)")
    add("- `tools/suboff_accuracy/x304_test_boundary_factor.py` (pytest suite)")
    add("- `docs/suboff_accuracy/X304_arm_P0.json` .. `X304_arm_P4.json` (raw arms)")
    add("- `docs/suboff_accuracy/X304_boundary_factor.json` / `.md` (machine evidence)")
    add("- `docs/suboff_accuracy/X304_prereg.json` (sanitized copy of the blind prediction)")
    add("")
    return "\n".join(lines)


def _compare_values(a: Any, b: Any, path: str, tol: float = 1e-12) -> list[str]:
    problems: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            problems.append(f"{path}: key mismatch {sorted(set(a) ^ set(b))}")
            return problems
        for key in a:
            problems.extend(_compare_values(a[key], b[key], f"{path}/{key}", tol))
        return problems
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f"{path}: length {len(a)} != {len(b)}")
            return problems
        for i, (x, y) in enumerate(zip(a, b)):
            problems.extend(_compare_values(x, y, f"{path}[{i}]", tol))
        return problems
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            problems.append(f"{path}: {a!r} != {b!r}")
        return problems
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a != b and not (abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))):
            problems.append(f"{path}: {a!r} != {b!r}")
        return problems
    if a != b:
        problems.append(f"{path}: {a!r} != {b!r}")
    return problems


def check(
    evidence_path: str | Path,
    arm_paths: dict[str, str],
    reference_paths: dict[str, str],
    previous_dir: str | None = None,
) -> list[str]:
    """Recompute the comparison from the stored arms and fail closed on any mismatch."""
    stored = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    arms = {arm: load_arm(path) for arm, path in arm_paths.items()}
    reference = {key: load_arm(path) for key, path in reference_paths.items()}
    recomputed = build_comparison(arms, reference, arm_paths, previous_dir)
    problems: list[str] = []
    keys = [
        "arms",
        "x299_archived_reference",
        "x299_archived_ratios",
        "decision",
        "arm_specs",
        "post_hoc_diagnostics",
    ]
    if previous_dir:
        keys.append("rerun_determinism")
    for key in keys:
        problems.extend(_compare_values(stored.get(key), recomputed.get(key), key))
    src = runner_path().read_text(encoding="utf-8")
    if stored.get("patch", {}).get("runner_source_sha256") != _sha256(src):
        problems.append("runner source changed since the evidence was produced")
    for arm, payload in arms.items():
        variant = payload.get("x304", {})
        if variant.get("runner_source_sha256") != _sha256(src):
            problems.append(f"{arm}: arm was produced from a different runner source")
        expected = variant.get("farfield_applications_expected_per_step")
        measured = variant.get("farfield_applications_per_step")
        if expected is None or measured is None or abs(float(measured) - float(expected)) > 0.02:
            problems.append(f"{arm}: far-field applications per step {measured} != expected {expected}")
    return problems


def ledger_rows(arm_paths: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in ARM_ORDER:
        if arm not in arm_paths:
            continue
        payload = load_arm(arm_paths[arm])
        cfg = payload["configuration"]
        run = payload["run"]
        variant = payload.get("x304", {})
        spec = ARMS[arm]
        row = {
            "lane": LANE,
            "run_id": f"X304_{arm}_L20_fp64",
            "source_path": "tools/suboff_accuracy/x304_boundary_factor.py",
            "hull_cells_L": cfg["L"],
            "cells_total": cfg["cells_total"],
            "levels": 1,
            "Re": cfg["re"],
            "Ma": cfg["ma"],
            "collision": cfg["collision_kernel"],
            "wall_treatment": f"{cfg['wall_law']}+{cfg['wall_mode']}+{cfg['solid_handling']}",
            "domain_Lf": 2.0,
            "viscosity_floor": None,
            "steps": run["steps_completed"],
            "flow_through": cfg["steps_requested"] / cfg["flow_through_steps"],
            "C_T": None,
            "C_T_ref": None,
            "rel_err": None,
            "stationary": False,
            "ci95_pct": None,
            "batch": None,
            "hardware": "container-cpu",
            "procs": cfg["threads"],
            "s_per_step": run["s_per_step"],
            "wall_s": run["wall_s"],
            "job_id": None,
            "prereg_before_run": True,
            "date": payload.get("generated_utc"),
            "note": (
                f"X304 boundary-factor arm {arm}: geometry={spec['geometry']}, "
                f"inlet_sponge={spec['inlet_sponge']}, single_outer={spec['single_outer']}, "
                f"farfield_applications_per_step={variant.get('farfield_applications_per_step')}, "
                "fp64; field-mode diagnostic only, no C_T claim, non-stationary"
            ),
        }
        rows.append({key: row.get(key) for key in LEDGER_KEYS})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--arm", choices=sorted(ARMS))
    parser.add_argument("--out")
    parser.add_argument("--steps", type=int, default=REQUIRED_STEPS)
    parser.add_argument("--budget-s", type=float, default=105.0)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--diff", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--previous-dir")
    parser.add_argument("--report-md", default=str(ROOT / "docs/suboff_accuracy/X304_audit_report.md"))
    parser.add_argument("--ledger", action="store_true")
    parser.add_argument("--ledger-path")
    parser.add_argument("--arm-dir", default=str(ROOT / DEFAULT_ARM_DIR))
    parser.add_argument("--evidence-json", default=str(ROOT / EVIDENCE_JSON))
    parser.add_argument("--evidence-md", default=str(ROOT / EVIDENCE_MD))
    args = parser.parse_args(argv)

    arm_paths = {arm: str(Path(args.arm_dir) / f"X304_arm_{arm}.json") for arm in ARM_ORDER}
    reference_paths = {key: str(ROOT / rel) for key, rel in X299_REFERENCE_ARMS.items()}

    if args.diff:
        _, _, diff = patched_source()
        print("\n".join(diff))
        return 0
    if args.run:
        if not args.arm or not args.out:
            parser.error("--run requires --arm and --out")
        payload = run_arm(
            args.arm,
            args.out,
            steps=args.steps,
            budget_s=args.budget_s,
            threads=args.threads,
        )
        m = payload["x304"]["metrics"]
        print(
            json.dumps(
                {
                    "arm": args.arm,
                    "steps": m["steps_completed"],
                    "rc": m["rc"],
                    "s_per_step": m["s_per_step"],
                    "field_ux_g": m["field_ux_late_growth_rate_per_step"],
                    "nyquist_max": m["full_domain_ux_nyquist_max"],
                    "farfield_per_step": payload["x304"]["farfield_applications_per_step"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.compare:
        missing = [arm for arm in ARM_ORDER if not Path(arm_paths[arm]).exists()]
        if missing:
            print(f"missing arm JSONs: {missing}")
            return 2
        arms = {arm: load_arm(path) for arm, path in arm_paths.items()}
        reference = {key: load_arm(path) for key, path in reference_paths.items()}
        evidence = build_comparison(arms, reference, arm_paths, args.previous_dir)
        Path(args.evidence_json).write_text(
            json.dumps(evidence, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        Path(args.evidence_md).write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps(evidence["decision"], ensure_ascii=False))
        return 0
    if args.report:
        evidence = json.loads(Path(args.evidence_json).read_text(encoding="utf-8"))
        Path(args.report_md).write_text(render_report(evidence), encoding="utf-8")
        print(f"wrote {args.report_md}")
        return 0
    if args.check:
        problems = check(args.evidence_json, arm_paths, reference_paths, args.previous_dir)
        if problems:
            print("CHECK FAILED")
            for problem in problems[:40]:
                print(" -", problem)
            return 1
        print("CHECK OK")
        return 0
    if args.ledger:
        if not args.ledger_path:
            parser.error("--ledger requires --ledger-path")
        rows = ledger_rows(arm_paths)
        with open(args.ledger_path, "a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"appended {len(rows)} ledger rows")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
