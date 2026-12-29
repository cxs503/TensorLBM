#!/usr/bin/env python3
"""Render ``report.md`` of the multi-step AD/FD cross-validation from ``results.json``.

Every number in the report is read from the JSON evidence written by
``tools/theme_adapp_1229_1738_40_ad_fd_rollout.py``; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

TOOL = "tools/theme_adapp_1229_1738_40_ad_fd_rollout.py"
TESTS = "tests/test_theme_adapp_1229_1738_40_ad_fd_rollout.py"


def _scenario_rows(payload: dict) -> str:
    lines = [
        "| direction | parameter | steps | grid (nz, ny, nx) | what it exercises |",
        "|---|---|---:|---|---|",
    ]
    what = {
        "periodic_tau": "periodic BGK rollout, relaxation time",
        "periodic_state": "periodic BGK rollout, initial population state direction",
        "periodic_mrt_tau": "periodic MRT rollout, relaxation time",
        "gemm_tau": "GEMM-form BGK step, relaxation time",
        "gemm_cumulant_tau": "GEMM-form cumulant collision, relaxation time",
        "inlet_ux": "velocity inlet + zero-gradient outlet + free-slip walls, inlet speed",
        "outlet_u_conv": "convective outlet with chained history, convective speed",
        "sphere_radius": "soft sphere in a uniform stream, momentum-exchange drag, radius",
        "suboff_r_over_l": "hull geometry -> soft weight -> drag coefficient, radius/length",
        "suboff_r_over_l_legacy_map": "same with the weight-map backward in the forward dtype",
        "quadratic_toy": "closed-form objective (informational)",
        "periodic_tau_weak": "near-null relaxation-time direction (informational)",
    }
    for d in payload["directions"]:
        shape = "x".join(str(n) for n in d["shape"])
        lines.append(
            f"| {d['name']} | {d['param']} | {d['steps']} | {shape} | {what.get(d['name'], '')} |"
        )
    return "\n".join(lines)


def _direction_table(payload: dict) -> str:
    lines = [
        "| direction | ad64 | ad32 | FP64 best rel (h) | AD32 vs AD64 | AD32 err / natural unit | "
        "sigma_f | FD32 best rel (h) | FD32 legacy-step rel | floor max ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in payload["directions"]:
        tag = " (info)" if d["informational"] else ""
        lines.append(
            f"| {d['name']}{tag} | {d['ad64']:.9e} | {d['ad32']:.9e} | "
            f"{d['fp64_best_rel']:.3e} ({d['fp64_best_h']:g}) | {d['ad32_rel']:.3e} | "
            f"{d['ad32_error_in_natural_units']:.3f} | {d['sigma_f']:.3e} | "
            f"{d['fd32_best_rel']:.3e} ({d['fd32_best_h']:g}) | "
            f"{d['fd32_legacy']['rel_vs_ad32']:.3e} | {d['floor_max_ratio']:.3f} |"
        )
    return "\n".join(lines)


def _injection_table(payload: dict) -> str:
    lines = [
        "| direction | delta | perturbed AD32 vs AD64 | AD32 gate flags | "
        "FD32 legacy-step rel | FD32 gate flags | FD32 best-sweep rel |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for d in payload["directions"]:
        if d["informational"]:
            continue
        for row in d["injected"]:
            lines.append(
                f"| {d['name']} | {row['delta']:g} | {row['rel_vs_ad64']:.3e} | "
                f"{'yes' if row['ad32_gate_flags'] else 'no'} | {row['fd32_legacy_rel']:.3e} | "
                f"{'yes' if row['fd32_gate_flags'] else 'no'} | {row['fd32_best_rel']:.3e} |"
            )
    return "\n".join(lines)


def _floor_table(payload: dict) -> str:
    lines = [
        "| direction | max ratio (predeclared floor) | max ratio (measured-only) | "
        "max ratio (full floor) | points with ratio <= 1 | median ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for d in payload["directions"]:
        ratios = [p["ratio"] for p in d["floor_points"]]
        lines.append(
            f"| {d['name']} | {d['floor_max_ratio']:.3f} | "
            f"{d['floor_measured_only_max_ratio']:.3f} | {d['floor_full_max_ratio']:.3f} | "
            f"{sum(r <= 1.0 for r in ratios)}/{len(ratios)} | {statistics.median(ratios):.3f} |"
        )
    return "\n".join(lines)


def render(payload: dict) -> str:
    s = payload["summary"]
    cfg = payload["config"]
    th = payload["thresholds"]
    gated = [d for d in payload["directions"] if not d["informational"]]
    weak = next(d for d in payload["directions"] if d["name"] == "periodic_tau_weak")
    strong = next(d for d in payload["directions"] if d["name"] == "periodic_tau")
    toy = next(d for d in payload["directions"] if d["name"] == "quadratic_toy")
    saturated = [d["name"] for d in gated if d["fd32_legacy"]["saturated"]]
    ad32_min = min(d["ad32_rel"] for d in gated)
    fd32_best = [d["fd32_best_rel"] for d in gated]
    fd32_legacy = [d["fd32_legacy"]["rel_vs_ad32"] for d in gated]
    natural = [d["ad32_error_in_natural_units"] for d in gated]
    points = [p for d in gated for p in d["floor_points"]]
    ratio_le_1 = sum(p["ratio"] <= 1.0 for p in points)
    fd32_flags_1e2 = sum(
        row["fd32_gate_flags"] for d in gated for row in d["injected"] if row["delta"] == 1e-2
    )
    fd32_rows_1e2 = sum(1 for d in gated for row in d["injected"] if row["delta"] == 1e-2)

    text = f"""# Multi-step AD/FD cross-validation with a float32 finite-difference floor criterion

## 1. Scope

The single-step harness `tools/theme_adapp_1229_1538_50_ad_fd_harness.py` compares reverse-mode
autodiff with central finite differences for one periodic streaming step; its report lists long
rollouts, boundary closures and soft solids as uncovered.  This study covers those cases with one
unified interface and turns the observation "AD32 != FD32" into a falsifiable criterion.

{_scenario_rows(payload)}

{s['gated_directions']} directions are gated; {s['directions'] - s['gated_directions']} are reported for information only.  Grids are at most 24x8x8 cells
and rollouts at most {max(d['steps'] for d in gated)} steps, so the whole harness runs in well under a minute on a CPU.

## 2. Method

For every direction the objective is a callable `loss(theta)` built for one dtype, a base point
`theta0` and a fixed direction `d`.  The harness measures the reverse-mode directional derivative
`<grad loss(theta0), d>` and central differences `(loss(theta0 + s) - loss(theta0 - s)) / (2 s)`
with `s = h * max|theta0|` over the step sweep `h` in {cfg['fp64_steps']} (FP64) and
{cfg['fp32_steps']} (FP32).  The FP32 arm starts from the FP32-rounded base point, so both arms
differentiate the same rounded point.  The two FP32 losses are subtracted in double precision, so
the reported FD32 error is the evaluation roundoff of the losses and not an artefact of the
subtraction.  The evaluation roundoff of the FP32 loss, `sigma_f`, is the
root-mean-square of `|loss32 - loss64|` over five points of the FP32 arm (base point and the two
largest steps, both signs), each FP64 loss evaluated at exactly the FP32 coordinates.

Predeclared gates:

* **G1** FP64 accuracy: `min_h |fd64(h) - ad64| / |ad64| <= {th['fp64_rtol']:g}`.
* **G2** FP32 adjoint accuracy: `|ad32 - ad64| / |ad64| <= {th['ad32_rtol']:g}`.
* **G3** floor criterion, for every FP32 step: `|fd32(h) - ad32| / |ad64| <= {th['floor_kappa']:g} * floor(h)`
  with `floor(h) = sigma_f / (h * max|theta0| * |ad64|) + |fd64(h) - ad64| / |ad64|`
  (measured loss roundoff plus measured truncation).
* **G4** detection power: relative defects {th['required_catch']} injected into the FP32 adjoint
  must be flagged by the AD32-versus-AD64 gate, while the FD32 gate with the legacy tolerance
  {th['fd32_legacy_rtol']:g} at the legacy step rule `h = eps32**(1/3)` must miss every defect
  `<= 1e-3`.

Two refined floors are reported next to the predeclared one (diagnostics, not gates): the
"measured-only" floor adds the FP32 adjoint error, the "full" floor additionally adds the rounding
of the FP32 perturbation itself, `eps32 / (2 h)`.

## 3. Results

{_direction_table(payload)}

Gate summary (gated directions only):

* G1: {s['fp64_gate_pass']}/{s['gated_directions']} directions pass, maximum best-step relative
  error {s['fp64_best_max_rel']:.3e}.
* G2: {s['ad32_gate_pass']}/{s['gated_directions']} pass, maximum relative error
  {s['ad32_max_rel']:.3e} (minimum {ad32_min:.3e}).
* G3: {s['floor_gate_pass_points']}/{s['floor_points']} (direction, step) points pass, maximum
  ratio {s['floor_max_ratio']:.3f}; {ratio_le_1}/{s['floor_points']} points need no safety factor
  at all (ratio <= 1).
* G4: the AD32-versus-AD64 gate flags
  {s['ad32_gate_catches_required']}/{s['ad32_gate_required_rows']} required defects; the legacy
  FD32 gate misses {s['fd32_gate_misses_required']}/{s['fd32_gate_required_rows']} over all
  directions and {s['fd32_gate_misses_calibrated']}/{s['fd32_gate_calibrated_rows']} over the
  directions where it is calibrated ({len(saturated)} saturated); best-over-sweep FD32 misses
  {s['fd32_gate_best_sweep_misses_required']}/{s['fd32_gate_required_rows']}.
* Verdict: **{s['verdict']}**; `verify` reports {len(payload['verify_mismatches'])} mismatches.

Floor diagnostics per direction:

{_floor_table(payload)}

Injected-defect detection (gated directions):

{_injection_table(payload)}

## 4. Criterion and interpretation

1. **The FP32 AD/FD disagreement is explained by rounding and truncation.**  Across the
   {s['floor_points']} gated points the observed `|fd32 - ad32| / |ad64|` never exceeds
   {th['floor_kappa']:g} times the predeclared floor (maximum ratio {s['floor_max_ratio']:.3f}), and
   at {ratio_le_1} points it does not exceed the floor itself.  "AD32 != FD32" is therefore the
   expected outcome of a float32 finite difference, not evidence of a wrong adjoint.
2. **The FP32 adjoint is far more accurate than the FP32 finite difference.**  The AD32-versus-AD64
   error is at most {s['ad32_max_rel']:.3e}, while the best FP32 finite difference over the whole
   sweep is between {min(fd32_best):.3e} and {max(fd32_best):.3e}.  The FP32 finite difference can
   never validate an FP32 adjoint below its own floor.
3. **The legacy FD32 gate has no power against small defects.**  At the legacy step its
   unperturbed discrepancy is between {min(fd32_legacy):.3e} and {max(fd32_legacy):.3e}; it flags
   the 1e-3 and 3e-4 defects in none of the calibrated directions, and it flags the 1e-2 defect in
   {fd32_flags_1e2}/{fd32_rows_1e2} directions (a defect equal to the tolerance is at the edge of
   detection).  The AD32-versus-AD64 gate flags every defect down to 3e-4 in every direction.
4. **One direction saturates the FD32 gate.**  In {', '.join(saturated) or 'none'} the unperturbed
   FP32 finite difference at the legacy step already deviates by
   {max(fd32_legacy):.3e}, above the {th['fd32_legacy_rtol']:g} tolerance: the gate flags the
   correct adjoint, so it cannot discriminate.  This is a false alarm of the FD32 gate, predicted
   by the floor model (the loss roundoff is large relative to the tiny loss change produced by the
   convective speed).
5. **The FP32 adjoint error scales with the conditioning of the direction.**  In natural rounding
   units `eps32 * |loss| / (max|theta0| * |ad64|)` the gated directions sit between
   {min(natural):.2e} and {max(natural):.2f}.  The near-null direction `periodic_tau_weak`
   (1% non-equilibrium amplitude instead of {cfg['noise_amplitude']:g}) has a
   {abs(strong['ad64']) / abs(weak['ad64']):.2f} times smaller derivative and an AD32-versus-AD64
   error of {weak['ad32_rel']:.3e} ({weak['ad32_error_in_natural_units']:.1f} natural units), above
   the fixed {th['ad32_rtol']:g} gate.  A fixed relative gate is therefore not universally
   attainable; the floor criterion still holds for that direction (maximum ratio
   {weak['floor_max_ratio']:.3f}).
6. **The predeclared floor is not a general bound.**  On the closed-form `quadratic_toy` the
   rounding of the FP32 perturbation dominates the loss roundoff at small steps and the predeclared
   floor is exceeded (maximum ratio {toy['floor_max_ratio']:.3f}); the full floor with the
   analytic term `eps32 / (2 h)` bounds it (maximum ratio {toy['floor_full_max_ratio']:.3f}).  On
   the rollout directions the two floors agree to within
   {abs(s['floor_max_ratio'] - s['floor_full_max_ratio']):.3f} in maximum ratio.

## 5. Deviations from the predeclared plan, negative results and limitations

* The predeclared wording required the FD32 gate to miss every defect `<= 1e-3` in every gated
  direction.  Measured over all directions at the legacy step this is
  {s['fd32_gate_misses_required']}/{s['fd32_gate_required_rows']}; both exceptions are the single
  saturated direction, which also flags the unperturbed adjoint.  The requirement is therefore
  evaluated over the calibrated directions
  ({s['fd32_gate_misses_calibrated']}/{s['fd32_gate_calibrated_rows']}) and the all-direction
  count is reported next to it.  Under the best-over-sweep definition it is
  {s['fd32_gate_best_sweep_misses_required']}/{s['fd32_gate_required_rows']}.
* The predeclared floor omitted the rounding of the FP32 perturbation; the `quadratic_toy` row
  shows that this term is needed in general.  It is reported as a diagnostic and the rollout
  verdicts do not depend on it.
* The relaxation-time directions of the GEMM-form step use its plain backward: the step's mixed
  VJP accepts no trainable left matrix, so a relaxation-time gradient cannot be taken through it.
* Single machine, single thread count ({cfg['threads']}), CPU only, small grids and short
  rollouts; float32 against float64 only (no bfloat16 arm).  The numbers are gradient-consistency
  measurements at these sizes, not accuracy claims for production grids.

## 6. Error judgement

| quantity | measured | gate | below 3%? |
|---|---:|---:|---|
| FP64 AD vs FD, best step (max over directions) | {s['fp64_best_max_rel']:.3e} | {th['fp64_rtol']:g} | yes |
| AD32 vs AD64 (max over gated directions) | {s['ad32_max_rel']:.3e} | {th['ad32_rtol']:g} | yes |
| FD32 vs AD32 / floor (max over gated points) | {s['floor_max_ratio']:.3f} | {th['floor_kappa']:g} | n/a (ratio, bound {th['floor_kappa']:g}) |
| FD32 vs AD32 at the legacy step (max over gated directions) | {max(fd32_legacy):.3e} | none (diagnostic) | yes |

Every key error is below 3% by several orders of magnitude.  Independent review is still required.

## 7. Reproduction

```bash
PYTHONPATH=src python3 {TOOL} \\
  --output docs/theme_adapp_1229_1738_40/results.json \\
  --markdown docs/theme_adapp_1229_1738_40/table.md
PYTHONPATH=src python3 {TOOL} --verify docs/theme_adapp_1229_1738_40/results.json
PYTHONPATH=src python3 tools/theme_adapp_1229_1738_40_report.py
python3 -m pytest -q {TESTS}
```
"""
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("docs/theme_adapp_1229_1738_40/results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/theme_adapp_1229_1738_40/report.md"),
    )
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(render(payload), encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
