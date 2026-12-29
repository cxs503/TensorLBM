# [锚点=LBM-SUBOFF-BENCH] suboff-acc H2: wall treatment and viscosity-floor sensitivity at Re=1.2e7 - resolve the 19x Ct swing (nu_floor x resolution x wall-model ladder with stationarity tests) and identify the mechanism

# H2 — wall treatment and viscosity-floor sensitivity at Re=1.2e7

Status: **pending independent review**.

## 1. Case and frozen reference

Object: DARPA SUBOFF bare hull AFF-1, physical length 4.356 m. The frozen anchor is Re_L=1.1647e7 with C_T_exp=0.003142; this lane runs at Re=1.2e7 as specified. Only total-force C_T is used for acceptance. Pressure/friction decomposition is diagnostic only.

## 2. Method

The classic two-layer wall model uses a Reichardt profile, mixing-length eddy viscosity, and slip bounce-back. The control arm disables slip and eddy viscosity (pure bounce-back). L=60 uses P=16; the resolution test uses L=120, P=16. Every point is warmed for at least two L/u flow-throughs and sampled for at least 20% of total steps. Stationarity requires split-half difference <=2%, trend <=1%, Student-t CI95 <=1%, and at least eight one-flow-through blocks.

Execution mode: shared/non-exclusive; timings are not exclusive-node measurements.

Near-wall diagnostics are reconstructed from the final population field: first-layer y+ quantiles, tangential shear-sign bins along the hull, and three near-wall profiles compared with Reichardt and log laws. These profiles are snapshot diagnostics, not time-averaged validation.

## 3. Results

| Run | L | nu_floor | Wall | C_T | rel. err. | Stationary | Warmup / flow | Window / flow | Split % | Trend % | CI95 % | Blocks | Batch | Wall s |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|

### Archived evidence reanalysis (pre-run)

| Archived run | L | nu_floor | C_T | Stationary | CI95 % | Trend % | Complete | Note |
|---|---:|---:|---:|---|---:|---:|---|---|
| wm60_re12e6 | 60 | 0.001 | 0.01082 | yes | 0.02413 | 0.04525 | yes | Archived evidence reanalysis only; not a new production run. |
| wm60_re12e6_nf5 | 60 | 0.0005 | 0.2014 | no | 5.197 | 22.2 | yes | Archived evidence reanalysis only; not a new production run. |
| wm120_re12e6_archived_partial | 120 | 0.001 | -0.02387 | no | 18.48 | 21.04 | no | Incomplete archived run; invalid as a C_T value, retained only as nonstationarity evidence. |

### Archived force-closure audit

| Record | nu_floor | Tail C_T | ME C_T | Tangential ME | Normal ME | Wall-law friction | Wall-law sum | y+ mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| archived_nf1 | 0.001 | 0.01083 | 0.01082 | 0.2191 | -0.2083 | 0.01491 | -0.1934 | 4321 |
| archived_nf5 | 0.0005 | 0.2094 | 0.2094 | 0.4187 | -0.2094 | 0.01496 | -0.1944 | 4331 |

The total C_T changes by about 18.6x while the momentum-exchange tangential force changes only about 1.88x and the normal force is nearly invariant (ratio 1.006). The tangential-force increase (0.39261) slightly exceeds the total-force increase (0.38988) because the normal force offsets 0.00271. Thus the 19x relative swing is a near-cancellation sensitivity of total force, not a 19x change in tangential force. Wall-law friction and y+ remain nearly invariant, and the wall-law sum is negative in both records, so the wall-law stress is diagnostic only and does not close the reported total force. The 5e-4 record is non-stationary under the frozen protocol and cannot by itself establish the mechanism.

Code-path facts:
- The wall-model module docstring states that the two-viscosity wall_model_slip path applies the wall law and also lets bounce-back act with the bulk viscosity; it reports measured friction about 2.5 times the ITTC line, matching a double-transmission ratio.
- The slip coefficient is a = tau_w*y1/nu1. Lowering nu_floor lowers nu1, increases a, reduces slip velocity, and changes the momentum-exchange wall force while the Reichardt tau_w and physical-nu y+ remain nearly unchanged.
- The executor reports total force from momentum exchange and reports wall-law friction as a separate diagnostic; the archived wall-law sum is negative and does not close the positive total force.

### Comparisons

- Wall-model C_T ratio (5e-4 / 2e-3): —.
- Wall-model C_T ratio (5e-4 / 1e-3): —.
- Pure-bounce-back C_T ratio (5e-4 / 1e-3): —.
- L=120 / L=60 shift at 5e-4: —%.
- 3x-window / standard-window drift at 5e-4: —%.
- y+ mean change (5e-4 vs 1e-3): —%.
- Momentum-exchange tangential-force ratio (5e-4 vs 1e-3): —.

## 4. Near-wall diagnostics

| Run | y+ mean | y+ p50 | y+ p95 | Negative shear fraction | Shear sign changes |
|---|---:|---:|---:|---:|---:|

## 5. Mechanism disposition

Predeclared disposition: **inconclusive**.

- (a) resolution/grid-viscosity evidence: False.
- (b) statistical-nonstationarity evidence: False.
- (c) wall-model/force-closure signature: False.

A non-stationary C_T is reported as `未定常` in the verdict and is not used as a clean mechanism value. Mixed evidence is not resolved by vote.

## 6. Provisional viscosity-floor lower bound

{
  "status": "withheld",
  "stable_l60_nu_floor": [],
  "unstable_l60_nu_floor": []
}

The bound is empirical and uses one Reynolds number. It is not a general design rule until the independent resolution point and additional Re values confirm it.

## 7. Figures

- H2_fig_archived_window.png: Archived L=60 endpoint C_T histories. The 5e-4 arm has a large drift and fails the frozen stationarity test.
- H2_fig_archived_force_closure.png: Archived force-closure diagnostic. Total C_T changes by about 18.6x while tangential momentum-exchange force changes only about 1.88x and normal force is nearly invariant; the total is a near-cancellation of large terms.

## 8. Error judgment and limitations

The frozen reference is C_T_exp=0.003142. Every simulated value is compared with this reference in the table. The answer to whether the key C_T error is below 3% is **no** unless a row explicitly shows otherwise; this lane's purpose is mechanism isolation, not an accuracy pass.

Limitations: voxel staircase geometry; one Reynolds number; final-field profiles are snapshots; the pure-bounce-back and wall-model arms share the same voxel geometry; no pressure/friction decomposition is used as a gate; independent review is pending.

## 9. Execution status and review limitation

Production runs were blocked by the account/queue allocation limit and the lane closed at 2026-12-29T17:22:19Z after more than two hours without a schedulable job. No new solver step returned. The last pending endpoint was canceled before closure. The two endpoint jobs were submitted first; later jobs were withheld to avoid adding to the blocked queue. The archived evidence is sufficient to falsify the claim that both 19x endpoints are stationary, but it is not sufficient to select a unique mechanism. Independent review remains pending.

See `H2_execution_status.md`, `H2_run_manifest.json`, and `H2_review.md` for the resource ledger and executor self-review.

## 10. Reproduction

```bash
python tools/suboff_accuracy/h2_run_case.py --run-id <id> --out-dir results/<id> \
  --L 60 --P 16 --threads 35 --nu-floor 5e-4 --wall-treatment wall_model \
  --warm 2000 --steps 40000 --log-every 500
python tools/suboff_accuracy/h2_analyze.py --fx results/<id>/fx.txt \
  --summary results/<id>/summary.json --warm 2000 --out results/<id>/analysis.json
```

The exact checkpoint/restart tools are provided for longer studies, but the reported production runs use the unmodified executor through `h2_run_case.py`.
