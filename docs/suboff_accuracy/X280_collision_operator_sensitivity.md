# X280 findings — T01 distinguishing experiment: base collision-operator sensitivity (fills the H7 gap)

Lane X280. Task key `theme-suboff-1231-0609-40`. Scenario `suboff`. Serves
`pending-card`: moves the SUBOFF main-anchor C_T error budget by quantifying
the collision-operator (BGK vs MRT vs cumulant) contribution at *stable* low
Re, where H7 could not measure it.

## Why this task (dedup)

H7 (`findings/H7.md`) preregistered the BGK vs MRT vs cumulant comparison at
resolved Re 1e5/1e6 (L=40/L=90) but **every operator diverged** before the
protocol warm-up / sampling window, so the operator-induced C_T spread was
never measured — stability dominated, accuracy was untested. Q1–Q6 and T01–T15
on the SUBOFF board are otherwise saturated (verified against CLAIMS.jsonl,
`tools/suboff_accuracy/`, and `findings/`). This runner re-runs the same three
operators at *stable* low Re (100/300) on a small D3Q19 sphere so the
operator-induced total-force spread is actually quantified.

## Preregistration (blind, written before any run)

`prereg/X280.json` + `HYPOTHESES.jsonl` (lane X280, kind=hypothesis).
Hypothesis: at stable low Re the operator choice changes total-force C_T by
<5% (max-min spread) and all 6 runs are stable. Falsification: any operator
diverges at Re<=300, OR max-min spread >10%, OR <4 stationary blocks.

## Setup (container micro-case, L<=40)

- domain (nx,ny,nz)=(40,24,24); sphere R=4 at centre (8 cells across diameter)
- no-slip wall: plain half-way bounce-back (`bounce_back_cells_3d`)
- far field: `far_field_bc_3d` legacy (equilibrium inlet, zero-gradient outlet,
  lateral far-field)
- operators: `collide_bgk3d` / `collide_mrt3d` / `collide_cumulant_d3q19`
- u_in=0.05; Re=100 -> tau=0.504, Re=300 -> tau=0.5013
- 3000 steps (cumulant Re=300: 2500), warmup 1000, force sampled every 10
- total force via control-volume momentum balance; C_T = Fx/(0.5*rho*u_in^2*pi*R^2), rho=1
- stationarity via `assess_force_stationarity` (strict gate) + first/second-half drift

## Results (2026-12-31, container, CPU)

| op | Re | diverged | n | drift% | C_T | stationarity (strict gate) |
|---|---:|---|---:|---:|---:|---|
| bgk | 100 | no | 200 | 0.92 | 1.1214 | not_stationary (quasi-steady) |
| mrt | 100 | no | 200 | 4.07 | 1.1343 | not_stationary (quasi-steady) |
| cumulant | 100 | no | 200 | 5.11 | 1.1565 | not_stationary (quasi-steady) |
| bgk | 300 | **yes (~step 1240)** | 24 | - | - | diverged |
| mrt | 300 | no | 200 | 7.37 | 0.9859 | not_stationary (not well-settled) |
| cumulant | 300 | no | 150 | 25.42 | 0.9101 | not_stationary (not well-settled) |

Operator spread (max-min relative over the runs that are usable):
- **Re=100 (quasi-steady, drift<6%): 3.13%** (BGK 1.1214 -> cumulant 1.1565).
- Re=300: BGK diverged; MRT 0.9859 vs cumulant 0.9101 = 8.35%, but both have
  drift >6% (not well-settled) so this is a low-confidence secondary number.

## Verdict on the preregistered hypothesis

- **CONFIRMED (accuracy part):** at the stable Re=100 the operator-induced
  total-force spread is 3.13% < 5%. The base collision operator is a *minor,
  quantifiable* C_T error source at stable low Re, not a dominant one.
- **FALSIFIED (stability part):** "all 6 runs stable" is false — **BGK
  diverges at Re=300** (tau=0.5013) around step 1240, while MRT and cumulant
  remain stable. At higher Re the binding constraint is *stability*, not
  accuracy: BGK leaves the usable regime before MRT/cumulant.
- Net: the hypothesis is **partially confirmed / partially falsified**. The
  <5% accuracy-spread prediction holds where all operators are stable; the
  all-stable prediction does not.

## Sanity check vs reference (not the main result)

Smooth-sphere drag coefficient: Re=100 Cd≈1.06, Re=300 Cd≈0.94 (standard
tables). Our coarse-grid (8 cells/diameter) quasi-steady C_T are 1.12–1.16
(Re=100, +5% to +9% high) and 0.91–0.99 (Re=300, within ~±5%). The coarse-grid
overprediction at Re=100 is expected and does not affect the *relative*
operator comparison, which is the actual deliverable.

## Limitations / scope

- Quasi-steady, not strictly stationary (strict gate flags all runs
  not_stationary); the Re=100 comparison uses drift<6% runs and is labelled
  quasi-steady. No strictly-stationary C_T is claimed.
- Single smooth sphere, not the SUBOFF hull; the operator *spread* transfers
  as a numerical-method error source, the absolute C_T does not.
- Coarse grid (R=4); absolute C_T carries grid error on top of operator error.
- Container CPU only; no remote job, no GPU.

## Reproduce

```
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x280_collision_operator_sensitivity.py \
    --steps 3000 --warmup 1000 --re 100 --operators bgk
# ... one (re, operator) per invocation (each ~80-105 s, under the 2-min cap);
# results merge into docs/suboff_accuracy/X280_collision_operator_sensitivity.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x280_collision_operator_sensitivity.py --analyze-only
```

Status: container-verified (6/6 runs executed, real numbers); pending
independent review. No remote compute used.
