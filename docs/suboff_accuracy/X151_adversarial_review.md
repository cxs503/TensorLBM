# X151 adversarial review — inlet turbulence sensitivity evidence

## Review identity and independence

- Reviewed artifact: `docs/suboff_accuracy/X151_inlet_turbulence_sensitivity.json` and its Markdown rendering.
- Source commit for the ten solver runs: `05cacc4f21ee5e727bdafb49a7a566526e2a65c3`.
- Review type: executor self-challenge against the preregistered contract. This is **not** an independent reviewer; independent model review remains `not_run`.
- Scope: operator contract, run provenance, force normalization, stationarity labeling, comparison arithmetic, phase-control interpretation, and claim boundaries.

## Severity-ranked findings

### F1 — High severity, confirmed: intensity-dominance hypothesis is falsified by the phase control

The two TI=5% realizations have the same RMS target but opposite temporal phase. Their tail C_T difference is 34.798454% at L=20 and 71.845157% at L=30, both above the frozen 2% phase threshold. At L=30 the signed differences relative to TI=0 have opposite signs (+17.048387% and -16.596782%). Therefore the evidence supports **phase-sensitive transient sensitivity**, not a transferable turbulence-intensity drag bias.

- Reproduction: `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x151_inlet_turbulence_sensitivity.py --check`.
- Blocking scope: any claim that TI=5% increases or decreases steady SUBOFF drag, or any use of these numbers in the main-anchor error budget.
- Remediation: retain as a negative/discriminating result; require phase ensembles and multi-FTT runs before estimating a mean intensity effect.

### F2 — Medium severity, confirmed: the inflow is a controlled synthetic perturbation, not calibrated turbulence

The field is a finite sine-mode construction with wall-compatible zero normal velocity and exact RMS normalization. It has no experimental spectrum, integral length scale, dissipation rate, or tank-turbulence calibration. The result isolates sensitivity to this operator family only.

- Blocking scope: quantitative transfer to the Liu & Huang tank inflow or to a main-anchor uncertainty term.
- Remediation: add spectrum/decay measurements and a calibrated inflow model in a separate lane.

### F3 — Medium severity, confirmed: all force histories are non-stationary

The longest run completes 80 steps versus domain flow-through times of 666.666667 and 1000 steps. Every record is labeled `未定常`; CI95 is `n/a` because there are fewer than eight complete FTT blocks. Tail differences can grow (maximum decay ratio 1.655567) and cannot be interpreted as steady convergence.

- Blocking scope: steady C_T, grid convergence, and main-anchor accuracy claims.
- Remediation: none within this micro task; longer confirmation runs are required.

### F4 — Low severity, limitation: divergence is analytic by construction

The recorded divergence residual is the analytic modal residual, which is zero by construction. An independent discrete-gradient or spectral divergence metric was not part of the acceptance gate. The wall-normal and RMS contracts are independently asserted in tests, but the divergence claim should not be overstated as a discrete Navier–Stokes residual test.

- Remediation: add a discrete spectral divergence check in a follow-up if this operator is reused.

### F5 — Low severity, resolved: lane collision

X149 was concurrently claimed by other seats. The experiment was migrated to X151 before evidence publication; the preregistration contains an append-only lane-rename update and all repository artifacts use X151.

## Checks performed

- `pytest -q tools/suboff_accuracy/x151_test_inlet_turbulence_sensitivity.py`: 42 passed, 0 failed, 0 skipped.
- `--selftest`: 3/3 non-production operators active; 4/4 contracts pass.
- `--check`: PASS with adjudication `TRANSIENT_OR_PHASE_SENSITIVE_MICRO`.
- Baseline repeats: 2/2 bitwise identical.
- Evidence mutation tests: schema, C_T hash, stationarity label, profile contract, repeat claim, comparison, and prereg hash mutations are rejected.

## Checks not run

- Independent reviewer reproduction: `not_run`.
- Remote or GPU computation: `not_run` (not needed for the declared micro scope).
- Multi-FTT stationarity, grid convergence, calibrated turbulence spectra, and main-anchor comparison: `not_run`.

## Overstated claims found

- “Turbulence intensity changes drag” is too strong. The defensible claim is: “the controlled inlet perturbation changes the transient force history, and the phase control shows that the effect is phase-sensitive at this scale.”
- “Divergence-free” must remain qualified as analytic/modal, not an independently measured discrete residual.

## Disposition

**Approve with notes** as a preregistered micro sensitivity and negative discrimination result. **Request changes** for any downstream steady-drag or main-anchor accuracy claim. Status: **待独立复核**.
