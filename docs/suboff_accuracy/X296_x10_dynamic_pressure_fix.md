# X296 — Q6 minimal fix proposal for X114-F1 (X10 dynamic-pressure omission)

## 2026-12-31T13:49:17Z — fix proposal delivered (container-only, 0 remote / 0 GPU / 0 node-hours)

- Prereg `prereg/X296.json` (kind: audit, target: X114) written before any run; HYPOTHESES.jsonl appended.
- Defect (X114-F1, HIGH): production `run_suboff_fast` returns the RAW lattice force
  (momentum exchange, units rho0*u_in^2*cell^2); X10's `compute_ct_analytical` /
  `compute_ct_pidl` omit the dynamic-pressure factor q = 0.5*rho0*u_in^2, so every
  published X10 C_T is off by exactly q*L^2 (2.88 at L=40, 6.48 at L=60 for u_in=0.06, rho0=1).
- Defect alive on current main:
  - committed X114 evidence, 6/6 runs: max rel diff of X10/correct vs q*L^2 =
    1.542e-16 (<=1e-12 gate); committed summary max rel error
    8.882e-16.
  - fresh container micro case (L=12, Re=1000, 60 steps, warm=20, log_every=5, u_in=0.06,
    rho0=1, init=rest, wall 5.53 s): fx_mean_tail = 0.22435259819030762;
    old/corrected ratio = 0.25919999999999993 (analytical) and
    0.25920000000000004 (piDL) vs expected q*L^2 = 0.2592;
    max rel diff 2.142e-16 (<=1e-12).
- Fix (new files only, Q6 pattern): `tools/suboff_accuracy/x296_x10_dynamic_pressure_fix.py`
  carries the corrected formulas and a minimal unified diff for
  `tools/suboff_accuracy/x10_reynolds_staircase.py` (6 replacement blocks: both normalization
  functions gain a `q` argument, `run_reynolds_staircase` gains `rho0: float = 1.0` passed to
  `SuboffFastConfig`, call sites pass `q_dyn = 0.5*rho0*u_in^2`).
- Fix verified:
  - `git apply --check` rc=0; temp apply rc=0;
    `py_compile` rc=0; working tree restored bit-identical
    (restored_identical=True).
  - patched functions (ast-extracted, exec'd) vs corrected formulas:
    analytical rel diff 0.0e+00, piDL rel diff 0.0e+00 (<=1e-12).
  - diff sha256 4d75a7364d27cc81…, 71 diff lines.
- Tests: `pytest tools/suboff_accuracy/x296_test_x10_dynamic_pressure_fix.py -q` →
  **24 passed, 0 failed, 0 skipped** (algebraic identity incl. L^2 scaling signature,
  fx-independence, committed-evidence identity, end-to-end micro case, diff applies +
  patched semantics + restore, minimal-diff bound, input guards, defect-still-live guard).
- Stationarity: micro case **未定常** (warm 20 steps < 2 flow-through times; protocol s4 not met).
  No C_T accuracy claim, no physical error vs experiment; only the normalization identity is asserted.
- site_gate strict scan: 3/3 new repository files `[]`.
- Independence limitation: same executor as X114 audit; different-model review pending.
  Disposition: **fix proposal ready for coordinator merge decision**; executor does not self-approve.
- Evidence: `docs/suboff_accuracy/X296_x10_dynamic_pressure_fix.json` (all numbers above
  injected programmatically from it); tool `--check` rc=0 (all_checks_pass=true).
