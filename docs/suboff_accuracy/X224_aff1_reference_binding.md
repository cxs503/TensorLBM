# X224 — AFF-1 reference binding fix (X52/X144/X171 live defect)

## Scope

Static + driver-level repair of the reference-selection defect pinned by
X52/X144/X171 and still live on main before this lane: the SUBOFF bare-hull
benchmark driver `benchmarks/LBM-SUBOFF-BENCH/solver_run.py` constructed
`SuboffWallModelLesConfig` without `ct_reference` / `reference_source`, so every
bare-hull (AFF-1 / configuration 1) run inherited the dataclass default
`ct_reference = 0.003667` — the fully appended hull (AFF-8) anchor.

- Lane: X224 (`scenario=suboff`; serves `pending-card`: SUBOFF primary-anchor
  C_T deviation vs experiment — moves the "reference qualification and error
  denominator correctness" engineering metric).
- 0 solver steps for the physics result; 1 container CPU micro smoke
  (48×24×24, 3 steps, 0.91 s); 0 remote jobs; 0 node-hours.

## Defect evidence (archived artifacts, zero hand-copy)

All four archived bare-hull solver runs under
`benchmarks/LBM-SUBOFF-BENCH/solver_runs/` carry `result.ct_reference = 0.003667`
(4/4). Re-executing the `HEAD` driver source for the three declared anchors
with the validation guard inert (pre-fix library state) reproduces the
inheritance 3/3:

| run | pre-fix ct_reference | independent Table 14 ct | pre-fix bias vs Table 14 |
|---|---:|---:|---:|
| S0-A1 | 0.003667 | 0.0031420662705313055 | +16.706641% |
| S0-A3 | 0.003667 | 0.0029919732879286941 | +22.561255% |
| S0-A5 | 0.003667 | 0.0028392778547846219 | +29.152559% |

Independent Table 14 configuration-1 recomputation
(`C_T = RT_N / (0.5·rho·V_mps²·WSA_m2)`, rho/WSA from `refs_lock`, V/RT from
`SUBOFF_TOW_TANK_RESISTANCE_TABLE14`) agrees with `results.json` `CT_ref_S0`
to maximum relative difference **0.0** across the three anchors.

## Fix (localized, three files)

1. `benchmarks/LBM-SUBOFF-BENCH/solver_run.py`: derives the per-anchor AFF-1
   reference from the anchor registry (`rt_n / (0.5·rho·v_ms²·wsa)`, same
   formula as `run.py` path P1), passes `ct_reference` and `reference_source`
   (with the Table 14 citation) into the runner config, refuses a non-bare
   hull type against the configuration-1 registry, and records the reference
   formula/source in the benchmark meta.
2. `src/tensorlbm/suboff_wallmodel_les_runner.py`: adds the locked anchor
   constants (`FULL_HULL_REFERENCE_CT = 0.003667`, rel tol 1e-3; the nearest
   Table 14 configuration-1 row is 14.3% away), rejects non-finite or negative
   `ct_reference`, and fails closed when a `BARE_HULL` configuration carries
   the AFF-8 anchor value. The artifact now also records
   `configuration.reference_source`.
3. `tools/suboff_accuracy/x96_von_neumann.py`: the von Neumann stability
   diagnostic built a BARE_HULL config without a reference; it now sets
   `ct_reference = 0.0` (reference disabled), consistent with the other
   diagnostic tools, so the new guard does not break it.

Archived artifacts were not rewritten (they are raw run outputs of the pre-fix
code); the repair applies to future runs and to the error denominator.

## Verification

- Driver arms (solver call stubbed right after `cfg.validate()`):
  pre-fix 3/3 `ct_reference = 0.003667`; post-fix 3/3 relative difference vs
  independent Table 14 \(\le 10^{-15}\) (exactly 0.0).
- Validation matrix: **11/11** cases match expectation — 5 rejects
  (BARE_HULL + 0.003667, BARE_HULL + 0.0036669035696661055, NaN, inf,
  negative) and 6 accepts (three explicit AFF-1 anchors, `ct_reference = 0.0`,
  FULL default AFF-8, WITH_SAIL default AFF-8).
- Micro smoke: real `run_suboff_wallmodel_les` on a 48×24×24 CPU grid, 3 steps
  → artifact `result.ct_reference = 0.0031420662705313055` and
  `configuration.reference_source` equal to the injected AFF-1 source.
- Tests: `pytest tests/test_theme_suboff_1230_1750_34_reference_binding.py` →
  **26 passed** (including a full `--check` recomputation). Related existing
  tests: 146 passed / 1 skipped in the audit-tool batch; 15 passed
  `tests/test_suboff_of12_band.py`; the two AMR runner tests unaffected.
- Evidence: `docs/suboff_accuracy/X224_aff1_reference_binding.json`
  (`--check` reproduces, rc=0). Strict site gate `[]` on all six
  new/modified files.

## Limitations and residuals

- No physical C_T accuracy, grid-convergence, or stationarity claim; the
  micro smoke uses a coarse 16-lattice-unit hull over 3 steps, so its
  `reference_error_pct` (15836%) is not a resistance result.
- The `/tmp`-free driver arms stub the solver call, so they verify the
  configuration/validation path, not the solver loop (the micro smoke closes
  that gap on a tiny grid).
- `SuboffAMRWallModelConfig` still defaults `ct_reference = 0.003667` for a
  BARE_HULL configuration; an existing test asserts those defaults are
  acceptable (`tests/test_suboff_amr_wallmodel_runner_f5.py`), so the same
  fail-closed rule was not applied there. Residual defect, flagged for a
  coordinated change.
- The pre-fix audit tools `tools/suboff_accuracy/x144_test_x52_reference_fix.py`
  and `x171_test_x144_repair_audit.py` assert that the defect is still present
  in the source; after this repair those assertions fail by design (their
  assertions were not modified, per the no-assertion-edit rule, and they are
  outside the `tests/` testpaths).
- Disposition: fix applied in-tree; independent review pending (the executor
  does not self-approve).
