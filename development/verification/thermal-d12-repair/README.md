# Historical D12 thermal repair and diagnostic code

The [published D12 report](../../../docs/THERMAL_D12_DEBT_CLOSURE.md) stays at the same URL.
These four scripts retain their original Git modes, objects and bytes.

- [RB spin-up diagnostic](diag_rb_spinup.py) and [DHC spin-up diagnostic](diag_dhc_spinup.py):
  actual CPU 20-step runs from outside the checkout before and after the physical move
  produced identical numerical JSON except measured wall-clock elapsed_s. Help output is byte-identical.
  These short runs verify invocation and output, **not converged Nusselt or scientific acceptance**.
- [Thermal dT repair](patch_thermal_dT.py) and [thermal tests repair](patch_thermal_tests.py):
  one-time historical source/test mutators. **Do not execute against current code.**
  The original repair is already present in the current formal source/tests; these files were compiled and dependency-scanned, never executed.
  Historical source bytes remain available here and at the original immutable Git revision.

The original long-run files artifacts/thermal_rb_debt/base_dT1.json,
dhc_nx48_dT1_before.json, post_fix_invariance.json and
figures/thermal_d12/thermal_d12_spinup.png are not tracked in actual main or the candidate tree.
The [full invariance diagnostic](diag_thermal_invariance.py) and the
[offline plot generator](plot_thermal_d12.py) now live with the other D12 tools.
Run both from the repository root. The invariance diagnostic writes
`artifacts/thermal_rb_debt/post_fix_invariance.json` and requires that directory.
The plot generator reads the original spin-up JSON files in that directory.
The 12000-step runs and figure reproduction remain unevaluated in this migration.
The [follow-up ledger](../../../docs/architecture/migrations/thermal-d12-tool-archive-completion-2026-12-15.json)
records the original tool bytes and paths.

[Migration runtime receipt](migration-runtime-receipt.json.gz) and
[exact ledger](../../../docs/architecture/migrations/thermal-d12-and-analytic-diagnostics-2026-12-01.json).
No numerical algorithm or acceptance criterion was changed.
