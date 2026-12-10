# Wall-offset sweep R2 evidence

The [published R2 report](../../../../docs/m31189/REPORT_LBM_IBBB_WALLOFFSET_SWEEP_R2.md)
and its [original verdict](verdict.json) agree on the four displayed halfway
rows. The delivery labels the whole campaign `FAIL` and presents neither
interpolation rows nor raw R2 output.

The declared limits are 15% for each metric. The reported N=16, δ=0.50
halfway control has 11.20% velocity-profile error and 12.50% flux error, both
below the limits, while its stored row label is `FAIL`. The other three
reported rows exceed both limits. Keep the original label as delivered.

The [R1 table](../../artifacts/table.csv) matches two R2 rows to their printed
precision. The other two have different values. The
[intake ledger](../../../../docs/architecture/migrations/m31189-wall-offset-r2-intake-2026-12-10.json)
records the comparison and the original file location. R1 data are retained
under their own scope. The separate R1 output-isolation replay used the same 12-configuration wrapper. R2 was not rerun.
