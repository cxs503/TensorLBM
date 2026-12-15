# Taylor–Green LES closure and objective selection

The historical Re=500 study compares two LES closures and three BPTT
objectives over a training window and a held-out time. The
[preregistration](../../../docs/XVAL-LBM-R2-SELECTION-BPTT-TGV-ANCHOR-PREREG.md)
fixes the protocol and the 15% accuracy gate. The [original report](../../../docs/XVAL-LBM-R2-SELECTION-BPTT-TGV-ANCHOR.md)
records its historical comparison and deviations.

The installed package exposes `AnchorConfig`, `SelectionCase`,
`run_tgv_anchor`, and `select_and_judge`. The
[case driver](xval_r2_selection_bptt_tgv.py)
provides the original stage commands. The publication URL and output directory remain stable. The expected full result bundle,
reference arrays, and figure manifest are absent from the inspected Git
tree. The [migration ledger](../../../docs/architecture/migrations/r2-selection-anchor-facade-2026-12-04.json)
records the original paths and the checksum of each retained asset.
Current scientific acceptance remains unevaluated.

## CPU replay of the analytic anchor

The 2026-12-08 run executed the existing `anchor` stage with its full
128² fine grid, 32² comparison grid and 200 steps. All eight comparisons
passed the existing 15% threshold. The greatest relative error was
1.394906%. The archived [machine comparison](evidence/tgv-anchor-cpu-2026-12-08/benchmark.json),
[raw run](evidence/tgv-anchor-cpu-2026-12-08/results.json) and
[provenance](evidence/tgv-anchor-cpu-2026-12-08/provenance.json) cover the
analytic anchor. The original closure/objective sweep, reference arrays and
figure manifest remain evidence gaps for the full campaign.

The [driver placement ledger](../../../docs/architecture/migrations/r2-selection-driver-placement-2026-12-13.json) records the old entry point and the before/after anchor comparison. The [companion renderer](xval_r2_selection_bptt_tgv_figures.py) reads the full historical results schema. The staged analytic anchor export is indexed separately.
