# Taylor–Green LES closure and objective selection

The historical Re=500 study compares two LES closures and three BPTT
objectives over a training window and a held-out time. The
[preregistration](../../../docs/XVAL-LBM-R2-SELECTION-BPTT-TGV-ANCHOR-PREREG.md)
fixes the protocol and the 15% accuracy gate. The [original report](../../../docs/XVAL-LBM-R2-SELECTION-BPTT-TGV-ANCHOR.md)
records its historical comparison and deviations.

The installed package exposes `AnchorConfig`, `SelectionCase`,
`run_tgv_anchor`, and `select_and_judge`. The
[case driver](../../../scripts/xval_r2_selection_bptt_tgv.py)
provides the original stage commands. The expected full result bundle,
reference arrays, and figure manifest are absent from the inspected Git
tree. The [migration ledger](../../../docs/architecture/migrations/r2-selection-anchor-facade-2026-12-04.json)
records the original paths and the checksum of each retained asset.
Current scientific acceptance remains unevaluated.
