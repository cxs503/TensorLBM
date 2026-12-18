# LatticeBridge / LB-t converter report history

- [Published unit-converter report](../../../docs/xval_lbt_converter_report.md)
- [Archived figure generator](../../../development/verification/lbt-converter-history/README.md)
- Maintained CLI: `python -m tensorlbm.xval --out artifacts/xval_lbt_converter`
- [Derived quantity figure replay](evidence/migration-replay-2026-12-01/fig_derived_comparison.png)
- [Anchor comparison figure replay](evidence/migration-replay-2026-12-01/fig_anchor_xval.png)
- [Grid convergence figure replay](evidence/migration-replay-2026-12-01/fig_grid_convergence.png)

The three figures are fresh actual path replays and match before/after byte
for byte. The original report's raw `xval_report.json` and case schema outputs
are not tracked at the source revision; no new full converter scientific
qualification was run. This registry entry makes the original report and
explicitly incomplete historical evidence discoverable without changing its
verdict.
