# External Ghia anchor inversion — historical discovery

- [Published external-anchor report](../../../docs/GAP_PP_2_LID_WALL_DIFF_ANCHOR_INVERSION.md)
- [Archived runner](../../../development/verification/lid_wall_diff_anchor_history/verify_gap_pp2_ghia_anchor_inversion.py)
- [Reference Table I](../../anchors/data/ghia1982_re100_tableI.csv) and
  [Table II](../../anchors/data/ghia1982_re100_tableII.csv)
- [17-case manifest replay](evidence/migration-replay-2026-12-01/ghia-manifest.json)
- [400-step diagnostic replay](evidence/migration-replay-2026-12-01/n65_u0.1_Re40.json)

The original report distinguishes external-data bias from same-chain gradient
correctness; its historical rejected external inversion criterion is unchanged.
The original full summary and raw cluster artifacts are not tracked here.
The 17 cases comprise the original ordered 13 production shards plus four
appended coarse pilot cases; the regression test now pins both counts and order.
The new single shard ended at `steps_max`, not steady convergence.
It is only before/after relocation evidence and not a current acceptance.
