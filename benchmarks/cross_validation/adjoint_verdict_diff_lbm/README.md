# Frozen-field and unrolled adjoint comparison

The [m30022 report](../../../docs/m30022/report.md) covers a lift objective
and disk-centre displacement. The [case definition](../../../docs/m30022/case.json)
sets a signed cosine gate of 0.99 and a separate relative AD-versus-FD
error tolerance of 5%.

- [Quick comparison](../../../docs/m30022/results_quick.json)
- [Integration driver](../../../docs/m30022/results_driver.json)
- [Partial paper-grid comparison](../../../docs/m30022/results_paper.json)
- [Scoped verdict](../../../docs/m30022/verdict.json) and [evidence](../../../docs/m30022/evidence.json)

The archived PASS applies to the shipped surrogate's eligibility gate.
The paper-grid payload contains two R1 configurations and records
`ad_matches_fd_all_configs=false`. Its aggregate frozen-field flag also
differs from the scoped verdict. The report describes limits on the
gradient magnitude and the unfinished R2 campaign. Current scientific
acceptance remains unevaluated.

The [fixed-point benchmark](../../verified/adjoint_verdict_fixed_point/README.md)
covers a separate formulation. The [migration ledger](../../../docs/architecture/migrations/m30022-adjoint-evidence-2026-12-04.json)
pins the original files and the published paths.
