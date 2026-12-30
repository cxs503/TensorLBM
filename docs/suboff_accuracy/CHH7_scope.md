# CH-H7 scope and independence record

**Anchor:** LBM-SUBOFF-BENCH  
**Lane under review:** H7, collision-operator and turbulence-closure sensitivity  
**Challenge mode:** container-only independent recomputation; no solver campaign and no remote job

## Review contract

The challenge reads the latest shared H7 findings and preregistration, the H7 ledger rows, and the checked-in H7 report/results. It adjudicates every H7 headline as `CONFIRMED`, `REFUTED`, or `UNVERIFIABLE`. It also audits the two H7 guidance numbers that entered the SP0 synthesis from older conservation/closure evidence: the 0.012% conservative-force algebraic residual and the 3.06 SGS viscosity ratio.

The frozen acceptance anchor is Re = 1.1647e7 with C_T_exp = 0.003142 and a 5% comparison gate. H7's Re = 1e5 diagnostics are not anchor-accuracy measurements. No threshold is relaxed for acceptance.

## Inspected evidence

- Shared H7 findings and preregistration, plus ledger rows with `lane = H7`.
- `docs/suboff_accuracy/H7_collision_closure.md`
- `docs/suboff_accuracy/H7_collision_closure_results.json`
- `tools/suboff_accuracy/h7_collision_closure.py`
- `tools/suboff_accuracy/h7_report_parse.py`
- `docs/suboff_accuracy/X46_bench_stationarity.json`
- `benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json`
- `docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json`
- `docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json`
- `docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json`
- `src/tensorlbm/bfl_d3q19.py`
- `src/tensorlbm/cumulant.py`
- `src/tensorlbm/suboff_cad.py`

## Independence and limitations

The challenge implementation will not import any `h7_*` module. It will reimplement the stationarity triad, area/cell accounting, normalization sensitivity, closure arithmetic, and SGS ratio arithmetic from the frozen definitions and primary JSON evidence.

The checked-in H7 result file contains summaries and only the last few printed samples, not the full H7 C_T series. Therefore H7 half-window values can be checked for internal consistency and threshold sensitivity but cannot be independently reconstructed from raw samples. The existing benchmark's full raw series is available and is independently recomputed. Missing raw H7 samples are reported as `UNVERIFIABLE`, not passed.

No remote run is authorized or required for the arithmetic adjudications. A stationary operator/closure comparison remains a distinguishing experiment for SP1.
