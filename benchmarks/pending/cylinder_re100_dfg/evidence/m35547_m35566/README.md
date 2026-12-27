# DFG 2D-2 archived lift investigation and review

Both reports reuse the existing confined-channel Re=100 series. The reports
remain available at their original published paths, with the original bytes.

| Report | Main intake | Original SHA-256 |
| --- | --- | --- |
| [m35547 lift investigation](../../../../../docs/m35547_report.md) | [#3890](https://github.com/cxs503/TensorLBM/pull/3890) | `928c58ab9e26fe1983bd9dfc15e0e95f069d32e171da992cbea0a99f24022a23` |
| [m35566 review](../../../../../docs/m35566/report.json) | [#3891](https://github.com/cxs503/TensorLBM/pull/3891) | `7396bed806784b2f99a2fe66357279fc3df448faad2850b88ae881f569f55b29` |

- The [frozen lift reanalysis](../../../../verified/cylinder/re100_dfg/artifacts/rejudge_cl_amp.json)
  records D28 at 1.3604 with the old estimator and 1.1775 with the fundamental
  estimator. D40 gives 1.0283 with the fundamental estimator. These observations
  cover those sampled grids and this estimator.
- The m35566 review names a different domain and free-stream reference values.
  Use the [confined DFG case and runner](../../README.md) and the
  [frozen DFG reference register](../../../../verified/cylinder/re100_dfg/REFERENCE.md)
  to identify the setup and normalization behind the archived values.
- An offline CPU replay on the intake base `dbc61325789ab50980e8c78b49d103b4c8dbd38a`
  reproduced the [m31820 drag verdict](../../../../../docs/m31820/verdict.json).
  D40 gave 3.261026814772357, 0.9606% above the reference midpoint and above
  the strict band upper bound of 3.24. The replay uses a 5% midpoint tolerance
  for drag. It does not adjudicate lift, shedding frequency or pressure.
- The [m23014 deviations](../../../../../development/audit/m23014/DEVIATIONS.json)
  record the withheld D48/D56 refinement and the unresolved lift reference
  traceability. The [frozen validation matrix](../../../../validation_matrix/BENCHMARK_REF_VS_GOT.md)
  still records a failed comparison for this case. Current scientific
  acceptance is unevaluated.

To repeat the offline drag replay from the repository root, use
`PYTHONPATH=src python benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py --out runs/dfg-drag-offline`.
