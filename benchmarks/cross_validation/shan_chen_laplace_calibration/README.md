# Historical Shan–Chen Laplace calibration (m20921)

Independent historical calibration against the existing locked reference. The tracked result and R20 field-summary hashes match the original figure provenance, but the four cited original PNG files are absent. The earlier m18324 OSS report and preregistration describe a distinct procedure with no tracked machine-readable result on its original branch; do not apply that preregistration to the later m20921 result.

## Existing tracked assets

- **Source**: [run_xval.py](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/run_xval.py), [ref_sc.py](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/ref_sc.py), [make_report.py](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/make_report.py), [make_figures.py](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/make_figures.py), [oss_port.py](m18324/oss_port.py)
- **Configuration**: No separately tracked file for this scope.
- **Reports**: [REPORT.md](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/REPORT.md), [REPORT_XVAL_SHAN_CHEN_LAPLACE_PRESSURE.md](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/REPORT_XVAL_SHAN_CHEN_LAPLACE_PRESSURE.md), [DIFF_OSS_VS_TENSORLBM.md](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/DIFF_OSS_VS_TENSORLBM.md)
- **Results**: [result.json](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/artifacts/result.json)
- **Evidence**: [field_snapshot_R20.json](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/artifacts/field_snapshot_R20.json), [PROVENANCE.json](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/artifacts/figures/PROVENANCE.json), [predeclared.json](../../../benchmarks/cross_validation/shan_chen_laplace_calibration/xval_history/XVAL-LBM-SHAN-CHEN-LAPLACE-PRESSURE-CALIBRATION/predeclared.json), [shan-chen-laplace-evidence-index-2026-11-28.json](../../../docs/architecture/migrations/shan-chen-laplace-evidence-index-2026-11-28.json)

Do not mistake the missing original PNG files for recovered assets. The ledger records exact attempted offline plot regeneration and checksum mismatch. The missing original m20921 figures remain tracked as an evidence gap.

All archived verdicts are historical. Current scientific acceptance is not evaluated.

The recovered m18324 protocol uses its own [driver](m18324/run_xval.py)
and [OSS port](m18324/oss_port.py). Its invocation from an installed
checkout is `python -m benchmarks.cross_validation.shan_chen_laplace_calibration.m18324.run_xval`.
Its outputs go to the ignored `artifacts/xval_shan_chen_laplace/` directory.
The m18324 reports retain their original bytes. Use the command above to
resolve their historical driver and port references. The m20921 driver and
its recorded results use their existing paths.

The four report URLs now serve regenerated figures. Three plots use the
historical table data. The field image uses a separate 5,000-step CPU
replay, with the historical and replayed field summaries both preserved.
See the [render receipt](evidence/m20921-figure-rerender-2026-12-07.json).
