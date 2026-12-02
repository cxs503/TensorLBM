# IN130-N03 weak-compressibility report tools

These offline scripts render the historical [IN130-N03 report](../../../docs/reports/IN130-N03-weak-compressibility.md). Run them from the repository root with Python. Figure generation additionally requires NumPy and Matplotlib. The report builder reads `verification.json`, optional low-Mach cylinder records and the generated figures from the same artifact directory.

```bash
python development/verification/in130-n03-weak-compressibility/plot_weak_compressibility.py --artifacts "$artifact_dir"
python development/verification/in130-n03-weak-compressibility/build_weak_compressibility_report.py \
  --artifacts "$artifact_dir" --docs-out outputs/in130/report.md --payload-out outputs/in130/report.json
```

The recorded `artifacts/IN130-N03/verification.json` and original `raw/` inputs were not recovered from the tracked tree. Keep the published report at its existing URL. The historical launchers and the campaign driver remain in `scripts/` pending complete replay verification.
