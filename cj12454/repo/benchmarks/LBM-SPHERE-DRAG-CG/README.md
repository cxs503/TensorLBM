# Sphere drag against Clift–Gauvin

The [published m31196 report](../../docs/m31196_report.md) records a partial
historical delivery. The D=20 cluster sweep `cj9784` and its figures were not
recovered. The Re=10 and Re=100 values in the report are from the original
[Re=10 evidence](../LBM-SPHERE-DRAG-RE10/audit.json) and
[W8-A record](../verified/sphere_re100/result.json), respectively.

The [reference specification](case/reference.json) sets the 5% drag limit for
Re = 10, 50, 100 and 200. The verdict and report tools require all four distinct
Reynolds numbers for an overall verdict. Partial or smoke results are marked
`INCOMPLETE`, with their per-case metrics retained.

```sh
PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-CG/run.py
python benchmarks/LBM-SPHERE-DRAG-CG/make_verdict.py
python benchmarks/LBM-SPHERE-DRAG-CG/make_report.py
```

All three commands use `artifacts/LBM-SPHERE-DRAG-CG/results.json` by default.
The [migration ledger](../../docs/architecture/migrations/m31196-sphere-cg-intake-2026-12-10.json)
links the original report, the archived timing probe and the supporting sources.
