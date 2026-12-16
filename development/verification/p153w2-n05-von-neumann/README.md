# P153W2-N05 von Neumann campaign

The [published report](../../../docs/P153W2_N05_von_neumann_report.md) retains the original results
and criteria. The [original script](https://github.com/cxs503/TensorLBM/blob/15fc0d76d47d845525bdd77beb96ab3ad3e6e57e/scripts/run_von_neumann_campaign.py)
and [placement ledger](../../../docs/architecture/migrations/p153w2-n05-von-neumann-campaign-placement-2026-12-16.json) record the previous location.

From the repository root with NumPy, Matplotlib and the TensorLBM Python
dependencies installed, run:

```sh
python development/verification/p153w2-n05-von-neumann/run_von_neumann_campaign.py
```

The driver imports the current solver from `src/tensorlbm` and writes to the
ignored `artifacts/p153w2_n05/` directory. The original figures and acceptance
JSON are unavailable in the inspected Git tree. Placement validation compares
the real D2Q9 isotropy plot on both paths. The original full campaign remains
outside the placement check.
