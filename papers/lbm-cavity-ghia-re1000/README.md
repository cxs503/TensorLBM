# LBM cavity Re=1000 — T2 three-grid independent convergence

This directory is the reproducible evidence package for mission `33497`. It
reruns the validated TensorLBM D2Q9 regularised-BGK lid-driven cavity on 65²,
129² and 257² grids and independently recomputes every scored quantity from
the raw centre-line arrays against Ghia, Ghia & Shin (1982), JCP 48:385–412,
Table II.

## Reproduce

Run each grid on the cluster (the commands below match the submitted jobs):

```bash
PYTHONPATH=src python papers/lbm-cavity-ghia-re1000/run.py run-grid \
  --nx 65 --ny 65 --steps 30000 --max-steps 200000 \
  --out runs/m33497/nx65

PYTHONPATH=src python papers/lbm-cavity-ghia-re1000/run.py run-grid \
  --nx 129 --ny 129 --steps 60000 --max-steps 200000 \
  --out runs/m33497/nx129

PYTHONPATH=src python papers/lbm-cavity-ghia-re1000/run.py run-grid \
  --nx 257 --ny 257 --steps 120000 --max-steps 400000 \
  --out runs/m33497/nx257
```

Then independently score the raw arrays and freeze the figures:

```bash
python papers/lbm-cavity-ghia-re1000/run.py analyze \
  --runs-dir runs/m33497
python papers/lbm-cavity-ghia-re1000/run.py selftest
python papers/lbm-cavity-ghia-re1000/make_report.py
```

The final machine-readable result is
`data/t2_grid_convergence.json`. `run.py.sha256` and `SHA256SUMS` record
content hashes; `data/centreline_profiles.csv` and `figures/` freeze the
numerical profiles and fields.

## Predeclared gates

- finite solution and steady residual `< 1e-4` on every grid;
- u-centreline RMSE `/ U_lid < 0.05` on every grid;
- maximum u/v centreline deviation `/ U_lid < 0.05` on every grid;
- non-increasing u-RMSE, v-RMSE, max-u, max-v and overall max deviation under
  65² → 129² → 257² refinement;
- independent recomputation from raw arrays matches the runner metrics;
- an explicit yes/no answer to `<3%` for every reported error quantity.

The `<3%` answers are report-only; they do not replace or relax the 5% gates.
