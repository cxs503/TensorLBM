# DONE — SUBOFF L=60 soft/hard C_D ratio reproduced at 1.9473x

## 1. Case and geometry

Bare-hull SUBOFF at physical length represented by `L=60` lattice units, `Re=1000`, `u_in=0.06`, `rho0=1`, and soft bandwidth `epsilon=0.5`. The grid is `126 x 126 x 360` (5715360 cells). The hard voxel geometry gives `L/B=8.570000` and voxel block coefficient `Cb=0.616742`; the soft-threshold mismatch count is `0`.

## 2. Method

Both arms call the same production D3Q19 GEMM executor with `init=rest`, equilibrium inlet, copy outlet, free-slip lateral walls, 4000 warm-up steps, and 8000 sampled steps. The soft arm uses `w=sigmoid(phi/epsilon)` with the production saturation; the hard arm uses the zero level set of the same SDF as a binary no-slip map. The only changed object is the fluid-weight map.

The tail mean uses the last `max(1, n_logged//10)` rows, exactly matching the solver SRES definition. `C_D = mean(F_x)/(0.5*rho0*u_in^2*pi*D*L)` with `D=2*r_over_l*L`. Every number below is read from the emitted JSON, which is computed from raw fx files.

## 3. Results

| arm | tail mean C_D | tail mean F_x | tail CV | ms/step | external wall s |
|---|---:|---:|---:|---:|---:|
| soft | 0.1249925078 | 0.2969121937 | 0.000464563 | 124.794 | 1582.157 |
| hard | 0.06418705621 | 0.1524724963 | 0.000399079 | 131.094 | 1569.128 |

The measured soft/hard ratio is **1.947316408**. The preregistered acceptance interval is `[1.80, 2.08]`; the harness verdict is **PASS**. Reasons: [].

## 4. Figures

Figure 1 plots both raw force histories and their tail means. Figure 2 shows the midplane soft/hard geometry and the tail-mean drag coefficients. The hard arm is the numerical baseline; no experimental resistance reference is used in this comparison.

## 5. Notes and limitations

- The run is a single deterministic repeat; it does not estimate statistical uncertainty.
- The node batch classifier returned `unknown` because the memory size was outside the two preset bands; the instruction-set family was `loongarch64`.
- The comparison isolates geometry representation at one Reynolds number and grid. It does not validate absolute drag against experiment and does not cover wall-model or turbulence-model effects.
- A coarse `L=20`, `Re=1000` smoke run gave soft/hard `5.32723x` but failed the L=60 geometry/stationarity gates; it is diagnostic only and is not used as acceptance evidence.
- A preliminary Re=1e5 screen produced non-finite soft-arm forces in 9/9 logged rows and was aborted; it is retained only as a regime-exclusion diagnostic.

## 6. Error judgment

- Prior point claim: `soft/hard = 1.94`.
- Measured: `1.947316408`.
- Relative deviation: `0.3771%`.
- Is the reproduction deviation below 3%? **YES**.
- Absolute C_D error versus experiment: **not assessed**, because this task has no experimental reference and uses the hard no-slip arm as its numerical baseline.

Independent recomputation from the committed fx files reproduced both tail `C_D` values and the ratio to absolute difference below `1e-15`; regenerated soft/hard weight hashes matched the recorded geometry hashes.

## Evidence files

- `docs/theme-siteadapt-1229-1609-71-evidence/theme-siteadapt-1229-1609-71-result.json`: full L=60 result and raw-force-derived analysis.
- `docs/theme-siteadapt-1229-1609-71-evidence/theme-siteadapt-1229-1609-71-verdict.json`: preregistered gate verdict.
- `docs/theme-siteadapt-1229-1609-71-evidence/theme-siteadapt-1229-1609-71-{soft,hard}-fx.txt`: raw force histories.
- `docs/theme-siteadapt-1229-1609-71-evidence/theme-siteadapt-1229-1609-71-re1e5-screen.json`: aborted high-Re screen summary.
- `docs/theme-siteadapt-1229-1609-71-evidence/theme-siteadapt-1229-1609-71-l20-smoke-result.json`: coarse smoke diagnostic.

## Reproduction and tests

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme-siteadapt-1229-1609-71-soft-hard.py \
  --out <out> --L 60 --re 1000 --u-in 0.06 --eps 0.5 \
  --steps 8000 --warm 4000 --log-every 100 --P 8 --threads 7 \
  --pin numa --repeats 1
```

Local checks: `python3 -m pytest -q tests/test_theme-siteadapt-1229-1609-71-soft-hard.py` -> 6 passed; `python3 -m pytest -q tests/test_suboff_fast_cpu.py` -> 6 passed; `python3 -m ruff check` on both new Python files -> all checks passed. Site-information scans returned `[]` for source/docs and `{}` for the diff.
