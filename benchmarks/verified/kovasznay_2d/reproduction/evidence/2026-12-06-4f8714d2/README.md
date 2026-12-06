# Kovasznay case-pool CPU replay

The December 6, 2026 replay used the unchanged solver at
[`4f8714d2`](https://github.com/cxs503/TensorLBM/tree/4f8714d2f14392e6916c0ef21d06768fc9501144)
on x86-64 with Python 3.12, PyTorch 2.15.0+cpu and float64. The test checks this distinct replay
bundle. The original case result and published reproduction report retain
their own paths.

- [Anchor run](gate.json) contains the Re=40, ny=128, nx=384, 12,000-step
  calculation. The unchanged 3% full-field L2 threshold passed for u and v
  with 0.159048% and 2.554940% relative error.
- [Grid and domain-length measurements](study_raw.json) supply the nine
  solution configurations. The ny=128 anchor also supplies the ny=128
  record in this study. [Mach ladder](ma.json) contains the measurements
  and halving ratios. The ny=64, U0=0.0075 run diverged, and the corresponding
  ratio is undefined. Its raw run is retained in [mach-runs](mach-runs/).
- [Field](field_ny64.npz) and [its run record](field-run.json) supply the
  [computed comparison figure](kovasznay_case_pool.png).
- [Generated metrics](results.json) are the output of the existing case
  reporter. Its stability-wall text also quotes an earlier ny=32
  observation outside this replay. [Payload checksums](sha256.json) cover
  every data file.

From the repository root, use the replay output directory of your choice.

```bash
runner=benchmarks/verified/kovasznay_2d/reproduction/run.py
python "$runner" gate 128 "$out/gate.json" --threads 4
python "$runner" study 128 "$out/study_raw.json" --threads 4 --cache "$out/cache"
python "$runner" ma 64 "$out/ma.json" --threads 2 --cache "$out/cache"
python "$runner" single 64 "$out/field-run.json" --threads 2 --field-out "$out/field_ny64.npz"
python benchmarks/verified/kovasznay_2d/reproduction/make_report.py \
  --cache "$out/cache" --field "$out/field_ny64.npz" \
  --out "$out/results.json" --fig "$out/kovasznay_case_pool.png" --md "$out/RESULTS.md"
```
