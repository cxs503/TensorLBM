# P315W1-N04 MHD verification

The [published report](../../../docs/P315W1_N04_MHD_LBM.md) describes the
Hartmann and Shercliff channel profiles, magnetic damping and the zero-field
Poiseuille limit. Its verdict is the historical campaign result.

From the repository root, a reduced CPU replay uses the existing quick grid
matrix and writes the JSON and figures to `artifacts/mhd_p315w1_n04/`.

```bash
python benchmarks/case_pool/mhd_p315w1_n04/run_p315w1_n04_mhd.py --quick
python benchmarks/case_pool/mhd_p315w1_n04/plot_p315w1_n04_mhd.py
```

The quick run returns the exit status of its own numerical gates and still
writes the diagnostic files. The [case manifest](benchmark_case.json) links
the fresh path-compatibility receipt. The
[migration ledger](../../../docs/architecture/migrations/mhd-p315w1-n04-placement-2026-12-02.json)
records the original script fingerprints and the gap in the original raw files.
