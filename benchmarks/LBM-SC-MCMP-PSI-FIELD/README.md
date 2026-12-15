# Two-component Shan–Chen droplet diagnostic

The [recorded verdict](verdict.json) is **FAIL**. At \(G_{12}=-1.2\), the 128×128 CPU run ended after 10,000 steps with relative error 0.21405 against the prescribed total-density profile and no defined interior density. The [reference audit](../LBM-SHAN-CHEN-PSI/case.json) records that the cited Palabos comparison was never run. Scientific acceptance requires an independent reference for the two-component model.

To reproduce the recorded diagnostic configuration, run from the repository root.

```bash
PYTHONPATH=src python benchmarks/LBM-SC-MCMP-PSI-FIELD/run.py \
  --G -1.2 --rhoL 5.0 --rhoV 1.0 --domain 128,128 --steps 10000 \
  --mission-id 32290 --out outputs/mcmp-psi-field-replay
```

Set `--out` to keep newly generated JSON outside the published case directory. The [raw result](results.json) preserves its original non-finite fields. The [figure data](fig_data.json) is tracked. The three PNGs named in the historical verdict are absent from the case tree.

The [intake ledger](../../docs/architecture/migrations/m32290-mcmp-psi-field-intake-2026-12-15.json) records the original files and the CLI check.
