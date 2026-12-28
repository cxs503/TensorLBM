# P96W3-N05 scalar-transport verification

The [fixed-flow Taylor–Aris driver](run_c3_fixed.py) uses the canonical scalar
solver and checks whether the pulse would cross the periodic boundary before
fitting dispersion. Run from the checkout root with PyTorch installed.

```bash
mkdir -p artifacts/p96w3_n05
python development/verification/p96w3_n05_scalar_transport/run_c3_fixed.py
```

The driver expects its output directory to exist and writes the ignored file
`artifacts/p96w3_n05/c3_results_fixed.json`.
The [migration ledger](../../../docs/architecture/migrations/historical-scalar-shock-verification-2026-12-29.json)
records its original Git object and the import check.
