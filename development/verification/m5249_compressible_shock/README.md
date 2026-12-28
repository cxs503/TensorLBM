# IN21-L1 normal-shock verification

The [campaign driver](run_compressible_verification.py) runs the historical
Mach and grid scan with the canonical compressible solver. Run from the
checkout root with the TensorLBM runtime dependencies and Matplotlib installed.

```bash
python development/verification/m5249_compressible_shock/run_compressible_verification.py
```

The driver writes to the ignored checkout directory
`runs/m5249/compressible_verification/`. The
[migration ledger](../../../docs/architecture/migrations/historical-scalar-shock-verification-2026-12-29.json)
records the old and current paths, checksums, and verified import behavior.
