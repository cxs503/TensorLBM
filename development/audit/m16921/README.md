# m16921 cavity linear-stability audit

The [published audit](../../../docs/M16921_CAVITY_STABILITY_ANCHOR_AUDIT.md)
documents the side-heated cavity and Rayleigh–Bénard layer comparisons. The
[audit driver](m16921_cavity_stability_anchor_audit.py) imports the maintained
stability modules from `tensorlbm`.

Run the published command from the checkout with the TensorLBM runtime
and Matplotlib. The stability modules use NumPy and SciPy. The thermal
package imports PyTorch during initialization.

```sh
PYTHONPATH=src python scripts/m16921_cavity_stability_anchor_audit.py
```

The command writes one JSON and two PNGs below the checkout's ignored
`artifacts/` directory. The [migration ledger](../../../docs/architecture/migrations/m16921-cavity-audit-driver-2026-12-10.json)
records the source checksums, compatibility checks and availability of the
original outputs.
