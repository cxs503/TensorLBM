# m17678 conservative Allen–Cahn h-population comparison

The [published report](../../../docs/XVAL_M17678_TCLB_CONSERVATIVE_AC_H_POPULATION.md),
[preregistration](../../../docs/XVAL_M17678_PREREG.md), and
[board audit](../../../docs/board_audit/m17746/AUDIT_m17678.md) retain their
published paths. The report records the historical comparison and the audit
withholds promotion. The original full-run JSON, curves, and figures are
missing from the Git trees examined for this migration.

Use PyTorch and Matplotlib with a local checkout of
[CFD-GO/TCLB at `ded67cd7`](https://github.com/CFD-GO/TCLB/tree/ded67cd768cf7e727bd078af139e3ec7895076e5).
The two source fingerprints printed in the published report match this revision.
The migration ledger pins all four inputs. The runner reads the upstream source
as reference text.

```bash
TCLB_ROOT=/path/to/TCLB python benchmarks/cross_validation/cac_h_population_history/xval_m17678_tclb_cac_h_population.py --out outputs/m17678
```

Use `--quick` for the original short protocol. The historical
[`scripts/` command](https://github.com/cxs503/TensorLBM/blob/2a4bb4605fd38e32fd17b6eb953d1b99ea7e8331/scripts/xval_m17678_tclb_cac_h_population.py)
remains available at its pinned revision.

The [migration ledger](../../../docs/architecture/migrations/m17678-cac-h-population-runner-2027-01-02.json)
records CLI and structural parity. Full scientific replay and the original
board-audit inputs remain open.
