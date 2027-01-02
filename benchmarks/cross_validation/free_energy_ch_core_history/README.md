# Historical free-energy Cahn-Hilliard core comparison

Historical delivery m17762 and audit m17880. Audit withheld L4/L5 and records incomplete analytical agreement, absent report and invalid renderer. The original renderer is preserved byte-for-byte as non-executable audit evidence. The current runner is colocated with this Benchmark.

## Recorded artifacts (historical)

- [AUDIT.md](../../../docs/board_audit/m17880/AUDIT.md)
- [xval_free_energy_ch_core.json](../../../docs/board_audit/m17880/refs/artifacts/xval_free_energy_ch_core.json)

- [Migration and integrity ledger](../../../docs/architecture/migrations/board-audit-four-case-discovery-2026-11-29.json)

## Reproduce the operator placement check

Use the original upstream [Fingering_dynamics revision](https://github.com/ebinan92/Fingering_dynamics/tree/150a5739e320498c6ecf22ba31ab9ebc57130462) and install the runner dependencies (PyTorch, NumPy, SciPy, Matplotlib and OpenCV). Run from the TensorLBM checkout root:

```bash
python benchmarks/cross_validation/free_energy_ch_core_history/xval_m17762_free_energy_ch_core.py \
  --oss-root /path/to/Fingering_dynamics --out outputs/m17762-operators --quick --parts A
```

Part A recomputes discrete gradients and Laplacians on the original operator protocol. The relocation check compared the old and new commands at sizes 16, 32 and 64. It did not execute the time-dependent Cahn–Hilliard campaign. The [former runner path](https://github.com/cxs503/TensorLBM/blob/f64eabb90f380156fe28d5718e75aba7fd6c6a8f/scripts/xval_m17762_free_energy_ch_core.py) and the [placement ledger](../../../docs/architecture/migrations/m17762-operator-runner-placement-2027-01-02.json) preserve the source and replay provenance.
