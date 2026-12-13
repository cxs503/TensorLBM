# m31820 DFG 2D-2 cylinder replay

[Published report](../../../docs/m31820/report.md) · [Original case contract](../../../docs/m31820/case.json) ·
[Canonical case entry](../../../benchmarks/pending/cylinder_re100_dfg/README.md) · [Migration ledger](../../../docs/architecture/migrations/m31820-dfg-evidence-intake-2026-12-13.json)

The replay recomputes the original statistics from the committed D=20, 28
and 40 series using the historical 5-period transient and 12-period tail.
Run from the repository root.

```bash
python benchmarks/verified/cylinder/re100_dfg/recompute_m31820.py --out runs/LBM-DRIVER-CYLINDER-RESIST
python development/verification/m31820/gen_figs.py --out runs/LBM-DRIVER-CYLINDER-RESIST/figures
```

The published Python command paths under `docs/m31820/` still work. Generated
results go only to `--out`. The figure command defaults to the ignored replay
output instead of overwriting the three published PNGs. The renderer reads
the original D=20 field from `docs/m31630/field_D20.npz`.

The published drag-only verdict compares the D=40 C_D against the midpoint
3.23 using its original 5% rule. The value 3.2610 is above the upper band
edge of 3.24. The archived report records the secondary metrics and the
LoongArch runtime crash separately. Replaying archived series does not
execute a new solver run or establish native acceptance.
