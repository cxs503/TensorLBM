# Flat plate wall-traction and friction-convergence historical campaign

Historical flat-plate V4/V5 wall source, same-configuration L256/L384/L512 friction sequence and checkpoint-only wall diagnostics. The admitted historical grid sequence is not a new physical verification and is not a substitute for SUBOFF wall validation.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

For a matching checkpoint, run the [read-only inspector](inspect_flat_plate_wall_checkpoint.py) from the checkout root.

```bash
python benchmarks/flat_plate_wall_model_history/inspect_flat_plate_wall_checkpoint.py flat.ckpt
```

The [migration ledger](../../docs/architecture/migrations/flat-plate-checkpoint-inspector-2026-12-15.json) pins the former command and records the checkout test.

Related registry IDs (not aliases): `benchmarks/pending/blasius_flat_plate`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [flat-plate-v4-v5-wall-source-comparison-r1.json](../../docs/evidence/flat-plate-v4-v5-wall-source-comparison-r1.json) | results | not declared | false |
| [flat-plate-v5-equivalent-l256-32000-r1.json](../../docs/evidence/flat-plate-v5-equivalent-l256-32000-r1.json) | results | not declared | not declared |
| [flat-plate-v5-equivalent-l256-final-wall-audit-r1.json](../../docs/evidence/flat-plate-v5-equivalent-l256-final-wall-audit-r1.json) | evidence | diagnostic_only | false |
| [flat-plate-v5-equivalent-l256-step12288-wall-audit-r1.json](../../docs/evidence/flat-plate-v5-equivalent-l256-step12288-wall-audit-r1.json) | evidence | diagnostic_only | false |
| [flat-plate-v5-equivalent-l384-48000-r1.json](../../docs/evidence/flat-plate-v5-equivalent-l384-48000-r1.json) | results | single_grid_admitted | false |
| [flat-plate-v5-l256-l384-interim-r1.json](../../docs/evidence/flat-plate-v5-l256-l384-interim-r1.json) | results | superseded_by_admitted_three_grid_assessment | false |
| [flat-plate-v5-l256-l384-l512-convergence-admitted-r1.json](../../docs/evidence/flat-plate-v5-l256-l384-l512-convergence-admitted-r1.json) | results | admitted | true |
| [flat-plate-v5-l256-l384-l512-convergence-r1.json](../../docs/evidence/flat-plate-v5-l256-l384-l512-convergence-r1.json) | results | not declared | not declared |
| [wall-traction-source-moment-audit-r1.json](../../docs/evidence/wall-traction-source-moment-audit-r1.json) | evidence | corrected_and_regression_tested | not declared |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

The [launcher directory](tools/) holds the V4 and V5 equivalent-grid jobs and
the V6 physical-Re job chain. Run from the checkout root. Set
`TENSORLBM_PYTHON` to the interpreter that has the site's CUDA-enabled Torch.
The level jobs require CUDA and the V5 and V6 assessors require the matching
original L256, L384 and L512 JSONs. Exact commands, dependencies and the
commit-pinned former paths are in the
[launcher migration ledger](../../docs/architecture/migrations/flat-plate-launcher-placement-2026-12-27.json).
