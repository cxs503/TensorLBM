# Model H entry validation records

The [Model H guide](../../../docs/modelh_entry.md) describes the maintained
reference solver in `src/tensorlbm/modelh_entry` and the scope of its benchmark
comparisons. This archive preserves the evidence delivered by
[`4f7229a7`](https://github.com/cxs503/TensorLBM/tree/4f7229a7c0f67afeb31c1834b8233fd65494aac3/results).
The [migration ledger](../../../docs/architecture/migrations/modelh-entry-results-retirement-2026-12-16.json)
maps the original paths and records checksums.

| Record | Evidence |
| --- | --- |
| 2-D port and parity study | [Summary](evidence/REFACTOR_summary.txt), [hydrostatic JSON](evidence/hydrostatic_torch.json), [piston JSON](evidence/piston_nx6_torch.json), [closure JSON](evidence/closure_fr02_torch.json) |
| 3-D Laplace law | [Scan JSON](evidence/laplace3d_scan.json), [convergence plot](evidence/laplace3d_scan.png), [field slices](evidence/laplace3d_slices.png) |
| 3-D piston compression | [Recorded trace](evidence/piston3d_side6.json), [field slices](evidence/piston3d_slices.png) |
| 3-D buoyant pocket | [Recorded trace](evidence/bubble3d.json), [field slices](evidence/bubble3d_slices.png) |
| 3-D algorithm audit, sections A–L | [Recorded CPU observations and criteria](evidence/3D_ALGO_AUDIT.txt), [latest report at its original path](https://github.com/cxs503/TensorLBM/blob/0dcb1f48656496ae786d33f0f8c8577cbea190db/results/3D_ALGO_AUDIT.txt), [earlier A–K version](https://github.com/cxs503/TensorLBM/blob/00a8454d8e774a87b25be2609fed7c07ad60dbe9/results/3D_ALGO_AUDIT.txt) |
| Algorithm audit, sections A–M | [Complete report including the 2-D extension](evidence/3D_ALGO_AUDIT_sections_A-M.txt), [report at its original path](https://github.com/cxs503/TensorLBM/blob/ed9c406c5ac7340565bbd08b3304cd02d3307b0e/results/3D_ALGO_AUDIT.txt), [migration ledger](../../../docs/architecture/migrations/modelh-entry-section-m-results-retirement-2026-12-16.json) |
| Current algorithm audit, sections A–P | [Current report](evidence/algorithm_audit_current.txt), [report at its original path](https://github.com/cxs503/TensorLBM/blob/c5a05b7435606149f7914958ad16e61f374372e1/results/3D_ALGO_AUDIT.txt), [migration ledger](../../../docs/architecture/migrations/modelh-entry-section-p-results-retirement-2026-12-16.json) |
| Previous algorithm audit, sections A–O | [Exact report at the previous merge](https://github.com/cxs503/TensorLBM/blob/3836702320825a38af73e4c168b0111c7aad0a4b/development/verification/modelh-entry-validation/evidence/algorithm_audit_current.txt), [migration ledger](../../../docs/architecture/migrations/modelh-entry-audit-current-placement-2026-12-16.json) |
| 3-D parameters and limits | [Validation summary](evidence/3D_summary.txt) |
| Historical phase-field study | [NumPy archive](../phase-field-entry/README.md), [earlier logs and results](evidence/) |

The buoyant-pocket record covers finite-time rise and inventory. The terminal
rise speed remains unvalidated, as documented in the guide. The algorithm audit
is a later development record. The raw /tmp logs it cites are absent from the
tracked evidence. See the [audit placement ledger](../../../docs/architecture/migrations/modelh-entry-3d-audit-placement-2026-12-16.json)
for the source revision and checksum.

**Complete audit snapshot through section AC (2026-12-17):** [Exact A–AC report](evidence/algorithm_audit_A-AC_2026-12-17.txt). This is a byte-preserving archive of the report retrieved from commit `12fda756e404d30b3601e0c6c04fc304d5f26ab8`, not a fresh scientific replay. Older A–L and A–P snapshots remain unchanged. See the [A–AC placement ledger](../../../docs/architecture/migrations/modelh-entry-audit-A-AC-placement-2026-12-17.json).

The [concurrent root recovery ledger](../../../docs/architecture/migrations/concurrent-root-recovery-2026-12-18.json)
places the later diagnostic figures and the JCP working draft under this archive.
The [publication draft](publication-draft/README.md) is development material,
not a stable manual or current scientific acceptance record.

Add future Model H algorithm audit sections to the [current report](evidence/algorithm_audit_current.txt). Keep generated run output under `outputs/`.

From the repository root, install TensorLBM with PyTorch, SciPy and Matplotlib.
Render the recorded Laplace scan without running the solver:

```bash
python development/verification/modelh-entry-validation/plot_modelh_entry_3d.py scan
```

The renderer writes under the ignored `outputs/modelh_entry_3d/` by default.
Use `--output-dir` to select a different output location. The `lap` and `pis`
stages run their respective solver cases before rendering. The `all` stage runs
both cases and renders the archived scan.
