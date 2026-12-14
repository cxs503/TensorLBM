# Historical octree sphere diagnostic cohort

The following 16 diagnostics were moved with exactly the original
bytes and mode. They are investigation tools, not maintained public solver
entrypoints. They refer to the stable [published investigation](../../../docs/octree_integrated_cd_investigation_20260922.md)
and are searchable from the [historical benchmark case](../../../benchmarks/octree_sphere_drag_history/README.md).
The original source paths remain retrievable at [immutable main 65a7b903](https://github.com/cxs503/TensorLBM/tree/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts).

From a checkout root with the package installed, use the script names below
at their new location. To inspect a CLI without running a simulation, e.g.:

```bash
python development/verification/octree-sphere-diagnostics/diag_bfl_tau_chain.py --help
```

| Moved original | Actual compatibility scope |
| --- | --- |
| [`diag_bfl_tau_chain.py`](diag_bfl_tau_chain.py) | cli_help |
| [`diag_costheta_steady.py`](diag_costheta_steady.py) | cli_help |
| [`diag_cv_components.py`](diag_cv_components.py) | cli_help |
| [`diag_geo_r6_r8.py`](diag_geo_r6_r8.py) | static_geometry |
| [`diag_ghost_outer_feed.py`](diag_ghost_outer_feed.py) | cli_help |
| [`diag_ghost_sign.py`](diag_ghost_sign.py) | static_geometry |
| [`diag_mem_links.py`](diag_mem_links.py) | cli_help |
| [`diag_momentum_audit.py`](diag_momentum_audit.py) | cli_help |
| [`diag_octree_freeze.py`](diag_octree_freeze.py) | cli_help |
| [`diag_octree_step.py`](diag_octree_step.py) | cli_help |
| [`diag_qfield_r6_r8.py`](diag_qfield_r6_r8.py) | static_geometry |
| [`diag_r6_r8_geometry.py`](diag_r6_r8_geometry.py) | static_geometry |
| [`diag_r6_r8_geometry2.py`](diag_r6_r8_geometry2.py) | static_geometry |
| [`diag_r8_r6_deep.py`](diag_r8_r6_deep.py) | static_geometry |
| [`diag_reflux_probe.py`](diag_reflux_probe.py) | cli_help |
| [`diag_shell_rings.py`](diag_shell_rings.py) | static_geometry |

The first migration retained four scripts. Three still remain at their original paths:

| Retained original | Reason |
| --- | --- |
| [diag_ghost_hosts.py](../../../scripts/diag_ghost_hosts.py) | Baseline actual geometry probe fails on empty tensor reduction. |
| [diag_nearwall_iface.py](../../../scripts/diag_nearwall_iface.py) | Baseline actual geometry probe fails on tensor shape mismatch. |
| [diag_l1_outer_bc.py](../../../scripts/diag_l1_outer_bc.py) | Actual imports passed; no CLI-only probe, time stepping deferred. |

The published report mentions `diag_rn_d2_area.py` but that name is absent
from the exact main and candidate trees. No replacement was invented.
Historical code comments in the solver and example still cite the original
paths as provenance; neither implementation was changed.

See the [exact migration ledger](../../../docs/architecture/migrations/octree-sphere-diagnostics-2026-12-01.json).
Compatibility probes authenticate imports, command-line help or static geometry
output only. They are not a scientific replay, and do not establish drag
accuracy.

[Actual before/after compatibility summary](compatibility-summary.json), [compressed raw stdout/stderr](compatibility-receipt.json.gz) and [executed probe](compatibility-probe.py.txt) are preserved. All 16 moved scripts had identical source, import checks and actual CLI or geometry output hashes before and after.

**Follow-up (2026-12-01):** [diag_stale_tensor.py](diag_stale_tensor.py) now moves byte-identically after the actual one-step diagnostic passed path parity (only process-specific pointer addresses normalized). Its baseline observed a stale cached tensor, not a newly repaired numerical finding. The earlier receipt remains untouched; see the [follow-up ledger](../../../docs/architecture/migrations/thermal-d12-and-analytic-diagnostics-2026-12-01.json).

## Shell BFL frozen-field diagnostics

These tools evaluate the force chain on prescribed uniform and rotating
equilibria. Run them from the checkout root:

```bash
python development/verification/octree-sphere-diagnostics/validate_shell_bfl_force_analytic_cpu.py
python development/verification/octree-sphere-diagnostics/validate_shell_bfl_force_analytic_cpu_lattice.py --lattice D3Q19
python development/verification/octree-sphere-diagnostics/validate_shell_bfl_force_analytic_cpu_lattice.py --lattice D3Q27
```

Each invocation writes `shell_bfl_force_analytic_report.json` in the current
directory. Run from separate working directories using absolute script paths
to retain each report. The [analytic-field report](../../../docs/shell_bfl_force_analytic_validation_20260922.md)
and [moving-wall audit](../../../docs/shell_bfl_moving_wall_coefficient_audit_20260922.md)
preserve the historical observations. The [follow-up migration ledger](../../../docs/architecture/migrations/octree-shell-bfl-analytic-tools-2026-12-13.json)
records the old paths, original hashes and actual CPU relocation checks.

[Octree analytic CLI](octree_analytic_check.py) exercises Couette, Poiseuille and resting-sphere diagnostics. From the checkout root, run `PYTHONPATH=src python development/verification/octree-sphere-diagnostics/octree_analytic_check.py --steps 3`. The [placement ledger](../../../docs/architecture/migrations/octree-analytic-driver-retirement-2026-12-13.json) records the two unchanged reduced CPU outputs and the original path.

## Leaf force and cadence diagnostic

The [historical CPU diagnostic](repro_leaf_force_cadence_oversample.py) compares
leaf force ledgers for the root-step and host-step conventions. It uses
prescribed equilibrium and dynamic fields on the real octree stepper. Run it
from a checkout with PyTorch available:

```bash
mkdir -p outputs/octree-cadence
PYTHONPATH=src python development/verification/octree-sphere-diagnostics/repro_leaf_force_cadence_oversample.py --out outputs/octree-cadence/current.json
```

The [migration ledger](../../../docs/architecture/migrations/octree-cadence-reproducer-placement-2026-12-14.json)
pins the original path, hash and reproduction scope. The relocation keeps
the original CLI and source. Its output is a cadence diagnostic.
