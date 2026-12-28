# Boundary-condition diagnostics

These research drivers exercise the maintained TensorLBM boundary implementations.
Run the commands from the checkout root with the TensorLBM runtime dependencies
installed.

| Diagnostic | Command | Default output |
| --- | --- | --- |
| P48-N01 curved-wall calibration | `python development/verification/boundary-condition-diagnostics/run_curved_boundary_calibration.py --group cheap --threads 8` | `artifacts/curved_boundary_calibration/` under the checkout |
| Sphere and cylinder at Re = 100, channel versus far-field | `PYTHONPATH=src python development/verification/boundary-condition-diagnostics/run_farfield_vs_channel_comparison.py` | `artifacts/farfield_vs_channel_cd_comparison.json` relative to the working directory |

The [migration ledger](../../../docs/architecture/migrations/boundary-condition-diagnostics-2026-12-29.json)
records the original revisions, checksums, dependencies and command checks. The
migration did not run either numerical campaign.
