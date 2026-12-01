# Historical octree / AMR sphere drag campaign

This is a registry entry for the historical three-level block + octree sphere
drag investigations, **not a currently verified benchmark**. The original
published [investigation report](../../docs/octree_integrated_cd_investigation_20260922.md)
and [architecture design](../../docs/octree-boundary-design.md) keep their URLs.
The maintained example entrypoints are unchanged.

| Original record | Recorded historical status and scope |
| --- | --- |
| [P3 control r1](../../docs/evidence/octree-p3-control-r1.json) | Measured candidate; physical validation false. |
| [P3 acceptance r1](../../docs/evidence/octree-p3-acceptance-r1.json) | Measured candidate; not an independent current acceptance. |
| [P3 final r2](../../docs/evidence/octree-p3-final-r2.json) | Earlier implementation admitted R10/bl5 (1.59% drag error); historical only. |
| [R10 current-geometry 4k r1](../../docs/evidence/octree-r10-current-geometry-4k-rejected-r1.json) | Rejected, 43.196% CV drag error despite the MEM/CV agreement. Explicitly not the earlier 1.59% run. |
| [High-Re dmax2 development r1](../../docs/evidence/octree-dmax2-highre-development-r1.json) | Stable development window, not physically accepted; 83.695946% CV drag error and no grid/time convergence. |

The original thresholds and observations stay in the machine receipts. No
reference or acceptance threshold was recalibrated. The source revision and
raw trajectory are not fully identified for every historical receipt; these
five retained records are not a new science replay.

See [diagnostic archive and retained blockers](../../development/verification/octree-sphere-diagnostics/README.md).
The [migration ledger](../../docs/architecture/migrations/octree-sphere-diagnostics-2026-12-01.json)
records exact original Git blobs, SHA-256, dependency scans and compatibility checks.
