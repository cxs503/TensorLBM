# Thermal material-interface records

Recorded thermal analytical/regression experiments on distinct original source commits. This registry groups the repository-owned files by their original test entry; the separate JSONs keep their original commands, references and recorded results. No scientific rerun, current acceptance not evaluated. Historical location under verified/ is not a current validation claim.

## Original recorded rounds

| Historical file | Recorded source commit | Recorded test count |
| --- | --- | ---: |
| [material_wall_capacity_pair.json](evidence/material_wall_capacity_pair.json) | `35d23156365fcdffa13975668e720fdb3061752e` | 303 |
| [offcenter_steady_contact_plane.json](evidence/offcenter_steady_contact_plane.json) | `783de97904ee9d2d69791ea916fc0b3f6f086f9a` | 153 |
| [resistive_thermal_plane.json](evidence/resistive_thermal_plane.json) | `9b90c4b932de51906d2886b90dfe73e9ac9097c6` | 131 |
| [thermal_internal_face_heat.json](evidence/thermal_internal_face_heat.json) | `2d5cf6af770e5324413e4c754296972603707d36` | 306 |
| [unequal_capacity_contact_plane.json](evidence/unequal_capacity_contact_plane.json) | `b8b84fc1e54b5de41d91cd0c076a7f07591906da` | 195 |

Each record preserves its original reference, command and output unchanged. The source paths below are the current canonical package/test navigation, not a claim that these files were rerun on this checkout.

- [src/tensorlbm/thermal_common.py](../../../src/tensorlbm/thermal_common.py)
- [tests/test_thermal_common.py](../../../tests/test_thermal_common.py)

[Migration and original blob fingerprints](../../../docs/architecture/migrations/thermal-evidence-loose-file-retirement-2026-11-29.json).

Additional recorded round: [d3q7_contact_temperature_jump.json](evidence/d3q7_contact_temperature_jump.json), original revision `042dca78249d83305bd4a370a1c40f7493f85e47`, recorded 360 tests. Original result retained, not rerun here. [Follow-up ledger](../../../docs/architecture/migrations/thermal-concurrent-main-repair-2026-12-01.json).
