# T04 multi-node fast-path request-form diagnosis

tool: `theme-siteadapt-1230-1136-47_multinode_diag` v1.0.0 (schema tensorlbm.siteadapt.t04.multinode_diag.v1)

jobs covered: 5

## Diagnosis table

| job_id | campaign | nodes | cpus_per_node | total_cores | waited_s | wall_s | rc | outcome | node_hours | dequeued |
|---|---|---|---|---|---|---|---|---|---|---|
| mnsc3_1n | C3-LS-MN-SCALE3 | 1 | 592 | 592 | 5983.4 | 5983.4 | null | not_available_queue_timeout | null | NO |
| mnsc3_2n | C3-LS-MN-SCALE3 | 2 | 592 | 1184 | 5975.2 | 5975.2 | null | not_available_queue_timeout | null | NO |
| mnsc3_4n | C3-LS-MN-SCALE3 | 4 | 592 | 2368 | 5983.2 | 5983.2 | null | not_available_queue_timeout | null | NO |
| mnr3a_17 | MN-R3 | 2 | 296 | 592 | 935.4 | 968.7 | 0 | p2_equal_exposed | 0.5382 | yes |
| mnr3a_4 | MN-R3 | 2 | 256 | 512 | 61.1 | 88.9 | 255 | probe | 0.0494 | yes |

## Root cause

**Supported.** total-core-count placed in the per-node field. Maximum per-node core count that ever dequeued: 296.

| never-dequeued job | cpus_per_node | equals total of | exceeds max dequeued per-node |
|---|---|---|---|
| mnsc3_1n | 592 | mnr3a_17 | 296 |
| mnsc3_2n | 592 | mnr3a_17 | 296 |
| mnsc3_4n | 592 | mnr3a_17 | 296 |

## Corrected request forms

| target_nodes | intended_total | cpus_per_node | total_cores | capacity_per_node | integer_split | feasible |
|---|---|---|---|---|---|---|
| 1 | 592 | 592 | 592 | 296 | yes | NO |
| 2 | 592 | 296 | 592 | 296 | yes | yes |
| 4 | 592 | 148 | 592 | 296 | yes | yes |
