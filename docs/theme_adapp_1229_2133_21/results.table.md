| id | world | dtype | sdf | form | ckpt | rel loss | rel fx max | rel grad max | archived 1e-6 | gate | halo calls | halo bytes | verdict |
|---|---:|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| fp64_w2_split | 2 | float64 | float64 | split | false | 2.733e-16 | 1.263e-15 | 5.398e-16 | - | pass | ok | ok | PASS |
| fp64_w4_split | 4 | float64 | float64 | split | false | 5.466e-16 | 1.083e-15 | 1.253e-15 | - | pass | ok | ok | PASS |
| fp64_w2_split_ckpt | 2 | float64 | float64 | split | true | 2.733e-16 | 1.263e-15 | 5.398e-16 | - | pass | ok | ok | PASS |
| fp64_w4_split_ckpt | 4 | float64 | float64 | split | true | 5.466e-16 | 1.083e-15 | 1.253e-15 | - | pass | ok | ok | PASS |
| fp64_w2_packed | 2 | float64 | float64 | packed | false | 4.099e-16 | 5.413e-16 | 6.265e-16 | - | pass | ok | ok | PASS |
| fp64_w4_packed | 4 | float64 | float64 | packed | false | 4.099e-16 | 7.217e-16 | 6.265e-16 | - | pass | ok | ok | PASS |
| fp64_w8_split | 8 | float64 | float64 | split | false | 2.733e-16 | 7.217e-16 | 4.177e-16 | - | pass | ok | ok | PASS |
| fp64_w16_split | 16 | float64 | float64 | split | false | 2.733e-16 | 9.021e-16 | 6.265e-16 | - | pass | ok | ok | PASS |
| fp32_w2_split | 2 | float32 | float64 | split | false | 1.930e-07 | 3.099e-07 | 2.453e-07 | true | pass | ok | ok | PASS |
| fp32_w4_split | 4 | float32 | float64 | split | false | 9.650e-08 | 5.110e-07 | 8.854e-08 | true | pass | ok | ok | PASS |
| fp32_w2_packed_ckpt | 2 | float32 | float64 | packed | true | 5.790e-07 | 1.016e-06 | 9.427e-07 | false | pass | ok | ok | PASS |
| fp32_w4_packed | 4 | float32 | float64 | packed | false | 2.895e-07 | 1.121e-06 | 4.694e-07 | false | pass | ok | ok | PASS |
| fp32_w8_split | 8 | float32 | float64 | split | false | 0.000e+00 | 6.231e-07 | 8.569e-08 | true | pass | ok | ok | PASS |
| fp32_w16_split_ckpt | 16 | float32 | float64 | split | true | 9.650e-08 | 3.441e-07 | 1.330e-07 | true | pass | ok | ok | PASS |

| invalid contract | expected | pass | detail |
|---|---|---|---|
| sharded_rollout_solver_eager | ValueError | pass | sharded_rollout supports only solver='gemm'; the eager step has no halo-aware sl |
| run_rank_solver_eager_before_group | ValueError before rendezvous | pass | the sharded rollout supports only solver='gemm'; got solver='eager' elapsed=0.00 |
| entrypoint_solver_eager | nonzero rc < 20 s | pass | rc=1 4.67s |
| entrypoint_local_world_size_mismatch | nonzero rc, message | pass | rc=1 |
| entrypoint_node_cpus_indivisible | nonzero rc, message | pass | rc=1 |
| entrypoint_zero_local_ranks | nonzero rc, message | pass | rc=1 |
| entrypoint_missing_rank | nonzero rc, message | pass | rc=1 |
| entrypoint_bad_master_port | nonzero rc | pass | rc=1 |
