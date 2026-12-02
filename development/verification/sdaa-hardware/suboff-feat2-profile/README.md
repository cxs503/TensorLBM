# Frozen SUBOFF SDAA profiling cohort

These ten private profiling/microbenchmark/optimization diagnostics retain their **exact original bytes**. They refer to the historical checkout `/root/TensorLBM_feat2`, SDAA runtime and (where used) the then-current `benchmarks/pending/suboff_re1000` case. That historical benchmark path is no longer tracked on main; the current verified-folder path is separate. Do not substitute current source or hardware, or treat these scripts as maintained launchers.

No numerical or hardware run was performed during this archive migration. The original machine and SDAA backend are unavailable; only syntax, path invariance and tracked dependency closure were verified. Sibling imports stay in the same directory. Original hardcoded paths and historical usage strings were deliberately not rewritten.

| Archived script | Original path at source revision |
| --- | --- |
| [_suboff_collide_bench.py](_suboff_collide_bench.py) | [original _suboff_collide_bench.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_collide_bench.py) |
| [_suboff_component_bench.py](_suboff_component_bench.py) | [original _suboff_component_bench.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_component_bench.py) |
| [_suboff_e2e_opt.py](_suboff_e2e_opt.py) | [original _suboff_e2e_opt.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_e2e_opt.py) |
| [_suboff_fast_step.py](_suboff_fast_step.py) | [original _suboff_fast_step.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_fast_step.py) |
| [_suboff_gemm_bench.py](_suboff_gemm_bench.py) | [original _suboff_gemm_bench.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_gemm_bench.py) |
| [_suboff_microbench.py](_suboff_microbench.py) | [original _suboff_microbench.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_microbench.py) |
| [_suboff_ops_profile.py](_suboff_ops_profile.py) | [original _suboff_ops_profile.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_ops_profile.py) |
| [_suboff_profile.py](_suboff_profile.py) | [original _suboff_profile.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_profile.py) |
| [_suboff_stepbreak.py](_suboff_stepbreak.py) | [original _suboff_stepbreak.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_stepbreak.py) |
| [_suboff_stream_bench.py](_suboff_stream_bench.py) | [original _suboff_stream_bench.py](https://github.com/cxs503/TensorLBM/blob/65a7b903325c2f4b84f94f59ea2acb66a3b354aa/scripts/_suboff_stream_bench.py) |

The original revision is `65a7b903325c2f4b84f94f59ea2acb66a3b354aa`. See the [migration ledger](../../../../docs/architecture/migrations/suboff-feat2-profiling-archive-2026-12-01.json) for individual Git objects, SHA-256, modes and dependency scans.

The extant documented e2e launcher, monitor, detached launcher and progress script remain at their original paths. This is an archival handoff, not a replacement of a supported command.
