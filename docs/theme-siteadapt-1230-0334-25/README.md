# Installed-wheel isolation audit

## Scope

A real wheel is built from the current checkout and extracted into a clean installation root. The legacy numerical smoke and the new provenance gate are then run against the installed package and against a source-tree shadow.

## Results

| control | numerical smoke | provenance gate |
|---|---:|---:|
| installed wheel | 4/4 PASS | 6/6 PASS |
| source shadow | 4/4 PASS | 4/6 (FAIL closed) |

The source-shadow control imports `tensorlbm` from `source_checkout` while the legacy smoke still reports 4/4 PASS. The new gate rejects that control and preserves the numerical smoke result as evidence.

Wheel runtime files matched byte-for-byte: 1607/1607.

## Predeclared mutations

| mutation | severity | validator rejected | replay rejected | first replay mismatch |
|---|---|---:|---:|---|
| `tensorlbm_origin_class` | high | True | True | $.packages.tensorlbm.origin_class: 'expected_distribution' != 'source_checkout' |
| `tensorlbm_origin_hash` | high | False | True | $.packages.tensorlbm.origin_sha256: '401abb16d124c0207921e968495fe58480669008dbe0581781f0e251f149c93a' != '001abb16d124c0207921e968495fe58480669008dbe0581781f0e251f149c93a' |
| `tensorlbm_version` | high | True | True | $.packages.tensorlbm.version: '0.3.0' != '0.0.0' |
| `tensorlbm_file_listing` | high | True | True | $.packages.tensorlbm.module_listed_by_distribution: True != False |
| `tensorlbm_editable` | high | True | True | $.packages.tensorlbm.editable_install: False != True |
| `torch_origin` | high | True | True | $.packages.torch.origin_class: 'expected_distribution' != 'source_checkout' |
| `numpy_origin` | high | True | True | $.packages.numpy.origin_class: 'expected_distribution' != 'source_checkout' |
| `pythonpath_shadow` | high | True | True | $.environment.pythonpath_shadow_count: 0 != 1 |
| `sys_path_shadow` | high | True | True | $.environment.sys_path_shadow_count: 0 != 1 |
| `cwd_shadow` | medium | True | True | $.environment.cwd_shadow: False != True |
| `thread_environment` | medium | True | True | $.environment.thread_environment.OMP_NUM_THREADS: '1' != '2' |
| `wheel_hash` | high | True | True | $.execution.wheel_sha256: '2d46fe7f07b048d984ce342d03567c4459db203d0ab5e5dcf26641982f7a5b48' != '0d46fe7f07b048d984ce342d03567c4459db203d0ab5e5dcf26641982f7a5b48' |
| `wheel_mismatch` | high | True | True | $.wheel_match.matched_runtime_files: 1607 != 1606 |
| `smoke_numerics` | high | True | True | $.smoke.checks[2].metrics.relative_max_error: 1.7935364305017586e-16 != 2e-12 |
| `overall` | high | True | True | $.summary.overall: 'PASS' != 'FAIL' |
| `check_status` | high | True | True | $.checks[0].status: 'PASS' != 'FAIL' |

Rejected: 16/16.

## Reproduction

```bash
python benchmarks/theme-siteadapt-1230-0334-25_wheel_isolation_audit.py \
  --output docs/theme-siteadapt-1230-0334-25/results.json \
  --markdown docs/theme-siteadapt-1230-0334-25/README.md
```

## Limitations

This is a software provenance and compatibility audit, not a scientific validation of a flow field. No figure is included because the artifact is an evidence table rather than a field-simulation result. The validator is not a cryptographic signature; the audit binds the report to a fresh wheel build, file hashes, and the current commit.
