# Installed-wheel runtime inventory audit

## Scope

A real wheel is built from the current checkout and extracted into clean installation roots. The companion provenance gate is compared with a strict reverse-inventory gate under clean, source-shadow, and ten predeclared artifact mutations.

## Controls

| control | companion gate | strict gate |
|---|---:|---:|
| clean wheel | PASS | PASS |
| source shadow | FAIL | FAIL |

## Predeclared mutations

| mutation | severity | companion result | strict result | predeclaration matched |
|---|---|---:|---:|---:|
| `extra_python_module` | high | PASS | FAIL | True |
| `extra_package_data` | high | PASS | FAIL | True |
| `extra_legacy_pyc` | high | PASS | FAIL | True |
| `expected_file_symlink` | high | PASS | FAIL | True |
| `missing_runtime_file` | high | FAIL | FAIL | True |
| `modified_runtime_file` | high | FAIL | FAIL | True |
| `wheel_path_traversal` | critical | FAIL | FAIL | True |
| `duplicate_wheel_member` | high | PASS | FAIL | True |
| `wheel_symlink_member` | high | FAIL | FAIL | True |
| `extra_symlink_directory` | high | PASS | FAIL | True |

Declared companion false accepts reproduced: 4/4.

Strict rejections: 10/10.

## Interpretation

The companion gate compares only files listed by the wheel. It therefore accepts extra Python modules, package data, legacy bytecode, and same-content symlinks when all listed files still match. The strict gate adds the reverse comparison and rejects those cases while preserving the clean-wheel control.

This is a software provenance audit, not a scientific flow-field validation. No figure is included because the artifact is an evidence table rather than a field-simulation result. Engineering acceptance remains pending independent verification.

## Reproduction

```bash
python benchmarks/theme-siteadapt-1230-0507-57_wheel_inventory_audit.py \
  --output docs/theme-siteadapt-1230-0507-57/results.json \
  --markdown docs/theme-siteadapt-1230-0507-57/README.md
```
