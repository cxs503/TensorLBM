# Production GEMM provenance gate adversarial audit

**Task key:** `theme-siteadapt-1230-0911-83`

**Reviewed commit:** `b37c1698d2c8e98265024b2548253af83cf4b57a`

**Reviewed evidence SHA-256:** `3ac42d6a23d4cff59e66695aca44c8f8b03a1227438a241a3ecc6a5e81e30584`

**Disposition:** request changes to the reviewed gate; strict replacement supplied. Pending independent review.

## 1. Question and method

The reviewed gate validates backend provenance for the SUBOFF production fast paths. This audit independently reconstructed its JSON-check path, predeclared 20 evidence mutations, measured the old validator, and applied a strict validator bound to raw force-history bytes, source-commit file bytes, canonical anchors, and kernel-event semantics.

The strict gate rejects duplicate JSON keys and non-finite constants, requires exact schemas and types, recomputes force-history SHA-256 values, verifies the source commit against four subject files with `git show`, pairs native calls with returns, checks dispatcher `ok` semantics, and requires zero-error comparisons to have identical cross-backend hashes.

## 2. Results

| Metric | Value |
|---|---:|
| Predeclared mutations | 20 |
| Old-gate false accepts | 18 |
| Old-gate rejects | 2 |
| Old-gate crashes | 0 |
| Strict-gate rejections | 20 |
| Legal controls accepted | 4/4 |

| Mutation | Old gate | Strict gate | Strict errors |
|---|---|---:|---:|
| `force_value_finite_drift` | accept | reject | 1 |
| `force_step_drift` | accept | reject | 2 |
| `force_hash_rebound` | accept | reject | 2 |
| `source_commit_forged` | accept | reject | 5 |
| `source_commit_nonhex` | accept | reject | 2 |
| `extra_root_claim` | accept | reject | 1 |
| `extra_arm_claim` | accept | reject | 1 |
| `versions_extra_key` | accept | reject | 1 |
| `config_extra_key` | accept | reject | 1 |
| `config_type_coercion` | accept | reject | 1 |
| `zero_error_with_distinct_state_hash` | accept | reject | 2 |
| `dispatch_ok_flags_forged` | accept | reject | 2 |
| `native_pid_not_worker` | reject | reject | 4 |
| `native_return_unpaired` | reject | reject | 2 |
| `worker_rank_drift` | accept | reject | 1 |
| `disabled_force_drift` | accept | reject | 1 |
| `mutation_row_extra_claim` | accept | reject | 1 |
| `duplicate_json_key` | accept | reject | 1 |
| `nonfinite_json_constant` | accept | reject | 1 |
| `comparison_extra_claim` | accept | reject | 1 |

## 3. Findings

1. **High — force-history integrity was not recomputed.** Finite value drift, step-index drift, and a consistently rebound force hash were accepted by the old gate. The strict gate recomputes the array hash and checks the preregistered canonical anchor.
2. **High — source provenance was length-checked but not bound.** Forged and non-hex 40-character commits with recomputed run ids were accepted. The strict gate requires lowercase hex and verifies each subject file bytes at that commit.
3. **High — comparison summaries were self-asserted.** A distinct final-state hash could coexist with a zero-error, bitwise comparison. The strict gate requires exact zero, bitwise flags, equal hashes, and canonical state anchors.
4. **Medium — event semantics were incomplete.** Dispatcher `ok` flags, native pid membership, call/return pairing, and worker ranks were not fully checked. The strict gate validates all four.
5. **Medium — schema and JSON ambiguity were open.** Extra claim keys, type coercion, duplicate keys, and non-finite constants were accepted. The strict gate fails closed.

## 4. Controls and checks

Four serialization-only controls (canonical, sorted keys, pretty whitespace, ASCII escaping) are accepted by the strict gate. The canonical bundle has zero strict errors. The mutation campaign is generated from the preregistration file. One schema-driven mutation-name correction was committed before any outcome was computed; no outcome was used to add or remove mutations.

## 5. Limitations and error judgment

Raw final-state arrays are not present in the reviewed JSON, so final-state byte recomputation is **not_run**; hash anchors and cross-arm equality are checked instead. The SRES object is also absent, so force/SRES equality remains a stored boolean. No physical error against an experimental reference is evaluated; the answer to “within 3% of benchmark” is **not applicable** to this evidence-integrity audit. No engineering acceptance is claimed.

## 6. Reproduction

```bash
PYTHONPATH=src python3 tools/theme_siteadapt_1230_0911_83_production_gemm_gate_audit.py --audit
PYTHONPATH=src python3 tools/theme_siteadapt_1230_0911_83_production_gemm_gate_audit.py --check
PYTHONPATH=src python3 tools/theme_siteadapt_1230_0911_83_production_gemm_gate_audit.py --mutation force_value_finite_drift
```
