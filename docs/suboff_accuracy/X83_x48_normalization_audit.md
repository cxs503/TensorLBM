# X83 — X48 normalization-contract adversarial audit

## 1. Case and frozen criteria

X48 converts fast-path force histories to protocol C_T using `u_in`, `rho0`, `L`, `r_over_l`, and a frozen WSA reference. The audit asks whether those normalization inputs are bound to independent production sources or merely used consistently inside X48.

Acceptance requires 4/4 real X48 baselines to reproduce, Decimal C_T recomputation within `1e-12` relative error, at least 6 predeclared mutation classes falsely accepted by X48, and zero X83 acceptance or crash across all mutation classes.

## 2. Method

The tool pins the X48 evidence, X48 implementation, production configuration sources, and reference JSON by SHA-256. It derives `u_in`, `rho0`, `Re`, `eps`, and the float32 geometry ratio from the production source AST, then replays each embedded force history. Decimal arithmetic independently recomputes tail C_T, C_D, and the area ratio. Fourteen single-field mutations probe normalization values, strict typing, reference identity, and relaxation-time bookkeeping.

## 3. Baseline results

| case | saved X48 | rerun X48 | X83 contract | C_T | Decimal C_T rel err | C_D rel err | area-ratio rel err |
|---|---:|---:|---:|---:|---:|---:|---:|
| L12_uniform | True | True | True | 4.27826234211821 | 2.076e-16 | 0.000e+00 | 0.000e+00 |
| L12_rest | True | True | True | 4.26195686814563 | 0.000e+00 | 1.208e-16 | 0.000e+00 |
| L20_uniform | True | True | True | 2.31860873000467 | 1.915e-16 | 1.111e-16 | 1.915e-16 |
| L20_rest | True | True | True | 2.29182536262529 | 1.938e-16 | 0.000e+00 | 1.915e-16 |

Baseline: **4/4 pass**; maximum Decimal C_T relative error **2.076e-16**; maximum rerun C_T relative error **0.000e+00**.

## 4. Mutation results

| mutation | severity | X48 false-pass cases | coefficient-drift cases | X83 rejected | X83 crashes |
|---|---|---:|---:|---:|---:|
| u_in_x2 | high | 4/4 | 4/4 | 4/4 | 0 |
| rho0_x2 | high | 4/4 | 4/4 | 4/4 | 0 |
| r_over_l_x2 | high | 4/4 | 4/4 | 4/4 | 0 |
| L_plus_0p01 | high | 4/4 | 4/4 | 4/4 | 0 |
| L_string_plus_0p01 | medium | 4/4 | 4/4 | 4/4 | 0 |
| wsa_plus_1pct | high | 4/4 | 4/4 | 4/4 | 0 |
| reference_length_plus_1pct | high | 4/4 | 4/4 | 4/4 | 0 |
| ct_ref_plus_1pct | medium | 4/4 | 0/4 | 4/4 | 0 |
| source_hash_zero | medium | 4/4 | 0/4 | 4/4 | 0 |
| source_path_swap | medium | 4/4 | 0/4 | 4/4 | 0 |
| u_in_string_x2 | medium | 4/4 | 4/4 | 4/4 | 0 |
| r_over_l_plus_1ppm | medium | 4/4 | 4/4 | 4/4 | 0 |
| tau_plus_0p01 | medium | 4/4 | 0/4 | 4/4 | 0 |
| re_x2 | medium | 4/4 | 0/4 | 4/4 | 0 |

Summary: X48 falsely accepted **14/14** mutation classes; **9/14** produced coefficient drift in every case. X83 rejected **14/14** with **0** crashes.

### Highest-impact reproduced examples

| mutation | case | C_T drift (%) | C_D drift (%) | area-ratio drift (%) | anchor-error drift (pp) |
|---|---|---:|---:|---:|---:|
| u_in_x2 | L12_uniform | -75.000000000 | -75.000000000 | 0.000000000 | -102120.594548952 |
| rho0_x2 | L12_uniform | -50.000000000 | -50.000000000 | 0.000000000 | -68080.396365968 |
| r_over_l_x2 | L12_uniform | 0.000000000 | -50.000000000 | 100.000000000 | 0.000000000 |
| L_plus_0p01 | L12_uniform | -0.166458565 | -0.166458565 | 0.000000000 | -226.651301094 |
| wsa_plus_1pct | L12_uniform | -0.990099010 | 0.000000000 | -0.990099010 | -1348.126660712 |
| reference_length_plus_1pct | L12_uniform | 2.010000000 | 0.000000000 | 2.010000000 | 2736.831933912 |

## 5. Findings and disposition

- **High — C_T normalization is not independently bound.** Doubling `u_in` or `rho0`, increasing WSA, increasing reference length, or making a small rounded-grid-preserving `L` change leaves every X48 integrity check passing while C_T drifts. The coefficient identity is therefore necessary but not sufficient.
- **High — piDL normalization is not independently bound.** `r_over_l` can be doubled or perturbed; X48 recomputes both C_D and the area ratio from the same drifted value and passes the identity.
- **Medium — reference provenance is recorded, not enforced.** A zeroed source hash, swapped source path, changed C_T reference, or changed reference value is accepted by X48.
- **Medium — production bookkeeping is outside X48.** Inconsistent `tau`, `Re`, and numeric-string coercions are accepted.
- **Disposition:** request changes before X48 is used as a standalone C_T evidence gate. X83 demonstrates a fail-closed contract wrapper; independent review is pending.

## 6. Error judgment and limitations

The baseline Decimal recomputation is an arithmetic identity check, not a SUBOFF accuracy result. Whether any C_T is within 3% of the experimental anchor is **not evaluated** because these archived micro-smokes are not stationary and are not main-anchor predictions. No field cloud is produced because no field solution is generated.

The original stdout text is not embedded in X48 evidence; the audit reconstructs the documented `.6e` serialization from embedded `.7e` rows. The pinned JSON binds the embedded SRES and force rows, but coordinated replacement of the whole evidence file requires a reviewed hash update. No solver step, remote job, stationarity analysis, or physical validation was performed.

## 7. Reproduction

```bash
python3 tools/suboff_accuracy/x83_x48_normalization_audit.py \
  --output docs/suboff_accuracy/X83_x48_normalization_audit.json \
  --markdown docs/suboff_accuracy/X83_x48_normalization_audit.md
python3 tools/suboff_accuracy/x83_x48_normalization_audit.py \
  --output docs/suboff_accuracy/X83_x48_normalization_audit.json --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x83_test_x48_normalization_audit.py
```
