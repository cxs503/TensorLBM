# X133 — independent adversarial audit of X120

**Disposition:** `REQUEST_CHANGES`. X120 false accepts: **18/18**; X133 strict rejections: **18/18**.

## Scope and independence

- Reviewed commit: `50192d539fecfb1d746cd9ea0b5c93076cf7ed10`.
- Independently reconstructed run means, force series, hashes, pairwise rows, repeats, geometry and the synthetic probe from raw evidence.
- No production solver step, remote job, GPU job, or physical C_T accuracy claim.
- The same executor performed this review; no second model or human repeated it.

## Reproduction

- Runs: **12/12**; C_T samples: **720/720**; force samples: **720/720**.
- Pairwise rows: **20/20**; baseline repeats: **2/2**; synthetic rows: **5/5**.
- Maximum reproduced difference: **0.000e+00** (relative gate 1e-12, absolute gate 1e-15).

## Domain flow-through correction

| L | X120 FTT steps | domain FTT steps | correct/X120 | X120 warmup FTT | domain warmup FTT |
|---:|---:|---:|---:|---:|---:|
| 20 | 333.3333333 | 666.6666667 | 2 | 0.06 | 0.03 |
| 30 | 500 | 1000 | 2 | 0.04 | 0.02 |

The qualitative `未定常` classification is unchanged because both warmup values remain below two domain flow-through times.

## Predeclared evidence mutations

| id | class | X120 | X133 strict |
|---|---|:---:|:---:|
| M01 | unbound_force_mean | ACCEPT | REJECT |
| M02 | unbound_reference_area | ACCEPT | REJECT |
| M03 | unbound_flow_through | ACCEPT | REJECT |
| M04 | unbound_stationarity_warmup | ACCEPT | REJECT |
| M05 | unbound_stationarity_half_diff | ACCEPT | REJECT |
| M06 | unbound_stationarity_trend | ACCEPT | REJECT |
| M07 | unbound_field_value | ACCEPT | REJECT |
| M08 | unbound_geometry_value | ACCEPT | REJECT |
| M09 | unbound_repeat_force_delta | ACCEPT | REJECT |
| M10 | unbound_synthetic_hash | ACCEPT | REJECT |
| M11 | unbound_synthetic_count | ACCEPT | REJECT |
| M12 | unbound_synthetic_mass | ACCEPT | REJECT |
| M13 | unbound_job_provenance | ACCEPT | REJECT |
| M14 | unbound_run_prereg | ACCEPT | REJECT |
| M15 | unbound_scope_speed | ACCEPT | REJECT |
| M16 | bool_int_type_confusion | ACCEPT | REJECT |
| M17 | duplicate_json_key | ACCEPT | REJECT |
| M18 | markdown_drift | ACCEPT | REJECT |

## Free-slip semantic counterexample

- X120 mass-only contract: **True**.
- X120 reported free-slip activity: **True**.
- Exact free-slip operator changed populations on the X120 synthetic state: **0**.
- Exact specular contract for the wrong operator: **False**.
- Wrong-operator mass delta: **0.000e+00**.
- Wrong-operator maximum difference from the exact mirror map: **3.039e-01**.

## Severity-ranked findings

### X133-F1 — high_blocking — Domain flow-through is understated by 2x

Evidence: X120 stores L/u_in although the production streamwise domain has nx=2L; domain FTT is 2L/u_in. Warmup FTT is therefore 2x too large at both scales.

Remediation: Bind flow_through_steps to nx/u_in and recompute all stationarity metadata before H4/SP1 reuse.

### X133-F2 — high_blocking — Evidence validator leaves force, area, stationarity, geometry and field values unbound

Evidence: M01-M08 are accepted by X120 validate_payload; the strict reference rejects all eight.

Remediation: Recompute force_mean, denominator, stationarity triple, geometry and field hash from raw evidence.

### X133-F3 — high_blocking — Repeat, synthetic and provenance summaries are not validated

Evidence: M09-M14 are accepted by X120 validate_payload, including a fabricated job_id and false per-run preregistration flag.

Remediation: Validate repeat force deltas, synthetic hashes/counts/mass, job_id and per-run preregistration fields.

### X133-F4 — medium_blocking — Scope speed and boolean/integer type confusion are accepted

Evidence: M15 changes scope.u_in to 0.12 and M16 changes repeat=true to 1; X120 accepts both.

Remediation: Use exact typed schemas for scope and run metadata; do not coerce repeat with bool().

### X133-F5 — high_blocking — File-level --check accepts duplicate JSON keys and ignores Markdown drift

Evidence: M17 duplicate schema key and M18 Markdown tamper both yield target rc=0; strict file validation rejects both.

Remediation: Parse with duplicate-key rejection and compare checked-in Markdown to the validated renderer output.

### X133-F6 — high_blocking — Free-slip contract checks mass only, not specular reflection

Evidence: A masked reverse population permutation conserves mass and receives contract_pass=true from X120, but differs from the exact D3Q19 mirror map. On X120's direction-independent synthetic perturbation, the exact free-slip operator changes zero populations relative to the x-only reference, so reported activity comes from omitting the original lateral boundary.

Remediation: Use a direction-dependent synthetic state and check the exact mirror map or an equivalent tangential-momentum/normal-reversal invariant, not mass alone.

## Checks not run

- production solver rerun
- remote or GPU computation
- main-anchor experimental C_T comparison
- full repository test suite
- independent second-model review

## Overstated claims avoided

- No physical boundary-sensitivity bound is claimed.
- No archived C_T is claimed stationary or experimentally accurate.
- The X120 qualitative non-stationary classification is not reversed.

## Reproduction commands

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x133_x120_adversarial_audit.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x133_test_x120_adversarial_audit.py
```

`--check` writes deterministic JSON/Markdown evidence and exits 1 while the reviewed X120 defect is present.

Status: pending independent review.
