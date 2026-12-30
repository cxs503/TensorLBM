# T10 GEMM evidence-gate adversarial audit

**DONE — implementation complete, pending independent verification — 6 legacy false accepts, 12/12 strict rejections**

## 1. Case introduction

The T10 GEMM/eager equivalence bundle is a prerequisite for SUBOFF fast-path selection and for keeping numerical-path error out of the resistance error budget. This review audits the evidence gate, not the physical drag prediction.

The frozen case is FP64 D3Q19 with grid `[8, 10, 20]`, 20 steps, relaxation time 0.8, density 1.0, inlet speed 0.08, soft-sphere radius 2.3, epsilon 0.02, seed 23, and dispatcher backends `torch` and `smallk`. The unit of analysis is one archived evidence bundle.

Reviewed artifacts:

- legacy implementation and verifier commit `9148526c90ff8e2f3f5e30060f3304e163bf1b9a`;
- archived evidence `docs/theme_siteadapt_1230_0003_31/results.json`, SHA-256 `fbce925cf1da0caa06a8099e31352a4ea7285d3acc9d6e81e738dcaac6eedecb`;
- audit implementation commit `232a43baf9214fe61fb95a065479a0267b54c939`;
- machine-readable audit `docs/theme-siteadapt-1230-0716-11/results.json`.

## 2. Method

The predeclared plan compared the current verifier plus default JSON parser against a strict wrapper. The wrapper adds six controls: duplicate-key rejection, non-finite-token rejection, exact root keys, type-sensitive frozen metadata, runtime binding, and independent recomputation of the deterministic small-K probe.

Twelve mutations were evaluated once each. Four legal controls checked that hardening did not reject equivalent valid representations. The probe was recomputed three times. No numerical tolerance was changed.

Environment recorded by the audit: Python `3.11.6`, torch `2.7.1`, threads `1`. Source bindings cover five files, including the legacy verifier, its numerical case, the GEMM dispatcher, the small-K kernel, and this audit.

## 3. Results

The legacy gate falsely accepted **6/12** mutations and crashed on **0**. The strict gate rejected **12/12** mutations, accepted none, and crashed on **0**.

| Mutation | Legacy | Strict | Strict rejection reason |
|---|---|---|---|
| duplicate_all_pass_raw | ACCEPT | reject | duplicate JSON key: all_pass |
| extra_root_claim | ACCEPT | reject | evidence root has invalid or extra keys |
| case_steps_float | ACCEPT | reject | case does not exactly match the frozen FP64 case types and values |
| case_rho0_bool | ACCEPT | reject | case does not exactly match the frozen FP64 case types and values |
| probe_summary_drift | ACCEPT | reject | smallk_probe does not match independent recomputation |
| probe_shape_float | ACCEPT | reject | smallk_probe.calls[0].shape has invalid types |
| schema_version_float | reject | reject | schema_version is unsupported |
| threshold_changed | reject | reject | threshold_max_rel does not match the frozen threshold |
| history_perturbed | reject | reject | backends.torch.comparisons_vs_eager.split.cd.max_abs does not match the archived histories |
| source_hash_changed | reject | reject | source hash mismatch for src/tensorlbm/gemm_step.py |
| nonfinite_threshold_raw | reject | reject | non-finite JSON constant: NaN |
| missing_root_key | reject | reject | evidence root has invalid or extra keys |

Legal controls:

| Control | Strict result |
|---|---|
| archived | ACCEPT |
| json_roundtrip | ACCEPT |
| reordered_root | ACCEPT |
| explicit_sources | ACCEPT |

The deterministic probe recomputation produced `1` unique result across `3` runs, was bitwise stable, and matched the archive exactly. The real probe records zero error; the audit therefore used a `1e-12` summary drift rather than treating zero error as a forgery.

## 4. Figures

No field contour or physical comparison curve is provided because this task performs no flow simulation and produces no physical field. The acceptance matrix above is the appropriate result figure for an evidence-gate audit. Adding a decorative plot would imply physical evidence that was not generated.

## 5. Adversarial findings and limitations

### Severity-ranked findings

1. **High — ambiguous raw JSON accepted.** A duplicate `all_pass` key with values `false` then `true` is accepted by the legacy CLI because default `json.loads` keeps the last value. This permits two readers to disagree on the evidence.
2. **High — probe summary trusted without recomputation.** Changing a real zero probe metric to `1e-12` remains acceptable to the legacy gate. The strict gate recomputes the deterministic probe and rejects the drift.
3. **Medium — unsupported root claims accepted.** An added `engineering_acceptance: PASS` field is ignored by the legacy verifier. The strict gate enforces the exact root schema.
4. **Medium — frozen-case type coercion accepted.** `steps: 20.0` and `rho0: true` compare equal to the frozen values under Python equality. The strict gate compares canonical JSON types and values.
5. **Medium — probe shape type coercion accepted.** A float shape component compares equal to the expected integer. The strict gate rejects it.
6. **Positive control — existing numerical checks remain useful.** The legacy gate already rejects the schema-version float, changed threshold, perturbed history, changed source hash, non-finite value after parsing, and missing root key.

### Independence and scope

The executor shares the model family of the earlier T10 implementation and audit. This is development-side adversarial evidence, not independent model-family engineering verification. The strict probe check is runtime-bound; archived evidence must be checked in the recorded runtime or regenerated. This software audit does not replace professional review or sign-off for ship safety.

### Checks not run

- Large-grid or production SUBOFF runs.
- Physical drag accuracy or comparison to experiment.
- Performance, NUMA, or multi-node behavior.
- Other instruction sets, BLAS implementations, or torch builds.
- Filesystem adversaries such as symlink swapping during a check.

### Overstated claims

The legacy documentation calls its verifier strict, but the demonstrated raw-JSON and type-coercion counterexamples limit that claim to its predeclared in-memory mutation set. Neither the legacy nor this audit establishes engineering acceptability or physical validity.

## 6. Error judgment and disposition

A physical reference is not part of this software audit, so the question “是否 <3%” is **not applicable**. The predeclared software criteria were: at least 5 legacy false accepts, 0 legacy crashes, 0 strict accepts, 0 strict crashes, 4/4 legal controls accepted, and exact stable probe recomputation. Observed values were 6, 0, 0, 0, 4/4, and exact/stable.

**Disposition: request changes.** Use the strict wrapper for machine acceptance of this evidence class; retain the legacy verifier as the numerical contract. Independent review remains pending.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0716-11_gemm_gate_audit.py --out docs/theme-siteadapt-1230-0716-11/results.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0716-11_gemm_gate_audit.py --check docs/theme_siteadapt_1230_0003_31/results.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0716-11_gemm_gate_audit.py --verify-audit docs/theme-siteadapt-1230-0716-11/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-siteadapt-1230-0716-11_gemm_gate_audit.py
```

Test evidence: 48 new tests passed; 45 legacy GEMM tests passed; 43 legacy evidence-audit tests passed. Each suite reported one third-party deprecation warning. Exit codes were 0.

## Resource use

Wall clock was approximately four minutes at report time. Tool invocations were approximately 53, including parallel subcalls. Remote jobs: 0; remote node-hours: 0. The only computation was the tiny deterministic probe and pytest.
