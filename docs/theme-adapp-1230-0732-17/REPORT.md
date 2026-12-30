# T10 mixed-precision AD evidence-integrity audit

## Scope and independence

The original T10 checker trusts stored `pass` and `gates_passed` fields. This audit reconstructs the acceptance path, mutates the archived real artifact, and recomputes every metric from raw gradients. It is an executor-side adversarial review, not an independent-model engineering verification; independent review remains pending.

## Method

The strict verifier rejects duplicate JSON keys and non-finite constants, enforces the exact T10 schema and types, checks forward-loss equality, recomputes FP32/BF16/FD relative-L2 errors, and recomputes all eight predeclared gates. Twenty mutations were declared before running the audit. Four semantically equivalent JSON layouts are legal controls.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-0732-17_t10_evidence_audit.py --out docs/theme-adapp-1230-0732-17
PYTHONPATH=src python3 tools/theme-adapp-1230-0732-17_t10_evidence_audit.py --check docs/theme-adapp-1230-0019-40/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0732-17_t10_evidence_audit.py
```

## Results

| quantity | result |
|---|---:|
| legacy false accepts | 20/20 |
| legacy crashes | 0 |
| strict mutation rejections | 20/20 |
| strict legal-control acceptances | 4/4 |
| maximum recomputed metric difference | 0.000e+00 |
| maximum forward-loss difference | 0.000e+00 |

### Recomputed metrics

| steps | rel_fp32 | rel_bf16 | rel_fd |
|---:|---:|---:|---:|
| 20 | 5.260367112985e-08 | 2.153089835309e-03 | 4.815555699440e-07 |
| 40 | 1.166190581248e-07 | 4.237442974362e-03 | 6.685403543869e-07 |

### Mutation outcomes

| mutation | legacy accepted | strict rejected | strict error |
|---|:---:|:---:|---|
| bf16_gradient_drift | true | true | EvidenceError |
| fp32_gradient_drift | true | true | EvidenceError |
| fp64_gradient_drift | true | true | EvidenceError |
| fd_gradient_drift | true | true | EvidenceError |
| rel_bf16_forged | true | true | EvidenceError |
| rel_fp32_forged | true | true | EvidenceError |
| rel_fd_forged | true | true | EvidenceError |
| nonfinite_gradient | true | true | EvidenceError |
| infinite_gradient | true | true | EvidenceError |
| loss_mismatch | true | true | EvidenceError |
| missing_row | true | true | EvidenceError |
| duplicate_row | true | true | EvidenceError |
| bool_steps | true | true | EvidenceError |
| float_steps | true | true | EvidenceError |
| wrong_params | true | true | EvidenceError |
| relaxed_threshold | true | true | EvidenceError |
| extra_gate_flag | true | true | EvidenceError |
| extra_root_key | true | true | EvidenceError |
| wrong_task_key | true | true | EvidenceError |
| duplicate_pass_key | true | true | EvidenceError |

## Limitations

- The original artifact does not embed a source hash; source provenance is not proven by this audit.
- The artifact stores final FD gradients but not the plus/minus perturbed losses, so FD derivative provenance is not independently recomputed.
- The audit independently recomputes evidence arithmetic but is not an independent-model engineering verification.
- No new solver rollout was run; numerical values come from the archived real T10 artifact.

## Disposition

Request changes to the original evidence checker: replace summary-only acceptance with the strict verifier delivered here. The numerical T10 result is not re-judged as engineering-usable; that requires independent verification against the preregistered scenario acceptance card.
