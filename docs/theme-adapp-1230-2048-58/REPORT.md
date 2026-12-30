# theme-adapp-1230-2048-58: T10 historical-source provenance audit

## 1. Case and evidence scope

The audited artifact is the 20/40-step SUBOFF bare-hull AD comparison at L=12, Re=1000, with four shape parameters. The forward is FP64; the FP32 and BF16 backward arms are compared with the FP64 gradient. The archived payload is real evidence, but this audit runs no new solver rollout.

| item | value |
|---|---|
| pinned source commit | `4a9a2ef3d01c84afcc87972508a74fc4fa58a4b7` |
| historical source blobs matched | 17/17 |
| current-tree source files matched | 14/17 |
| current-tree source files drifted | 3 |

## 2. Method

The new gate reads each pinned source file as a git blob at the fixed commit, recomputes its SHA-256, verifies the archived payload and environment sidecars, and independently recomputes all six relative-L2 metrics. Current-tree hashes are reported only as diagnostics. Twelve mutations were declared before running the audit; four semantically equivalent JSON layouts are legal controls.

Reproduce:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-2048-58_t10_historical_source_gate.py --check docs/theme-adapp-1230-1734-23/bundle.json
PYTHONPATH=src python3 tools/theme-adapp-1230-2048-58_t10_historical_source_gate.py --audit --output-dir docs/theme-adapp-1230-2048-58
PYTHONPATH=src python3 -m pytest -q tests/test-theme-adapp-1230-2048-58_t10_historical_source_gate.py
```

## 3. Calculation results

| quantity | result |
|---|---:|
| old current-tree gate accepts canonical | false |
| old gate detail | `EvidenceError: source hash mismatch: src/tensorlbm/suboff_ad.py` |
| mutation rejections | 12/12 |
| legal-control acceptances | 4/4 |
| independent metric comparisons | 6 |
| maximum independent metric difference | 1.323e-23 |

### Recomputed archived metrics

| steps | rel_fp32 | rel_bf16 | rel_fd |
|---:|---:|---:|---:|
| 20 | 5.260367112985e-08 | 2.153089835309e-03 | 4.815555699440e-07 |
| 40 | 1.166190581248e-07 | 4.237442974362e-03 | 6.685403543869e-07 |

### Current-tree drift

| path | expected SHA-256 | current SHA-256 |
|---|---|---|
| `src/tensorlbm/suboff_ad.py` | `0d5c562a204c177f09b56ddae8254f0981740c8f02be1778ae8c12464a697e33` | `37e05c6f50a4a3f81b995ab23da17fae174d1879e624d6cc0ef3c258128c7463` |
| `src/tensorlbm/gemm_step.py` | `84eef93a79191ba08e826ef917f256844a6631581a5dfa3d90d1ec43bcd08895` | `c300542b578285c51691e2773e7185994c8d332f03222b112d841a37e72b14a4` |
| `src/tensorlbm/suboff_fast_cpu.py` | `6703134a13051280712cb0fb6dc0e69fd7adb96dc5e8502fdddfd4ea816014bc` | `ef5e70c3f60728373cae7214116f3cc79bb099f015f9c81c38901349b27c5010` |

### Mutation outcomes

| mutation | rejected | detail |
|---|:---:|---|
| source_map_hash_drift | true | `EvidenceError: source provenance map mismatch` |
| source_map_missing_file | true | `EvidenceError: source provenance map mismatch` |
| source_map_extra_file | true | `EvidenceError: source provenance map mismatch` |
| payload_object_hash_drift | true | `EvidenceError: payload object hash is not pinned` |
| payload_file_hash_drift | true | `EvidenceError: payload file hash is not pinned` |
| payload_gradient_drift | true | `EvidenceError: payload object hash mismatch` |
| loss_drift | true | `EvidenceError: payload object hash mismatch` |
| fd_raw_loss_overclaim | true | `EvidenceError: FD raw-loss completeness declaration mismatch` |
| engineering_acceptance_overclaim | true | `EvidenceError: engineering acceptance must remain false` |
| environment_hash_drift | true | `EvidenceError: audit environment hash is not pinned` |
| historical_blob_drift | true | `EvidenceError: historical source hash mismatch: tools/theme-adapp-1230-0019-40_bf16_bound.py` |
| source_commit_substitution | true | `EvidenceError: source commit is not pinned` |

## 4. Figure

![Historical source matches and mutation rejection counts](audit.png)

The figure compares historical-blob matches with current-tree matches and shows the predeclared mutation rejection count. No flow-field cloud is applicable because this is an evidence-integrity audit, not a new flow computation.

## 5. Notes and limitations

- This audit was executed by the same executor and is not independent-model engineering verification. Historical source hashes bind code identity, not the original unrecorded software environment.
- The 16 FD perturbed losses remain withheld, so FD derivative provenance is not reconstructed.
- No experimental SUBOFF C_T comparison, mesh-convergence study, or turbulence-model sensitivity was run.
- This audit does not replace professional review or sign-off for safety-related marine engineering.

## 6. Error judgment and disposition

All six stored relative-L2 metrics differ from independent recomputation by at most 1.323e-23; this is below 3% and below the predeclared 1e-12 arithmetic tolerance. That statement concerns evidence arithmetic only. There is no experimental baseline in this audit, so no SUBOFF engineering accuracy claim is made.

Audit criteria all true: `true`. Disposition: `request_changes_for_current_tree_binding; historical_gate_accepts_the_pinned_arithmetic_bundle_but_keeps_engineering_eligibility_closed`. Engineering eligibility remains closed pending raw FD losses and independent verification.
