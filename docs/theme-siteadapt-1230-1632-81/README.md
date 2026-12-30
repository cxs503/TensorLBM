# T15 strict-policy and snapshot-coverage hardening

## 1. Case introduction

This is an infrastructure task serving SUBOFF production evidence hygiene. The protected assets are tracked model weights, field artifacts, and solver-state snapshots that can otherwise enter the repository silently, invalidate artifact lineage, or waste compute in later campaigns. There is no physical geometry, mesh, boundary condition, or flow field in this task; the input under test is the Git index plus two JSON policy documents.

## 2. Method

1. Reconstructed the legacy T15 execution path from the fixed pre-change revision `72a5b55f0c66`: strictness was measured by loading deliberately malformed or weakened policies in temporary files, then by auditing temporary Git indexes.
2. Replaced permissive JSON loading with duplicate-key and non-finite-constant rejection; enforced exact policy keys, task identity, schema type, monotonic size cap, canonical paths, sorted unique allowlist entries, lowercase SHA-256, and code/policy suffix and snapshot-name equality.
3. Added `.ckpt`, `.onnx`, and `.safetensors` to the heavy-suffix contract and updated the frozen policy without changing its 556-entry allowlist.
4. Added a supplemental singular-`snapshot/` ratchet. Its policy stores only the entry count and a canonical inventory digest, so the eight historical paths are protected without copying path identifiers into the policy.
5. Wired both ratchets into `tools/check_repository_governance.sh`, which is invoked by the pull-request and main-branch governance workflows.
6. Ran a before/after adversarial audit with 15 invalid-policy probes, 6 valid controls, and 4 new-artifact probes, then reran the evidence checker.

## 3. Calculated results

All values below are injected from `results.json`; none are hand-transcribed.

| Metric | Value |
|---|---:|
| `after_control_accepts` | 6 |
| `after_coverage_detections` | 4 |
| `after_rejections` | 15 |
| `before_coverage_false_accepts` | 4 |
| `before_false_accepts` | 14 |
| `ci_wired` | True |
| `controls` | 6 |
| `coverage_probes` | 4 |
| `invalid_cases` | 15 |
| `legacy_live_findings` | 0 |
| `snapshot_live_findings` | 0 |

The live legacy audit reports 25181 tracked index entries, 556 heavy entries, and 0 findings. The supplemental audit reports 8 singular-snapshot entries and 0 findings. The targeted pytest run reports 74 passed.

## 4. Result figure

No field cloud map or physical comparison curve is produced because this task does not solve a flow, structural, or wave problem. The relevant visual evidence is the tabulated before/after acceptance counts above and the machine-readable `results.json` / `verdict.json` artifacts.

## 5. Notes and limitations

- The before/after audit is an execution-level reproduction by the implementing agent; independent review remains pending.
- The singular-snapshot policy is intentionally digest-based. It detects any add/delete/rename/content change but does not name the drifted path in the stored policy; the runtime report still fails closed.
- Policy changes must be made together with the code contract and frozen policy. The loader rejects a raised 20 MiB cap rather than silently weakening the ratchet.
- No remote compute or GPU was used. The work is limited to repository governance and does not claim a change in SUBOFF hydrodynamic accuracy.

## 6. Error judgment

There is no experimental or analytical physical baseline, so a numerical error percentage and the question "whether error <3%" are not applicable. The applicable acceptance criteria are exact count gates: 15/15 invalid policies rejected, 6/6 valid controls accepted, 4/4 new-artifact probes detected, and zero live findings in both ratchets. The generated verdict is `PASS` with `independent_review=pending`.
