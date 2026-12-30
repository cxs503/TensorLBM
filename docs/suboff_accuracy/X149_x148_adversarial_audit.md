# X149 — adversarial audit of the X148 checkpoint evidence gates

## 1. Case and contract

X148 audits X144 checkpoint-restart evidence.  This review challenges both X148 gates: the committed-audit verifier and the strict raw-evidence gate.  The contract is exact evidence fidelity: corrupted source manifests, records, commands, or reports must be rejected, while semantics-preserving reordering must be accepted.

## 2. Method

The reviewed X148 code and artifacts are pinned by SHA256.  Twelve mutations target `check_committed_evidence`; twelve target `strict_check_evidence`.  Each mutation is replayed against the X148 gate and a version-pinned reference that hashes canonicalized JSON and exact Markdown.  Six legal controls change only key or record order.  No solver steps or remote jobs are used.

## 3. Results

- X148 verifier false accepts: **12/12**.
- X148 strict-gate false accepts: **12/12**.
- X149 reference rejections: **24/24**.
- Legal controls accepted by both: **6/6**.

| Mutation | Surface | Description | X148 accepts | X149 accepts |
|---|---|---|---:|---:|
| V01 | x148_check_committed_evidence | empty source_files manifest | True | False |
| V02 | x148_check_committed_evidence | remove one source_files entry | True | False |
| V03 | x148_check_committed_evidence | add an extra correctly hashed source_files entry | True | False |
| V04 | x148_check_committed_evidence | replace 24 mutation records with fabricated false-accept records | True | False |
| V05 | x148_check_committed_evidence | rename all mutation record ids | True | False |
| V06 | x148_check_committed_evidence | flip strict_check_passed to true while retaining false_accept flags | True | False |
| V07 | x148_check_committed_evidence | replace 5 legal-control records with fabricated accepted records | True | False |
| V08 | x148_check_committed_evidence | replace 4 comparator records with fabricated records | True | False |
| V09 | x148_check_committed_evidence | change disposition to approve | True | False |
| V10 | x148_check_committed_evidence | set generated_at to an invalid timestamp | True | False |
| V11 | x148_check_committed_evidence | empty reviewed_artifacts | True | False |
| V12 | x148_check_committed_evidence | reduce Markdown to the sole token 23/24 | True | False |
| S01 | x148_strict_check_evidence | replace git_commit with current HEAD | True | False |
| S02 | x148_strict_check_evidence | replace a run script path with forged.py | True | False |
| S03 | x148_strict_check_evidence | append a contradictory duplicate --steps 1 option | True | False |
| S04 | x148_strict_check_evidence | replace a resume checkpoint path with forged.pt | True | False |
| S05 | x148_strict_check_evidence | append an unknown --forged option | True | False |
| S06 | x148_strict_check_evidence | replace a successful run error_line with forged failure text | True | False |
| S07 | x148_strict_check_evidence | add an extra top-level key | True | False |
| S08 | x148_strict_check_evidence | add an extra nested configuration-probe key | True | False |
| S09 | x148_strict_check_evidence | append a false physical-C_T validation claim to Markdown | True | False |
| S10 | x148_strict_check_evidence | replace Markdown with required tokens plus false 0/3 continuity text | True | False |
| S11 | x148_strict_check_evidence | change generated_at to a different valid UTC timestamp | True | False |
| S12 | x148_strict_check_evidence | add an extra key to a run record | True | False |

| Legal control | Description | Both accept |
|---|---|---:|
| A01 | unchanged audit payload | True |
| A02 | reorder audit JSON keys | True |
| A03 | reorder mutation records | True |
| A04 | reorder legal-control records | True |
| B01 | reorder continuity records | True |
| B02 | reorder run records | True |

## 4. Findings and disposition

- **X149-F1 (high, blocking=True)** — X148 check_committed_evidence accepts empty, incomplete, and extended source manifests plus fabricated mutation, control, and comparator records. Evidence: V01-V08, 12/12 verifier mutations falsely accepted. Remediation: Pin the exact source set and record schemas; recompute every summary from raw records and reject missing or extra entries.
- **X149-F2 (high, blocking=True)** — X148 check_committed_evidence accepts disposition, timestamp, reviewed-artifact, and Markdown tampering. Evidence: V09-V12, invalid generated_at accepted, Markdown reduced to 23/24 accepted. Remediation: Bind schema, UTC timestamp, reviewed-artifact list, disposition, and report content to the preregistered audit artifact.
- **X149-F3 (high, blocking=True)** — X148 strict_check_evidence accepts forged script paths, duplicate contradictory options, forged checkpoint paths, and unknown flags. Evidence: S02-S05, 12/12 strict-gate mutations falsely accepted. Remediation: Validate complete command vectors against the trusted invocation contract; reject duplicate options and unknown flags.
- **X149-F4 (medium, blocking=True)** — X148 strict_check_evidence accepts extra keys, false report text, and timestamp drift because it checks selected fields rather than an exact schema. Evidence: S06-S12, false physical-C_T claim accepted in Markdown. Remediation: Use closed schemas for payload, run, and configuration records and bind Markdown to the JSON evidence.
- **X149-F5 (medium, blocking=True)** — X148 strict_check_evidence accepts current HEAD as git_commit because it checks only whether a commit is a known ancestor. Evidence: S01, known-ancestor check is not exact provenance. Remediation: Pin the exact reviewed commit or a signed manifest that binds commit, source hashes, and generated evidence.

Disposition: **request_changes_to_x148_evidence_verifier_and_strict_gate**.

## 5. Limitations and checks not run

- solver execution or checkpoint resume
- physical C_T accuracy, stationarity, or engineering acceptance
- remote or accelerator execution
- concurrency, permissions, rollback, and resource-exhaustion behavior
- full repository test suite

Independence limitations:

- The audit was designed and executed in one session; no different-model or human review has been performed.
- The strict reference is version-pinned to the reviewed artifact hashes and is not a drop-in production validator.
- The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.

Overstated claims explicitly avoided:

- No physical resistance or engineering-acceptance claim is made.
- Passing the X149 reference gate establishes only fidelity to the pinned audit artifacts, not general production validity.

## 6. Error judgment

No experimental C_T error or `<3%` physical-accuracy judgment applies.  The relevant errors are exact evidence-integrity invariants: 24/24 predeclared corruptions are falsely accepted by at least one X148 gate, while the pinned X149 reference rejects 24/24 and accepts 6/6 legal reorderings.  These results require independent review and do not establish engineering availability.
