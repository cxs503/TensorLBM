# X148 — adversarial audit of the X144 checkpoint evidence gate

## 1. Case and contract

X144 claims bitwise continuous-versus-resume continuity for a projected-wall SUBOFF micro-case and provides a `--check` evidence gate. The reviewed contract is that a strict gate must reject corrupted raw records, process results, source provenance, types, and report metadata while accepting semantically equivalent record ordering.

- Reviewed baseline commit: `46a4c4e6ddcb5eb9fa44c2754a540751dca770e8`.
- Independent reproduction commit: `c0a623028e2b63bcfd6d437dffa6893a45d29f12`.
- No physical C_T reference is applicable; this is a software-evidence audit.

## 2. Method

The audit reloads the X144 module, reproduces its committed evidence in fresh subprocesses, applies 24 predeclared single-variable mutations to a corrected-accounting control, and compares the X144 gate with an independent strict gate. The strict gate recomputes continuity, process, configuration, source, and summary invariants. Four real tensor probes distinguish value equality from bit/layout equality.

## 3. Results

- X144 baseline `--check`: True.
- Independent reproduction semantics match: True.
- X144 false accepts: **23/24**.
- Strict rejections: **24/24**.
- Legal controls accepted by both: **5/5**.
- Comparator false accepts / false rejections: **2 / 1**.
- Solver-step accounting: recorded **220**, recomputed **180**, overcount **40 (22.222222%)**; direct 7+10 probe executed **10** steps (7+3).

| Mutation | Description | X144 accepts | Strict accepts |
|---|---|---:|---:|
| M01 | delete continuity list | True | False |
| M02 | set continuity bitwise_equal false | True | False |
| M03 | set checkpoint_bitwise_equal false | True | False |
| M04 | set output_bitwise_equal false | True | False |
| M05 | float n_continuity_cases | True | False |
| M06 | float n_bitwise_equal | True | False |
| M07 | boolean max_checkpoint_abs_diff | True | False |
| M08 | boolean max_output_abs_diff | True | False |
| M09 | boolean equivalent false-rejection count | True | False |
| M10 | integer strict-guard flags | True | False |
| M11 | physical C_T claim true | True | False |
| M12 | remote_jobs one | True | False |
| M13 | forged git commit | True | False |
| M14 | run rc one with self-report true | True | False |
| M15 | delete runs | False | False |
| M16 | timed_out true | True | False |
| M17 | empty source manifest | True | False |
| M18 | missing source entry | True | False |
| M19 | absolute source path | True | False |
| M20 | parent-traversal source path | True | False |
| M21 | empty markdown | True | False |
| M22 | delete configuration probe | True | False |
| M23 | wrong schema | True | False |
| M24 | invalid generated_at | True | False |

| Legal control | Description | Both accept |
|---|---|---:|
| C01 | corrected resource-accounting baseline | True |
| C02 | reordered continuity | True |
| C03 | reordered runs | True |
| C04 | reordered source manifest | True |
| C05 | nonempty markdown with same semantic sections | True |

| Comparator probe | X144 equal | Bitwise equal | False accept | False reject |
|---|---:|---:|---:|---:|
| P01 | True | False | True | False |
| P02 | True | False | True | False |
| P03 | False | True | False | True |
| P04 | False | False | False | False |

## 4. Findings and disposition

- **X148-F1 (high, blocking=True)** — X144 check_evidence is summary-driven: it falsely accepts 23/24 predeclared evidence mutations and crashes on the missing-runs mutation. Evidence: 23/24 false accepts, 1/24 unhandled crashes, tools/suboff_accuracy/x144_suboff_checkpoint_audit.py:752-776. Remediation: Recompute continuity, process, configuration, and summary invariants from raw records; do not trust self-reported summary booleans.
- **X148-F2 (high, blocking=True)** — Empty, incomplete, absolute-path, and parent-traversal source manifests are accepted. Evidence: M17-M20 accepted by X144, X144 uses all(source_files.items()) without a nonempty or safe-path contract. Remediation: Pin the trusted source set and hashes; reject empty manifests, absolute paths, traversal, symlinks, and hash drift.
- **X148-F3 (high, blocking=True)** — Process return-code and timeout mutations are accepted when expected_rc_observed remains true. Evidence: M14 and M16 accepted by X144, M15 raises KeyError, X144 checks only expected_rc_observed, not rc/timed_out consistency. Remediation: Recompute rc == expected_rc, require timed_out is false, and bind expected failures to their diagnostic.
- **X148-F4 (medium, blocking=True)** — Boolean, integer, and float type confusion is accepted in summary counts and guard flags. Evidence: M05-M10 accepted by X144. Remediation: Use type-exact schema validation before comparing numeric or boolean fields.
- **X148-F5 (medium, blocking=True)** — X144 overcounts local solver steps because resume targets are absolute steps, not additional steps. Evidence: recorded=220, recomputed=180, overcount=40 (22.222222%), docs/suboff_accuracy/X148_step_accounting_probe.json: 7+3=10 executed steps, examples/suboff_experimental_resistance.py:519-521,590. Remediation: Account each successful process as target minus checkpoint start step; failed configuration guards execute zero steps.
- **X148-F6 (medium, blocking=True)** — The X144 tensor comparator is value-based rather than bitwise for signed zero and tensor layout. Evidence: comparator false accepts=2, comparator false rejections=1. Remediation: Compare dtype, shape, device, stride, storage offset, and contiguous raw bytes; handle non-finite state separately.
- **X148-F7 (low, blocking=False)** — Schema, timestamp, commit identity, physical-claim scope, and Markdown content are not validated. Evidence: M11-M13 and M21-M24 accepted by X144. Remediation: Validate schema, UTC timestamp, known commit identity, scope, and required report sections.

Disposition: **request_changes_to_x144_evidence_gate_comparator_and_resource_accounting**.

## 5. Limitations and checks not run

- BFL wall-model, GPU, or remote-node checkpoint continuity
- physical C_T accuracy, stationarity, or engineering acceptance
- full repository test suite
- concurrency, permissions, rollback, and large-allocation exhaustion
- independent different-model verification

Independence limitations:

- The audit was authored and executed in the same model session; no different-model or human review has been performed.
- The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.
- The strict gate is pinned to the reviewed X144 v1 source hashes and must be updated deliberately for legitimate source changes.

Overstated claims explicitly avoided:

- No physical resistance or engineering-acceptance claim is made.
- Reproduction of the projected-wall micro-case does not establish production restart correctness for untested boundaries or hardware.

## 6. Error judgment

No experimental C_T error or `<3%` physical-accuracy judgment applies. The relevant errors are exact software invariants: 23/24 corrupted evidence variants are falsely accepted by the target gate, 1/24 causes an unhandled crash, and the resource ledger overcounts executed solver steps by 40/180 = 22.222222%. The strict reference rejects 24/24 mutations and accepts 5/5 corrected legal controls. These results require independent review and do not establish engineering availability.
