# X162 — adversarial audit of the X149 self-verification gate

## 1. Case and contract

X149 audits checkpoint evidence for SUBOFF confirmation runs. Its `--verify` path is an evidence-integrity boundary: a corrupted audit conclusion must not be accepted as support for a resistance error budget. The reviewed contract is exact fidelity to the committed X149 JSON, Markdown, and source artifacts, with semantic record reordering allowed.

## 2. Method

The audit pins the X149 code and artifacts by SHA256, applies 24 predeclared single-variable mutations, replays `X149.verify_committed`, and compares it with an X162 strict gate. The strict gate rejects duplicate JSON keys and non-finite numbers, binds the complete canonical payload and exact Markdown, verifies source hashes, and reruns the X149 reference checks. Six legal reorderings test false rejection. No solver steps or remote jobs are used.

## 3. Results

- X149 false accepts: **24/24**.
- X162 strict rejections: **24/24**.
- X162 legal controls accepted: **6/6**.
- X149 legal-control false rejections: **1/6**.

| Mutation | Description | X149 accepts | X162 accepts |
|---|---|---:|---:|
| M01 | add an extra top-level key | True | False |
| M02 | replace generated_at with an invalid timestamp | True | False |
| M03 | change disposition to approve | True | False |
| M04 | forge a finding statement | True | False |
| M05 | forge a mutation description | True | False |
| M06 | forge mutation reference errors | True | False |
| M07 | add an extra mutation-record key | True | False |
| M08 | forge a legal-control description | True | False |
| M09 | rename a legal-control id | True | False |
| M10 | add an extra scope key | True | False |
| M11 | add an extra summary key | True | False |
| M12 | add an extra baseline-checks key | True | False |
| M13 | replace independence limitations | True | False |
| M14 | empty checks_not_run | True | False |
| M15 | replace overstated claims | True | False |
| M16 | coerce n_mutations from int to float | True | False |
| M17 | append a false physical-C_T claim to Markdown | True | False |
| M18 | replace Markdown with required tokens plus false 0/24 text | True | False |
| M19 | duplicate a top-level JSON key with the expected value last | True | False |
| M20 | duplicate a nested JSON key with the expected value last | True | False |
| M21 | insert NaN in an unchecked top-level field | True | False |
| M22 | insert Infinity in an unchecked summary field | True | False |
| M23 | alter the X148 audit Markdown in the target root | True | False |
| M24 | alter the X144 baseline JSON in the target root | True | False |

| Legal control | Description | X149 accepts | X162 accepts |
|---|---|---:|---:|
| L01 | unchanged payload | True | True |
| L02 | reverse top-level JSON key order | True | True |
| L03 | reverse mutation-record order | False | True |
| L04 | reverse legal-control order | True | True |
| L05 | reverse finding order | True | True |
| L06 | reverse baseline-checks key order | True | True |

## 4. Findings and disposition

- **X162-F1 (high, blocking=True)** — X149 verify_committed accepts forged narrative fields, extra keys, invalid timestamps, and summary type coercion because it checks only selected summary values and Markdown tokens. Evidence: M01-M16. Remediation: Bind the complete canonical JSON payload and exact Markdown; enforce strict field types and reject unknown keys.
- **X162-F2 (high, blocking=True)** — X149 raw JSON loading accepts duplicate object keys and non-finite numbers, so ambiguous or non-standard evidence can pass --verify. Evidence: M19-M22. Remediation: Parse with duplicate-key rejection, parse_constant rejection, and finite-float validation before any semantic check.
- **X162-F3 (high, blocking=True)** — X149 verify_committed does not bind the reviewed X148 audit Markdown or X144 baseline JSON; altering either source artifact leaves --verify successful. Evidence: M23-M24. Remediation: Pin and rehash every reviewed source artifact and rerun the X149 reference checks inside the self-verification path.
- **X162-F4 (medium, blocking=False)** — X149 verify_committed rejects a legal mutation-record reordering even though record order is not semantic. Evidence: L03. Remediation: Canonicalize known record lists by stable id before hashing while rejecting duplicate ids and unknown records.

Disposition: **REQUEST_CHANGES**.

## 5. Limitations and checks not run

- solver execution or checkpoint resume
- physical C_T accuracy, stationarity, or engineering acceptance
- remote or accelerator execution
- concurrency, permissions, rollback, and resource-exhaustion behavior
- full repository test suite

Independence limitations:

- The audit was designed and executed in one session; no different-model or human review has been performed.
- The 24 mutations are constructed counterexamples, not an estimate of natural corruption frequency.
- The strict gate is version-pinned to the reviewed X149 artifact and is not a drop-in production validator.

Overstated claims explicitly avoided:

- No physical resistance or engineering-acceptance claim is made.
- The audit proves evidence-gate defects, not fabrication or physical inaccuracy of any simulated force.
- Passing the X162 strict gate establishes fidelity to pinned artifacts only and remains pending independent review.

## 6. Error judgment

No experimental C_T error or `<3%` physical-accuracy judgment applies because this is a static evidence-integrity audit. The relevant exact invariants are 24/24 corruptions falsely accepted by X149, 24/24 rejected by X162, and 6/6 legal reorderings accepted by X162. These results require independent review and do not establish engineering availability.
