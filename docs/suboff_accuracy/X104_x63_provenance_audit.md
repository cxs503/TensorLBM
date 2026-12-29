# X104 — independent provenance and semantic audit of X63

## 1. Case and frozen criteria

The reviewed object is X63's six-point AFF-1 / S0 bare-hull intermediate-anchor audit. The frozen reference remains the repository transcription; no solver is run and no physical CFD error is claimed.

## 2. Method

- Recompute `V`, `Re`, `C_T`, and ITTC-1957 `C_F` with 60-digit Decimal arithmetic.
- Bind the preserved X10 preregistration to raw SHA256 `0c5779d2bd1553fa474ecf44bd6146d4d12ee246c3b32cd54427541f6eab7f0c` and canonical semantic SHA256 `054c7a1bbde19077820044699bd52064e5e4ace668b04bdc09f9008f5ff98e53`.
- Apply predeclared single-defect snapshot mutations in isolated copies, regenerate X63 evidence, and compare X63 check with the X104 strict gate.
- Probe X63 evidence mutations separately, including the ignored `generated_at` field.

## 3. Independent anchor recomputation

| speed (kn) | Re stored | C_T stored | C_F ITTC | pressure share (%) | max rel err |
|---:|---:|---:|---:|---:|---:|
| 5.92 | 11647265.09120281 | 0.0031420662705313055 | 0.00292208264136113992834508965678 | 7.00124091058612820501447163390 | 4.44738090888815994344209939739E-17 |
| 10.00 | 19674434.275680423 | 0.0030515568154928377 | 0.00267614368183460717791838788229 | 12.3023478295487647341235580181 | 2.45461546101415089153104718543E-16 |
| 11.84 | 23294530.18240562 | 0.002991973287928694 | 0.00260349635442912558076452454807 | 12.9839706479634442961548347058 | 1.28232480896875044591361286736E-16 |
| 13.92 | 27386812.511747144 | 0.002935800942613005 | 0.00253662399360479579431222662809 | 13.5968669814828246365463078710 | 9.56607113556446584541805568839E-17 |
| 16.00 | 31479094.841088675 | 0.002839277854784622 | 0.00248112291323174109983064654043 | 12.6142970103941912646798796953 | 1.40108421848376558632760652378E-16 |
| 17.99 | 35394307.26194908 | 0.0027134246929704847 | 0.00243580342137022819883379805100 | 10.2313976989843929636285022757 | 5.25870392769146344026571700650E-17 |

All six reproduced: **True**; maximum relative error **2.45461546101415089153104718543e-16**; maximum P1/P2 difference **0**.

Prediction adjudication: **2/6 PASS, 4/6 FAIL**; statuses `{"X10-P1": "PASS", "X10-P2": "FAIL", "X10-P3": "PASS", "X10-P4": "FAIL", "X10-P5": "FAIL", "X10-P6": "FAIL"}`.

## 4. Mutation campaign

X63 accepted **22/22** snapshot mutations after regeneration; X104 rejected **22/22**.

| mutation | target | X63 accepted | X104 rejected |
|---|---|---:|---:|
| M01 | prereg.hypothesis | True | True |
| M02 | prereg.predicted_sign | True | True |
| M03 | prereg.distinguishing_experiment | True | True |
| M04 | prereg.falsification_condition | True | True |
| M05 | prereg.planned_runs | True | True |
| M06 | prereg.created_at | True | True |
| M07 | prereg.updates[0].note | True | True |
| M08 | prereg.updates append | True | True |
| M09 | snapshot.source_sha256 | True | True |
| M10 | snapshot.schema | True | True |
| M11 | snapshot.snapshot_created_at | True | True |
| M12 | snapshot.note | True | True |
| M13 | snapshot.source_sha256 removed | True | True |
| M14 | prereg.created_at removed | True | True |
| M15 | prereg extra field | True | True |
| M16 | prereg.lane | True | True |
| M17 | prereg.lane removed | True | True |
| M18 | prereg.predicted_magnitude prefix | True | True |
| M19 | snapshot extra field | True | True |
| M20 | prereg.updates wrong type | True | True |
| M21 | prereg non-finite extra field | True | True |
| M22 | duplicate prereg.hypothesis JSON key | True | True |

X63 evidence controls: X63 rejected **7/8**; X104 rejected **8/8**.

## 5. Findings and disposition

- **HIGH X104-F1** — X63 regenerate-plus-check accepts post-hoc changes to preregistration semantics. Evidence: `{"mutations": 22, "x63_accepted": 22}`.
- **HIGH X104-F2** — X63 does not validate the original prereg source hash or snapshot schema/timestamps. Evidence: `{"mutations": ["M06", "M09", "M10", "M11", "M13", "M14"]}`.
- **MEDIUM X104-F3** — X63 JSON loading accepts duplicate keys and non-finite values in unused fields. Evidence: `{"mutations": ["M21", "M22"]}`.
- **MEDIUM X104-F4** — X63 evidence checking ignores generated_at, accepting an invalid timestamp. Evidence: `{"mutation": "E05_generated_at_invalid", "x63_rejected": false}`.
- **INFO X104-F5** — Independent Decimal arithmetic reproduces all six anchors and the 2/6 PASS, 4/6 FAIL adjudication. Evidence: `{"all_reproduced": true, "fail_count": 4, "max_reproduction_rel_error": "2.45461546101415089153104718543e-16", "pass_count": 2}`.

Disposition: **request changes to X63 evidence contract; X63 arithmetic remains reproduced**.

Remediation:
- Pin the original preregistration hash and canonical semantic hash in X63 or its checker.
- Reject duplicate JSON keys and non-finite numbers at the X63 evidence boundary.
- Validate generated_at and all provenance timestamps instead of ignoring them.

## 6. Limitations and error judgment

Independence limitations:
- The audit is implemented and executed by the same agent that registered the task.
- No second model or external reviewer has reproduced the result.
- The original preregistration is represented by its preserved raw SHA256 and canonical semantic hash; the shared original is not read at check time.

Checks not run:
- Primary-source re-transcription of Table 14
- Any flow-solver run or stationarity analysis
- Independent external review

Error judgment: the six stored anchors are algebraically reproduced within `1e-12`; this is not a CFD error against experiment. No `<3%` physical-accuracy claim is made.
