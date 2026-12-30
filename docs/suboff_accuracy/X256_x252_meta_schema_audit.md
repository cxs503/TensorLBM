# X256 — X252 residual benchmark_meta schema-injection audit

**Disposition: REQUEST_CHANGES；待异模型独立复核。**

## 1. Case, contract, and reference qualification

The reviewed target is X252 commit `4ccc3796e24141c7776b4cc7174cce2856cb9724`. X252 extends X235 with canonical key sets for the artifact top level, `result`, `configuration`, and `benchmark_meta.chunks`, but it does not constrain the `benchmark_meta` key set itself. The four archived inputs are computational evidence, not experimental reference data; this audit makes no physical C_T accuracy claim.

## 2. Method

Four preregistered mutations inject decision-bearing declarations into `current.benchmark_meta`, recompute the safe resume merge, and replay X235, X252, and the X256 strict residual gate. Six existing X252 legal controls verify that canonical data, serialization/order changes, resume modes, and the benign `audit_note` extension remain accepted.

## 3. Results

- X235 false accepts: **4/4**; X252 false accepts: **4/4**; persisted mutations: **4/4**.
- X256 strict rejections: **4/4**; legal controls accepted: **6/6**.
- Prediction match: **True**; target gate pass: **False**; strict gate pass: **True**.

| mutation | injected path | X235 | X252 | persisted | X256 strict |
|---|---|---|---|---|---|
| meta_engineering_acceptance | `benchmark_meta.engineering_acceptance` | accept | accept | True | reject |
| meta_independent_verdict | `benchmark_meta.independent_verdict` | accept | accept | True | reject |
| meta_reference_qualification | `benchmark_meta.reference_qualification` | accept | accept | True | reject |
| meta_stationarity_status | `benchmark_meta.stationarity_status` | accept | accept | True | reject |

## 4. Severity-ranked findings

- **X256-F1 high — X252 leaves decision-bearing benchmark_meta keys unbound** Impact: A coherent resume artifact can persist acceptance, verdict, reference-qualification, or stationarity declarations that no gate computed or bound. Remediation: Apply the X256 strict residual meta-key gate, or extend X252 with the same canonical-plus-audit_note key contract.

## 5. Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact preregistered counts: 4/4 target false accepts and persistence, 4/4 strict rejections, and 6/6 legal-control acceptances.

## 6. Checks performed and not run

- Performed: source review; four coherent meta-key injections; six legal controls; strict residual gate implementation; deterministic evidence generation.
- Not run: solver steps, remote compute, GPU, physical C_T, stationarity, grid convergence, filesystem TOCTOU stress, and independent human review.

## 7. Independence and overstated claims

- Same-executor audit; independent verification remains pending.
- The result identifies a contract gap, not fabricated archived data.
- The strict gate is fail-closed for the pinned X252 schema plus the explicit benign `audit_note` extension; future schema additions require an audited update.
