# T07 BF16 stability evidence adversarial audit

- **Disposition:** REQUEST_CHANGES
- **Evidence status:** PASS
- **Claim status:** FAIL
- **Reviewed commit:** `a50f98f8fb64`
- **Input SHA-256:** `85142097ebecffa3e1eb774f28d07b122ff56efadb8394159637f83b0793278a`
- **Recompute command:** `PYTHONPATH=src python3 tools/theme_siteadapt_1229_2020_69_t07_evidence_audit.py --evidence docs/evidence/theme_siteadapt_1229_1538_44/evidence.json --out docs/evidence/theme_siteadapt_1229_2020_69/audit.json --markdown docs/evidence/theme_siteadapt_1229_2020_69/audit.md`

## Scope and independence

The audit recomputes the published D3Q19/D3Q27 single-step errors and the 200-step D3Q19 Taylor-Green trajectory. It records per-step mass, momentum, energy, finiteness, and state-error histories. The committed collision/streaming primitives are reused; the measurement, claim checks, and mutation catalogue are independent. No cross-hardware bitwise reproducibility is claimed.

## Predeclared decision rule

- Published summaries must match recomputation within relative `1e-12` and absolute `1e-15` tolerance.
- Kinetic energy must have zero increases larger than `1e-12`.
- Conservative final absolute momentum drift must be `<= 1e-06`.
- All `23` predeclared evidence mutations must be rejected without a crash.

## Results

| Check | Published/claimed | Recomputed | Status |
|---|---:|---:|---|
| Max recomputation difference | — | 0.000000000000e+00 | PASS |
| Energy increases, reference | 0 | 82 | FAIL |
| Energy increases, plain BF16 | 0 | 105 | FAIL |
| Energy increases, conservative BF16 | 0 | 83 | FAIL |
| Conservative momentum abs drift | <= 1e-06 | 2.235174179077e-06 | FAIL |
| Conservative max per-step error | final = 1.838150935158e-07 | max = 1.068076922609e-05 | FAIL |
| Evidence mutations caught | 23/23 | 23/23 | PASS |

## Findings

### F1 [HIGH] FAIL: kinetic energy decreases monotonically

Evidence: `{"increase_count": {"conservative_fp64acc": 83, "plain_fp64acc": 105, "reference": 82}, "max_increase": {"conservative_fp64acc": 0.02368791773915291, "plain_fp64acc": 0.022019531577825546, "reference": 0.023687882196116825}, "passed": false, "tolerance": 1e-12}`

Remediation: Publish the full energy history and replace the monotonic claim with the measured bounded/transient behavior.

### F2 [HIGH] FAIL: conservative mass and momentum drift are <= 1e-6

Evidence: `{"actual": 2.2351741790771484e-06, "bound": 1e-06, "passed": false}`

Remediation: State whether the momentum bound is absolute or relative; the absolute final drift exceeds 1e-6.

### F3 [MEDIUM] FAIL: the archived long-term error evidence characterizes the worst per-step deviation

Evidence: `{"conservative_final": 1.8381509351581212e-07, "conservative_max": 1.0680769226094466e-05, "conservative_max_to_final_ratio": 58.10605115066726, "plain_max": 0.4971591273604342}`

Remediation: Report max-over-steps error separately from final-step error.

### F4 [MEDIUM] FAIL: the evidence bundle is self-contained and run-bound

Evidence: `{"raw_history_present": false, "run_identity_present": false}`

Remediation: Add raw histories, source/input hashes, command, and reviewed commit to future evidence bundles.

## Checks not run

- Remote or accelerator execution: not_run; this audit is a container CPU reproducibility check.
- Alternative lattice implementations beyond the committed D3Q19/D3Q27 paths: not_run.
- Long-horizon behavior beyond 200 steps: not_run.

## Interpretation limits

A failing prose claim does not imply that the conservative numerical path is unstable. It means the archived summary evidence does not substantiate the specific monotonic/absolute-bound wording. The raw per-step histories in `audit.json` should be used to restate the claim precisely. The reference uses FP64 state while the mixed paths use FP32 state, so the comparison also includes state-storage precision.
