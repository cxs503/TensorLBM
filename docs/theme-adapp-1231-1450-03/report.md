# Independent adversarial audit of the AD micro benchmark (AD_APP / T13-audit)

Audited artifact: `examples/theme-adapp-1231-1231-59_ad_micro_bench.py`, its test file, its
result schema and its committed result, as merged in commit `293999c15`.
Every number below is injected from `audit_results.json` by
`tools/theme-adapp-1231-1450-03_make_report.py`; the subject files were not modified and the
subject script was only imported, never edited.

**Disposition: request changes.** The AD-vs-FD consistency check itself is sound (committed values reproduce to 2.215e-13 relative, gate margin 65.2x at the subject's step, AD-only gradient regressions are caught), but the artifact does not deliver the regression guard it is announced as: 1 high / 3 medium / 3 low / 3 informational findings, 1 blocking.

## 1. Reviewed artifacts

| file | role |
|---|---|
| `examples/theme-adapp-1231-1231-59_ad_micro_bench.py` | benchmark script (subject) |
| `tests/test_theme_adapp_1231_1231_59_ad_micro_bench.py` | its tests (subject) |
| `docs/schemas/ad_micro_bench_result.json` | declared result schema (subject) |
| `docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json` | committed result (subject) |
| `tools/theme-adapp-1231-1450-03_micro_bench_audit.py` | audit harness (this audit) |
| `tests/test_theme-adapp-1231-1450-03_micro_bench_audit.py` | harness tests (this audit) |

## 2. Independence limitations

* The auditor did not write the subject and did not read any author self-assessment; only the
  merged files and the board text were used. The pre-registered plan was written before any
  measurement (`PREREG.md`).
* The hardened gate in the audit tool is a remediation demonstrator written by the auditor in the
  same session. It is not independently verified, is not wired into the subject and is not a CI
  gate; its mutation verdicts are evidence that the remediation is feasible, not a validated
  replacement.
* The audit's own tests were written by the auditor; the subject's tests were executed, not
  modified.
* All measurements come from one CPU runner with the audit thread cap; no accelerator, no other
  dtype and no CI runner was used.

## 3. Scope and checks performed

| check | pre-declared expectation | observed | verdict |
|---|---|---|---|
| C1 reproduction | bitwise equal to the committed values | primary quantities within 2.215e-13 relative, rel_err within 1.448e-07 relative, bitwise-equal thread counts: none | expectation not met, benign |
| C2 cold-start wall clock | 7/7 whole-script runs <= 10 s at the audit thread cap | 7 runs: min 6.18 s, median 8.13 s, max 9.24 s; groups over the limit: ['threads_128'] | met at the cap, failed at the runner default |
| C3 schema | a schema gate rejects all four invalid documents | schema accepts 2/4, the subject's key-presence test accepts 4/4, the audit strict schema rejects 4/4 | failed |
| C4 mutation matrix | pre-declared table (M0-M3 PASS, M4-M6 FAIL, M7 crash or PASS) | observed exactly as pre-declared: True | met (the pre-declared PASS rows are the blind spot) |
| C5 FD step ladder | order 2 on the large-h branch | pre-declared window gives 1.60 (non-asymptotic); 3e-4..3e-3 gives 1.91; best rel_err 1.029e-07 at h=1e-04 | expectation not met in the pre-declared window, met in the asymptotic window |
| C6 peak memory | informational | process peak median 1909 MB, import-only baseline 705 MB, subject reports no memory field | gap recorded |
| C7 test surface | 4 passed | {'passed': 4} in 14.3 s; assertions reviewed | met, quality finding |
| C8 remediation demonstrator | hardened gate rejects M1-M3, M6, M7 | M0:PASS, M1:FAIL, M2:FAIL, M3:FAIL, M4:FAIL, M5:FAIL, M6:PASS, M7:FAIL | met for M1-M3 and M7; M6 is PASS because the demonstrator repairs the FD reference, which is the 'PASS after the fix' branch of the M6 row - the C8 wording 'rejects M6' in the pre-registration was inconsistent with that row and is reported here as a pre-registration defect |
| C9 smoothness probe | not pre-declared (added after the C5 anomaly) | central difference at the nominal parameter agrees with AD to 1.303e-07; second-difference max/median 1.032 | objective smooth at this scale |

## 4. Findings (severity-ranked)

### F1 (high, blocking) - The gate is blind to common-mode defects: any change that hits the AD and FD paths identically passes

*Claim under review:* The subject is the CI regression guard of the differentiable SUBOFF fast path (T13: 'micro benchmark + result schema, against regressions').

*Evidence:*

```json
{
  "control": {
    "cd": 17.405211672980137,
    "ad_grad": -8.01815445981716,
    "rel_err": 1.5348324781757233e-06
  },
  "rows": [
    {
      "id": "M1",
      "description": "drag normalisation multiplied by 2 (the missing-q*L^2 defect class)",
      "cd": 34.810423345960274,
      "cd_rel_change_vs_control": 1.0,
      "ad_grad_rel_change_vs_control": 1.0,
      "ad_grad": -16.03630891963432,
      "fd_grad": -16.03633353268208,
      "rel_err": 1.5348324781757233e-06,
      "subject_verdict": "PASS",
      "hardened_failed_checks": [
        "pinned_ad_grad",
        "pinned_cd",
        "pinned_fd_grad"
      ]
    },
    {
      "id": "M2",
      "description": "Reynolds number 5 % off (relaxation time changes in both paths)",
      "cd": 17.40369631324738,
      "cd_rel_change_vs_control": -8.706356241039437e-05,
      "ad_grad_rel_change_vs_control": -5.625179897439381e-05,
      "ad_grad": -8.01770342420434,
      "fd_grad": -8.017715729652153,
      "rel_err": 1.5347846087163978e-06,
      "subject_verdict": "PASS",
      "hardened_failed_checks": [
        "pinned_ad_grad",
        "pinned_cd",
        "pinned_fd_grad"
      ]
    },
    {
      "id": "M3",
      "description": "force functional uses the squared solid weight",
      "cd": 2.3558985251373863,
      "cd_rel_change_vs_control": -0.8646440750390479,
      "ad_grad_rel_change_vs_control": -0.7964789097610393,
      "ad_grad": -1.631863537366373,
      "fd_grad": -1.6318647628292826,
      "rel_err": 7.509591834932962e-07,
      "subject_verdict": "PASS",
      "hardened_failed_checks": [
        "pinned_ad_grad",
        "pinned_cd",
        "pinned_fd_grad"
      ]
    }
  ],
  "pin_rtol": 1e-09
}
```

*Impact:* A drag-normalisation defect of the missing-q*L^2 class, a viscosity/relaxation-time change or a changed force functional moves cd and the gradient (relative change of cd against the control: M1 1.00e+00, M2 -8.71e-05, M3 -8.65e-01) while the AD-vs-FD relative error stays at the control value, so the subject reports PASS. The guard cannot protect the SUBOFF confirm run against this defect class.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out <dir> --id M1 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out <dir> --id M1 --runner hardened
```

*Remediation:* Pin cd, ad_grad and fd_grad of the default case against the committed values inside the gate (relative tolerance 1e-09 is sufficient: the largest cross-thread drift of the primary quantities measured here is 2.215e-13). The hardened gate in the audit tool does this and rejects all three mutations.

### F2 (medium) - The declared result schema is orphaned and open: no gate loads it, and it accepts extra properties and negative times

*Claim under review:* The subject ships docs/schemas/ad_micro_bench_result.json as the result contract, and a test is named test_micro_bench_output_schema.

*Evidence:*

```json
{
  "additionalProperties": "absent",
  "numeric_properties": 14,
  "numeric_properties_without_bounds": 14,
  "schema_referenced_by_subject_script": false,
  "schema_referenced_by_subject_test": false,
  "repo_files_referencing_schema": [
    "tools/theme-adapp-1231-1450-03_micro_bench_audit.py"
  ],
  "probes_accepted_by_schema": [
    "extra_property_peak_rss_mb",
    "negative_total_s"
  ],
  "probes_accepted_by_subject_key_presence_test": [
    "extra_property_peak_rss_mb",
    "wrong_type_n_steps_string",
    "negative_total_s",
    "illegal_verdict_OK"
  ],
  "probes_rejected_by_strict_schema": [
    "extra_property_peak_rss_mb",
    "wrong_type_n_steps_string",
    "negative_total_s",
    "illegal_verdict_OK"
  ]
}
```

*Impact:* A result file with an unknown field, a negative wall time or an illegal verdict is never rejected: the script writes the JSON without validation and the test only checks that the required keys exist. The schema file is documentation, not a contract.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py schema --out <dir>
```

*Remediation:* Validate the record against a closed schema (additionalProperties false, numeric bounds) in the script before writing and in a test; the audit's strict schema rejects all four probe documents and accepts the control record.

### F3 (medium) - The '<=10 s' claim is not measured by the artifact and fails at the runner's default thread count

*Claim under review:* The merge commit message and the T13 topic state a CI-friendly budget of 10 s; the test asserts result['total_s'] < 10.

*Evidence:*

```json
{
  "groups": {
    "threads_1": {
      "omp_num_threads": 1,
      "n_runs": 3,
      "wall_min": 7.827171362936497,
      "wall_median": 7.857815440744162,
      "wall_max": 8.010745588690042,
      "total_s_median": 2.044152956455946,
      "overhead_median_s": 5.813662484288216,
      "wall_all_le_limit": true
    },
    "threads_2": {
      "omp_num_threads": 2,
      "n_runs": 3,
      "wall_min": 6.62242479249835,
      "wall_median": 7.462888039648533,
      "wall_max": 7.590339090675116,
      "total_s_median": 1.2482002191245556,
      "overhead_median_s": 6.214687820523977,
      "wall_all_le_limit": true
    },
    "threads_4": {
      "omp_num_threads": 4,
      "n_runs": 3,
      "wall_min": 6.989136289805174,
      "wall_median": 7.340940818190575,
      "wall_max": 7.638103149831295,
      "total_s_median": 1.2386651784181595,
      "overhead_median_s": 6.102275639772415,
      "wall_all_le_limit": true
    },
    "threads_8": {
      "omp_num_threads": 8,
      "n_runs": 7,
      "wall_min": 6.184412680566311,
      "wall_median": 8.129849530756474,
      "wall_max": 9.243372149765491,
      "total_s_median": 0.9319351427257061,
      "overhead_median_s": 7.197914388030767,
      "wall_all_le_limit": true
    },
    "threads_128": {
      "omp_num_threads": 128,
      "n_runs": 1,
      "wall_min": 14.966339100152254,
      "wall_median": 14.966339100152254,
      "wall_max": 14.966339100152254,
      "total_s_median": 5.56215437874198,
      "overhead_median_s": 9.404184721410275,
      "wall_all_le_limit": false
    }
  },
  "groups_over_limit": [
    "threads_128"
  ],
  "committed_total_s": 5.521858997642994,
  "primary_group": "threads_8",
  "primary_wall_max": 9.243372149765491,
  "wall_limit_s": 10.0
}
```

*Impact:* total_s covers the forward and backward of the AD path only. The whole script (imports, kernel setup, two FD rollouts) is several times longer, and at the runner's default thread count it exceeds the 10 s budget. The test's assertion is on the weaker quantity, so the claim and the gate are not the same thing.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out <dir> --threads 8 --n 7
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out <dir> --threads 128 --n 1
```

*Remediation:* Measure and gate the whole-script wall time, record the thread count with it, and state in the docstring whether the budget is for the AD path or for the script.

### F4 (medium) - A zero-gradient regression has no verdict: the subject crashes with an unrelated traceback and the rel_err rule alone would pass it

*Claim under review:* The gate is rel_err < rel_err_max with rel_err = |ad - fd| / max(|ad|, 1e-30).

*Evidence:*

```json
{
  "subject_error": {
    "type": "AttributeError",
    "message": "'NoneType' object has no attribute 'detach'"
  },
  "hardened_record_rel_err": 0.0,
  "hardened_record_grad_is_none": true,
  "hardened_failed_checks": [
    "gradient_present_and_nonzero",
    "pinned_ad_grad",
    "pinned_fd_grad"
  ]
}
```

*Impact:* When the objective stops depending on the parameter both gradients vanish and the rel_err rule evaluates 0 < threshold, i.e. a vacuous PASS; the subject happens to crash one line earlier on the missing .grad attribute, so the outcome is a non-zero exit without a diagnosable verdict.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out <dir> --id M7 --runner audited
```

*Remediation:* Fail explicitly when the gradient is missing or exactly zero (the hardened gate does).

### F5 (low) - The FD reference drops non-default multipliers (latent: not reachable through the script's current API)

*Claim under review:* _cd_for(mults, cfg) is the FD reference of the benchmark.

*Evidence:*

```json
{
  "mults": {
    "nose_len_mult": 1.1
  },
  "ad_grad": -7.968965580814026,
  "fd_grad_subject_path": -8.01816676634104,
  "fd_grad_control_case": -8.01816676634104,
  "fd_grad_corrected": -7.968976633112135,
  "rel_err_subject_path": 0.006174099389445158,
  "rel_err_corrected": 1.3869175361134873e-06,
  "verdict_subject_rule": "FAIL",
  "verdict_corrected_rule": "PASS"
}
```

*Impact:* With a non-default multiplier set the FD path evaluates the default geometry while the AD path uses the multiplier, so the reported rel_err compares two different hulls and the gate fails spuriously. run_micro_bench does not expose mults today, so the defect is latent.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out <dir> --id M6 --runner audited
```

*Remediation:* Build the FD geometry from {**cfg.mults, PARAM: x0 +/- h} (the hardened runner does).

### F6 (low) - No memory number is reported although the case is not micro in memory

*Claim under review:* The AD board requires performance claims to carry wall-clock ratio and peak memory; the subject reports forward_s, backward_s and total_s only.

*Evidence:*

```json
{
  "memory_field_in_schema": false,
  "schema_numeric_properties": [
    "L",
    "ad_grad",
    "backward_s",
    "cd",
    "fd_grad",
    "fd_h",
    "forward_s",
    "n_steps",
    "re",
    "rel_err",
    "rel_err_max",
    "rho0",
    "total_s",
    "u_in"
  ],
  "groups": {
    "threads_1": {
      "omp_num_threads": 1,
      "maxrss_kb_median": 1826128,
      "maxrss_kb_max": 1942432,
      "import_baseline_maxrss_kb": 480432,
      "rollout_own_rss_kb_median": 1345696
    },
    "threads_2": {
      "omp_num_threads": 2,
      "maxrss_kb_median": 1777920,
      "maxrss_kb_max": 1961152,
      "import_baseline_maxrss_kb": 516560,
      "rollout_own_rss_kb_median": 1261360
    },
    "threads_4": {
      "omp_num_threads": 4,
      "maxrss_kb_median": 1877216,
      "maxrss_kb_max": 1921504,
      "import_baseline_maxrss_kb": 596256,
      "rollout_own_rss_kb_median": 1280960
    },
    "threads_8": {
      "omp_num_threads": 8,
      "maxrss_kb_median": 1954320,
      "maxrss_kb_max": 2115744,
      "import_baseline_maxrss_kb": 721696,
      "rollout_own_rss_kb_median": 1232624
    },
    "threads_128": {
      "omp_num_threads": 128,
      "maxrss_kb_median": 5131312,
      "maxrss_kb_max": 5131312,
      "import_baseline_maxrss_kb": 1076016,
      "rollout_own_rss_kb_median": 4055296
    }
  }
}
```

*Impact:* The process peak of the default case is dominated by the rollout itself (process peak minus the import-only baseline), not by the interpreter, and it grows strongly with the thread count. Without a reported number a memory regression of the differentiable step is invisible to this gate.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out <dir> --threads 8 --n 7
```

*Remediation:* Record the subprocess peak RSS (and the import baseline) next to the timings.

### F7 (low) - Three of the four tests do not test a regression

*Claim under review:* The subject ships 4 tests; the commit message states '4 tests PASS'.

*Evidence:*

```json
{
  "counts": {
    "passed": 4
  },
  "wall_s": 14.285681188106537,
  "best_fd2_rel_err": 1.0294630223975859e-07,
  "best_fd4_rel_err": 1.0319835816594502e-08,
  "strict_threshold_used_by_fail_test": 1e-10
}
```

*Impact:* test_micro_bench_output_schema checks key presence only (it never loads the schema), test_micro_bench_json_serialization is a dict round-trip, and test_micro_bench_fail_on_strict_threshold asserts FAIL at a threshold below the FD accuracy floor, so it exercises the comparison operator rather than a degraded gradient. Only test_micro_bench_pass carries a substantive assertion, and its timing bound is a non-deterministic quantity.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py pytest --out <dir> --target subject
```

*Remediation:* Replace the threshold trick with a real gradient-degradation injection (the audit's M4/M5 mutations) and validate the record against the schema.

### F8 (info) - The committed values reproduce to rounding level, not bitwise, across thread counts

*Claim under review:* The committed evidence JSON holds cd, ad_grad, fd_grad and rel_err.

*Evidence:*

```json
{
  "committed": {
    "cd": 17.40521167298014,
    "ad_grad": -8.018154459817154,
    "fd_grad": -8.018166766342816,
    "rel_err": 1.5348327003822083e-06
  },
  "worst_rel_diff_by_key": {
    "cd": 2.0411780939818936e-16,
    "ad_grad": 6.646255749882717e-16,
    "fd_grad": 2.2154151830025712e-13,
    "rel_err": 1.447757041768374e-07
  },
  "thread_counts_bitwise_equal": [],
  "threads_tested": [
    8,
    1,
    2,
    4
  ]
}
```

*Impact:* The pre-declared expectation was bitwise equality. The primary quantities drift by at most a few units in the last place, far below any gate; rel_err itself is a difference of nearly equal numbers, so its relative drift is amplified but still six orders below the threshold. No consequence for the verdict; the record should say 'reproduces to rounding level'.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py repro --out <dir>
```

*Remediation:* State the reproduction tolerance explicitly next to the committed evidence.

### F9 (info) - The FD reference is sound at the subject's step size; the pre-declared order window was not asymptotic

*Claim under review:* The subject compares AD against one central difference at h = 1e-3 with a 1e-4 threshold.

*Evidence:*

```json
{
  "rel_err_at_subject_h": 1.5348324781757233e-06,
  "gate_margin_at_subject_h": 65.15369033554617,
  "best_fd2": {
    "h": 0.0001,
    "rel_err": 1.0294630223975859e-07,
    "fd2": -8.018155285256512
  },
  "best_fd4": {
    "h": 0.001,
    "rel_err": 1.0319835816594502e-08,
    "fd4": -8.018154542563197
  },
  "slope_fd2_predeclared_window": 1.6043557793597147,
  "slope_fd2_asymptotic_window": 1.9143630678481294,
  "slope_fd4_asymptotic_window": 3.69728791161431,
  "central_rel_dev_at_nominal": 1.302820191616131e-07,
  "second_difference_max_over_median": 1.0321277504039246
}
```

*Impact:* The pre-declared expectation (order 2 over h >= 1e-2) is not met: that window is outside the asymptotic regime because a 1e-2 multiplier change moves the hull by about the SDF blur width. Inside 3e-4..3e-3 the second-order stencil converges at the expected order and the fourth-order stencil at about fourth order. The gate margin at the subject's step is ample.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py ladder --out <dir>
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py kink --out <dir> --n 81
```

*Remediation:* None required; a fourth-order stencil at the same h would tighten the check by two orders.

### F10 (info) - The micro case is under-resolved: no cell reaches a solid weight of one half

*Claim under review:* The default case is L=12, 10 steps, Re=1000, fp64.

*Evidence:*

```json
{
  "grid": [
    25,
    25,
    72
  ],
  "solid_weight_max": 0.49650500938712916,
  "cells_solid_gt_half": 0,
  "cells_solid_gt_0": 25736,
  "band_plan_bb": [
    [
      0,
      25
    ],
    [
      0,
      25
    ],
    [
      3,
      46
    ]
  ]
}
```

*Impact:* At this resolution the soft hull is a faint blur, so cd and the gradient are startup-transient numbers of an under-resolved geometry. They are valid as a pinned smoke reference and must not be read as a physical resistance coefficient.

*Reproduction:*

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py kink --out <dir> --n 81
```

*Remediation:* Say so in the benchmark docstring next to the pinned values.

## 5. Mutation matrix

| id | kind | mutation | subject gate | hardened gate | subject cd | subject ad_grad | subject rel_err |
|---|---|---|---|---|---|---|---|
| M0 | control | no mutation | PASS | PASS | 17.405212 | -8.018154460 | 1.535e-06 |
| M1 | common-mode | drag normalisation multiplied by 2 (the missing-q*L^2 defect class) | PASS | FAIL | 34.810423 | -16.036308920 | 1.535e-06 |
| M2 | common-mode | Reynolds number 5 % off (relaxation time changes in both paths) | PASS | FAIL | 17.403696 | -8.017703424 | 1.535e-06 |
| M3 | common-mode | force functional uses the squared solid weight | PASS | FAIL | 2.355899 | -1.631863537 | 7.510e-07 |
| M4 | ad-only | AD path detaches the solid weight of the loss (direct geometry term lost) | FAIL | FAIL | 17.405212 | 8.526797972 | 1.940e+00 |
| M5 | ad-only | AD path relaxation time offset by 1e-3 | FAIL | FAIL | 17.419925 | -8.022544736 | 5.457e-04 |
| M6 | fd-reference | non-default multiplier set; the subject FD path drops the multiplier | FAIL | PASS | 17.377061 | -7.968965581 | 6.174e-03 |
| M7 | zero-gradient | weight field decoupled from the shape parameters | CRASH:AttributeError | FAIL | n/a (crash) | n/a (crash) | n/a (crash) |

## 6. Pre-registered design

Full text: `PREREG.md` (written before any measurement).

* **Decision:** is the merged micro benchmark a fail-closed regression guard for the
  differentiable SUBOFF fast path?
* **Alternatives:** (a) accept as is, (b) accept with notes, (c) request changes, (d) escalate.
* **Hypothesis:** the rel_err gate detects AD-only gradient regressions but is blind to
  common-mode defects, and the declared schema is not enforced; both falsifiable by mutation.
* **Metrics:** subject verdict per mutation, cd / ad_grad / fd_grad / rel_err, whole-script wall
  time, process peak RSS, schema probe acceptance, FD convergence order.
* **Baseline / control:** M0 (no mutation) and the committed result JSON.
* **Pre-declared thresholds:** rel_err_max 1e-04 (the subject's own), wall limit
  10 s, pin tolerance 1e-09 relative for the
  demonstrator; none was relaxed after seeing results.
* **Stopping rule:** a check that fails twice is recorded, not retried; no large cases.
* **Variables / confounders:** thread count (controlled by an explicit cap and swept), import
  and kernel-setup overhead (measured by an import-only baseline), FD step size (ladder),
  under-resolution of the geometry (measured).
* **Repetition rationale:** 7 cold-start runs at the cap for a timing quantity with visible
  spread, 3 runs for the other thread counts, 1 run for the out-of-cap thread count;
  deterministic quantities are single-run.
* **Environment:** one CPU runner, torch 2.7.1, fp64, audit thread cap 8.
* **Analysis:** medians and min/max for timings, relative differences for values, log-log slope
  for the FD order, predicates for the findings.
* **Safety / resource limits:** no remote jobs, no accelerator, thread cap 8 (one documented
  out-of-cap run), tiny grids.
* **Interpretation limits:** the numbers describe this case on this runner; the mutation
  verdicts are properties of the gate and are runner-independent.

## 7. Checks not run

* No accelerator or GPU run (the subject case is CPU fp64).
* No fp32 / bf16 arm, no other L or step count beyond the subject default and the tiny harness
  test case.
* No CI-runner timing; the wall-clock finding is from this CPU runner only.
* No end-to-end check of the pusher / CI wiring of the subject test (only the local test run).
* The subject's git history before the merge commit was not reviewed.

## 8. Overstated claims

| claim | what the evidence supports |
|---|---|
| 'rel_err=1.53e-06' | reproduces to 2.215e-13 relative in the primary quantities on this runner; not bitwise across thread counts |
| '4 tests PASS' | true, but three of the four tests do not exercise a regression (F7) |
| '<=10 s' | true for the AD path (total_s median 0.93 s at the cap); the whole script takes 6.18-9.24 s at the cap and 14.97 s at the runner default thread count (F3) |
| 'result json schema' | a schema file exists; nothing loads it and it is open (F2) |
| 'against regressions' | holds for AD-only gradient regressions; not for common-mode defects (F1) |

## 9. Disposition and remediation

**Request changes.** Blocking: F1.

1. Pin the default-case cd, ad_grad and fd_grad in the gate (F1).
2. Validate the record against a closed schema with numeric bounds (F2).
3. Report and gate the whole-script wall time with the thread count, and the peak RSS (F3, F6).
4. Fail explicitly on a missing or zero gradient (F4).
5. Build the FD geometry from the config's multipliers (F5).
6. Replace the threshold-trick test with a gradient-degradation injection (F7).

The hardened gate in the audit tool implements 1, 2, 4 and 5 and rejects every mutation the
subject's gate accepts; it is a demonstrator, not a merged change.

## 10. Error judgment

| quantity | reference | result | <3%? |
|---|---|---|---|
| cd, ad_grad, fd_grad of the default case | committed result JSON | max relative difference 2.215e-13 | yes |
| rel_err of the default case | committed result JSON | max relative difference 1.448e-07 of a quantity that is itself 1.535e-06 | yes |
| AD gradient | central difference, h=1e-3 | rel_err 1.535e-06 | yes |
| AD gradient | fourth-order central difference, h=1e-3 | rel_err 1.032e-08 | yes |
| whole-script wall time | 10 s budget | 8.13 s median at the thread cap, 14.97 s at the runner default | no (not an error claim; a budget comparison) |

There is no experimental reference in this audit; no physical error percentage is claimed. The
result supports only the gate assessment above and is pending independent verification.

## 11. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py repro --out docs/theme-adapp-1231-1450-03
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py schema --out docs/theme-adapp-1231-1450-03
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py ladder --out docs/theme-adapp-1231-1450-03
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py kink --out docs/theme-adapp-1231-1450-03 --n 81
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --threads 8 --n 7
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --threads 1 --n 3
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --threads 2 --n 3
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --threads 4 --n 3
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --threads 128 --n 1
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M0 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M0 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M1 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M1 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M2 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M2 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M3 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M3 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M4 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M4 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M5 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M5 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M6 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M6 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M7 --runner audited
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M7 --runner hardened
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py pytest --out docs/theme-adapp-1231-1450-03 --target subject
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py pytest --out docs/theme-adapp-1231-1450-03 --target audit
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py merge --out docs/theme-adapp-1231-1450-03
PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_make_report.py --out docs/theme-adapp-1231-1450-03
```
