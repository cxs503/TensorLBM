# Adversarial audit of generated-artifact ignore-policy coverage

## 1. Case introduction

This task concerns repository staging hygiene for regenerable SUBOFF production
artifacts. Large field arrays, archives, checkpoints, and restart snapshots must
not enter Git or CI contexts; source, tests, and evidence must remain trackable.
No geometry, mesh, Reynolds number, or physical field is involved, so those case
parameters are not applicable.

| Policy parameter | Value |
|---|---:|
| Heavy-file suffixes | 12 |
| Snapshot/restart directory names | 7 |
| Probe base directories | 8 |
| Heavy-file probes | 96 |
| Snapshot probes | 56 |
| Safe source/test/evidence probes | 11 |

The engineering link is the SUBOFF production-run wall-time and effective-
efficiency account: preventing large generated files from entering checkout and
packaging paths avoids wasted I/O and storage, while safe-path probes protect
reproducibility.

## 2. Method

The legacy T15 auditor was reconstructed from its source and run unchanged. It
probes heavy files only under `benchmarks/generated` and `docs/generated`, and
checks 12 fixed safe paths. The new matrix auditor keeps Git itself as the
ignore-pattern oracle but expands the same contract to eight bases and eleven
critical safe paths.

The predeclared experiment changes only `.gitignore` rules in temporary Git
repositories. Eight mutation classes cover scoped heavy rules, scoped snapshot
rules, single-suffix and single-directory scope holes, source/test/documentation
overbreadth, and a negation that reincludes a heavy file. Four legitimate
controls and the real repository are acceptance controls. No numerical solver,
mock result, or remote job is used.

Decision rule: retain the legacy auditor only as a quick check if it falsely
accepts any predeclared mutation; use the matrix auditor as the stricter gate if
it rejects all eight mutations while accepting all four controls and the real
repository.

## 3. Calculation results

### Mutation matrix

| Mutation | Legacy | Matrix | Matrix violations |
|---|---|---:|---:|
| `heavy_scope_old_bases` | accept | reject | 72 |
| `snapshot_scope_old_bases` | accept | reject | 42 |
| `single_suffix_scope` | accept | reject | 6 |
| `single_snapshot_scope` | accept | reject | 6 |
| `source_overbroad` | accept | reject | 1 |
| `test_overbroad` | accept | reject | 1 |
| `docs_overbroad` | accept | reject | 1 |
| `negated_heavy` | accept | reject | 1 |

The legacy auditor falsely accepted **8/8**
mutations. The matrix auditor rejected **8/8**.

### Legitimate controls

| Control | Legacy | Matrix | Matrix violations |
|---|---|---:|---:|
| `global_minimal` | accept | accept | 0 |
| `global_plus_scratch` | accept | accept | 0 |
| `global_plus_tmp_suffix` | accept | accept | 0 |
| `global_plus_archived_note` | accept | accept | 0 |

The matrix auditor accepted **4/4**
controls.

### Real repository

| Metric | Observed |
|---|---:|
| Heavy probes ignored | 96/96 |
| Snapshot probes ignored | 56/56 |
| Safe probes ignored | 0/11 |
| Violations | 0 |

### Regression tests

| Command summary | Result |
|---|---:|
| New matrix tests | 31 passed |
| Combined new + legacy T15 + tracked-file hygiene tests | 92 passed |
| Failed | 0 |
| Skipped | 0 |
| Wall time | 7.078 s |

The machine-readable evidence is
`docs/theme-siteadapt-1230-0742-24_policy_matrix_evidence.json`; raw pytest output
is `docs/theme-siteadapt-1230-0742-24_policy_matrix_pytest.txt`.

## 4. Result figure

No field cloud map or physical comparison curve is generated because this task
audits Git ignore semantics and filesystem policy, not a spatial physical field.
The result figure is therefore the mutation table and the machine-readable JSON
row set, which records every rule list, legacy result, strict report, and source
digest.

## 5. Notes and limitations

- The experiment uses real Git repositories and real `git check-ignore`
  semantics; the rule sets are controlled policy fixtures, not solver data.
- The matrix auditor does not scan historical blobs, packfiles, or the Git object
  database. Already tracked large files remain the scope of the separate
  tracked-file hygiene auditor.
- The suffix and directory lists are explicit policy contracts. Adding a new
  heavy format requires a deliberate contract update rather than an implicit
  assumption.
- The legacy `all_pass` result must not be interpreted as repository-wide
  coverage: the reproduced scoped-rule counterexamples leave root, source, test,
  example, and archived-development paths unprotected.
- This is an executor-side adversarial reproduction. Different-model independent
  review has not run, so engineering acceptance is not claimed.

## 6. Error judgment and disposition

There is no experimental or analytical physical baseline, so a percentage-error
criterion and the question "is the error below 3%?" are **not applicable**. The
exact contract judgment is:

- legacy false accepts: 8/8;
- matrix rejections: 8/8;
- matrix legitimate-control accepts: 4/4;
- real-repository matrix violations: 0;
- combined regression tests: 92 passed, 0 failed,
  0 skipped.

Severity-ranked findings:

1. **High** — scoped heavy and snapshot rules are falsely accepted by the legacy
   gate, leaving 72 and
   42 matrix violations.
2. **Medium** — single-suffix and single-directory scope holes are falsely
   accepted, with 6 and
   6 violations.
3. **Medium** — source, test, and documentation overbreadth is outside the legacy
   safe-path sample; each mutation produces one safe-path violation.
4. **Medium** — a negation rule can reinclude a heavy file outside the two legacy
   bases while the legacy gate still reports success.

Disposition: **request changes** to any workflow that treats the legacy auditor
as the sole ignore-policy gate. Adopt the matrix auditor as the stricter check and
retain the legacy auditor only as a fast preliminary signal. Implementation and
tests are ready for independent review; status: pending independent review.

## 7. Reproduction

```bash
python3 tools/theme-siteadapt-1230-0742-24_policy_matrix_audit.py audit \
  --root . --output /tmp/policy-matrix-audit.json
python3 tools/theme-siteadapt-1230-0742-24_policy_matrix_audit.py experiment \
  --output docs/theme-siteadapt-1230-0742-24_policy_matrix_evidence.json
python3 tools/theme-siteadapt-1230-0742-24_policy_matrix_audit.py check \
  docs/theme-siteadapt-1230-0742-24_policy_matrix_evidence.json
PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_siteadapt_1230_0742_24_policy_matrix_audit.py \
  tests/test_theme_siteadapt_1229_2301_90_gitignore_audit.py \
  tests/test_theme_siteadapt_1229_1922_24_repo_hygiene_audit.py
```

Expected summary: `old_false_accepts=8`, `strict_rejections=8`,
`strict_control_accepts=4`, `real_strict_pass=true`.

## 8. Resource usage and provenance

Container-only Git micro-repositories and read-only repository scans. No remote
jobs, GPU jobs, or performance claims. The combined pytest wall time was
7.078 s.

- Legacy tool SHA-256: `3a85667fdcdf0b5be5a03e71d92d0d9cbf20ae626fddb8dea679fb8d413f7e82`
- Matrix tool SHA-256: `63738c4ee2900223a81153a1ad65a40267c80067259db997b3674b07aca91da3`
- Evidence schema: `1`
