# Strict artifact path contract hardening

## 1. Case and contract

Remote calculation artifacts are transferred as tar archives and consumed by a
strict schema-1 auditor before extraction.  The path contract is intended to be
portable and fail closed.  The pre-change auditor rejected absolute paths,
backslashes, non-canonical components, and case-insensitive duplicates, but it
accepted Windows alternate data streams, reserved device names, trailing dot or
space aliases, forbidden Windows characters, and control characters.

The affected infrastructure serves SUBOFF production evidence transfer: a path
alias can overwrite or misidentify a returned artifact even when file bytes and
MD5 values are internally consistent.  This task does not change the physical
solver or claim any change in drag accuracy.

## 2. Method

The decision was whether the existing strict path gate was sufficient for
portable artifact names.  The alternative was to retain the old gate.  The
predeclared outcome was binary: reject every non-portable mutation and accept
every legal control.

- Built 20 real one-file tar archives, each with a valid
  schema-1 manifest and matching MD5, covering alternate data streams, reserved
  devices, trailing dot/space aliases, forbidden characters, and controls.
- Built 8 legal control archives covering nested paths,
  Unicode, internal spaces/dots, reserved-name prefixes, and `COM10`.
- Ran the same probe before and after the change.  The probe records the auditor
  SHA-256 so the checked evidence is bound to the exact implementation.
- Added strict-unpack integration tests to confirm rejection occurs before the
  destination is created, plus a legal strict pack/unpack round trip.
- Ran the new tests together with the existing artifact pack, contract,
  snapshot, same-inode, and baseline suites.

No tolerance was tuned after observing results.  The stopping rule was one
before/after run followed by the full focused regression suite.

## 3. Results

| Metric | Before | After |
|---|---:|---:|
| Non-portable mutations accepted | 20/20 | 0/20 |
| Non-portable mutations rejected | 0/20 | 20/20 |
| Declared error-code matches | 0/20 | 20/20 |
| Legal controls accepted | 8/8 | 8/8 |
| Legal controls rejected | 0/8 | 0/8 |

| Rejection code | Cases | Old accepts | New rejects |
|---|---:|---:|---:|
| `alternate_data_stream` | 3 | 0 | 3 |
| `control_character` | 1 | 0 | 1 |
| `trailing_dot_or_space` | 6 | 0 | 6 |
| `windows_forbidden_character` | 2 | 0 | 2 |
| `windows_reserved_name` | 8 | 0 | 8 |

Focused pytest evidence: **175 passed, 0 failed,
0 skipped**, exit code **0**.

Raw evidence:

- `before.json`: old auditor accepted all 20 mutations.
- `after.json`: fixed auditor rejected all 20 mutations with
  the declared codes and accepted all 8 controls.
- `test_evidence.json` and `pytest.txt`: command, exit code, counts, and log.

## 4. Figures

No field plot or comparison curve is included because this is a backend
contract audit with no physical field, mesh, or benchmark observable.  The
machine-readable before/after tables and pytest log are the evidence artifacts.

## 5. Notes and limits

- The probe creates and audits real tar archives; it does not mock the auditor.
- Tests ran on the available Linux CPU environment.  Windows filesystem alias
  behavior was not executed; the change enforces the portable naming contract
  before extraction.  Windows runtime verification remains not_run.
- The gate is structural and is not an authenticity mechanism: a caller that
  controls both manifest and archive can still declare different legitimate
  content.  MD5 remains the schema-1 integrity digest.
- Existing legacy unpack behavior is unchanged; the new checks apply to the
  opt-in strict auditor.
- No remote job was used.  No solver result, physical reference, or engineering
  acceptance is claimed.  Independent review remains pending.

## 6. Error determination

There is no experimental or analytical physical reference in this task, so the
question “whether error is <3%” is **not applicable**.  The relevant contractual
outcomes are the observed false-accept rate, reduced from
20/20 to 0/20,
and the legal-control acceptance rate, retained at
8/8.  The reference qualification is the
portable filesystem naming contract, not a measured physical datum.

## Reproduction

```sh
python3 tools/theme-siteadapt-1230-2037-52_windows_path_probe.py --label after --out docs/theme-siteadapt-1230-2037-52/after.json
python3 tools/theme-siteadapt-1230-2037-52_windows_path_probe.py --check docs/theme-siteadapt-1230-2037-52/after.json
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme-siteadapt-1230-2037-52_windows_path_contract.py tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py tests/test_theme_siteadapt_1229_1912_19_strict_contract.py tests/test_theme_siteadapt_1229_2353_26_archive_snapshot.py tests/test_theme_siteadapt_1230_0055_49_same_inode_guard.py tests/test_theme_siteadapt_1230_1141_50_baseline_guard.py
```
