# T14 strict receipt evidence gate: adversarial audit and implementation

## 1. Case introduction

This task serves the SUBOFF production-run evidence chain (`infra-for:suboff`).  T14 three-column accounting depends on a receipt proving that an in-job command ran without node selection and that captured stdout/stderr bytes match their hashes.  The physical solver is not modified; the audited object is the receipt contract around a real historical LBM smoke execution.

Canonical receipt parameters:

| item | value |
|---|---|
| command | `python3 -m tensorlbm.suboff_fast_cpu --L 12 --P 1 --threads 1 --pin none --steps 3 --warm 1 --log-every 1 --init rest --tag t14_smoke` |
| L / P / threads / steps / warm | 12 / 1 / 1 / 3 / 1 |
| node class | slow |
| affinity CPUs | 128 |
| wall time (s) | 4.62405 |
| rc | 0 |
| receipt SHA-256 | `87a564e4e3e3c8e4a8a8fd023ee0b48984f5c7b5acf7e67ca7bf9f8835572053` |

Reference qualification: the canonical receipt is archived execution evidence, not an experimental physics reference.  No drag, grid, or engineering-accuracy claim is made.

## 2. Method

The decision was whether the existing permissive `validate_receipt` path was adequate for T14 evidence.  The baseline was the existing validator; the alternative was a new strict gate that:

1. preserves all baseline execution checks while disabling the baseline's link-following stream reads;
2. closes the root, cleanup, and stream schemas;
3. requires exact integer types for `rc`, memory, threshold, affinity, and stream byte counts;
4. requires explicit UTC timestamps and checks decimal-GB consistency;
5. requires distinct plain-basename stream files; and
6. reads each stream from one regular, single-link, no-follow snapshot and binds size/hash to those exact bytes.

The predeclared decision rule was: baseline false accepts = 12/12, strict rejections = 12/12, strict crashes = 0, historical receipt accepted = 1/1, legal controls accepted = 6/6, and expected finding codes present = 12/12.  The rule was registered before implementation.  Each mutation changes one concept; filesystem cases use real links in a temporary directory.  A crash is counted separately and never as a pass.

## 3. Results

| metric | observed | predeclared threshold |
|---|---:|---:|
| baseline false accepts | 12/12 | 12/12 |
| strict rejections | 12/12 | 12/12 |
| strict crashes | 0 | 0 |
| expected codes present | 12/12 | 12/12 |
| historical receipt accepted | 1/1 | 1/1 |
| legal controls accepted | 6/6 | 6/6 |
| focused pytest | 28 passed, 1 warning in 0.94s | >=24 passed |
| related regression pytest | 150 passed, 1 warning in 6.50s | all passed |

Mutation-level evidence:

| mutation | severity | baseline | strict | strict error codes |
|---|---|---|---|---|
| float_rc | HIGH | accepted | rejected | rc_type |
| float_affinity | HIGH | accepted | rejected | affinity_cpus_type |
| float_mem_total | HIGH | accepted | rejected | mem_total_kb_type |
| naive_utc | HIGH | accepted | rejected | non_utc_timestamp |
| non_utc_offset | HIGH | accepted | rejected | non_utc_timestamp |
| float_stream_bytes | MEDIUM | accepted | rejected | stream_bytes_type |
| extra_root_key | MEDIUM | accepted | rejected | unknown_root_field |
| extra_stream_key | MEDIUM | accepted | rejected | unknown_stream_field |
| mem_gb_mismatch | HIGH | accepted | rejected | mem_total_gb_mismatch |
| symlink_stdout | HIGH | accepted | rejected | stream_symlink |
| hardlink_stdout | HIGH | accepted | rejected | stream_hardlinked |
| shared_stream_file | MEDIUM | accepted | rejected | stream_files_not_distinct |

Legal controls:

| control | strict outcome |
|---|---|
| historical_receipt | accepted |
| fresh_generated_receipt | accepted |
| explicit_plus_zero_utc | accepted |
| metadata_only | accepted |
| disabled_subreaper_control | accepted |
| empty_stream_control | accepted |

Machine-readable source: `audit.json`.  Test summaries: `pytest_output.txt`.  The audit also pins the baseline tool, strict tool, and canonical receipt SHA-256 values.

## 4. Figures

No field plot is included because this is a backend evidence-contract audit: there is no velocity, pressure, or geometry field, and a decorative plot would not add evidence.  The mutation and control tables above are the result figures for this task.

## 5. Notes and limitations

- The memory unit convention is decimal GB for this receipt field: `mem_total_gb_decimal = mem_total_kb / 1e6`.  An initial KiB-to-GiB interpretation was rejected by the canonical receipt and corrected before acceptance.
- The baseline stream check follows links and accepts numeric aliases; the strict gate composes the existing single-link no-follow snapshot primitive rather than duplicating filesystem policy.
- The strict gate is additive.  Existing T14 metrics gates and tests were not modified.
- The audit and implementation were produced in the same worker context; this is not independent model-family verification.  Engineering acceptance remains pending.
- No remote job was submitted.  Container tests are micro-scale contract tests, not a production performance measurement.
- This infrastructure evidence does not replace professional review or sign-off for ship safety applications.

## 6. Error judgment

The task has no physical reference value, so the question "is the error <3%?" is not applicable.  The relevant errors are contract false-accept and crash rates: baseline false accepts 12/12; strict false accepts 0/12; strict crashes 0/12.  These results support replacing the permissive receipt path with the strict gate, but do not establish SUBOFF engineering accuracy or production performance.

Disposition: request changes to the permissive receipt path; implementation complete, pending independent verification.
