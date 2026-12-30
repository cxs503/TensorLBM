# T14 retest executor escaped-descendant cleanup

Status: **implementation complete, pending independent verification**.

## Problem contract

`tools/theme-siteadapt-1229-1820-70_retest_gate.py` executes an injected in-job command without node selection and writes a receipt. A timed-out or normally completed command must not leave detached descendants consuming compute. The predeclared acceptance set was four real process probes: `detached_hold`, `doublefork_hold`, `detached_close`, and `normal_exit`.

## Baseline reproduction

The frozen baseline `30d354e485b1481324438f760b14acaa9094e0e3` left **4/4** descendants alive after `run_command` returned. The three timeout probes also returned the killed child status `-9` instead of the declared timeout status `124`.

## Implementation

- Temporarily enable the Linux child-subreaper facility and restore its prior state in `finally`.
- Snapshot pre-existing direct children so unrelated work is protected.
- After normal completion or timeout, kill and reap newly adopted descendants with a bounded loop.
- Return `124` for timeout and record `descendant_cleanup` metadata in the receipt.
- Reject malformed or incomplete cleanup metadata during receipt validation.
- Reject non-finite and non-positive timeout values before launch.

No mock process is used. The probes fork real operating-system processes; liveness is read from the process table and the descendant is cleaned up by the audit if the baseline leaves it alive.

## Results

| variant | baseline alive | current alive | current rc | timed_out | elapsed_s | subreaper restored |
|---|---:|---:|---:|---:|---:|---:|
| `detached_hold` | True | False | 124 | True | 0.273641 | True |
| `doublefork_hold` | True | False | 124 | True | 0.273964 | True |
| `detached_close` | True | False | 124 | True | 0.273670 | True |
| `normal_exit` | True | False | 0 | False | 0.085637 | True |

Current escaped descendants: **0/4**. Evidence checks: **10/10**. The positive control, unrelated-child protection control, and all four historical metrics files remained acceptable.

## Tests

- New suite: 41 passed, 0 failed, 0 errors, 0 skipped.
- Related regression suites: 155 passed, 0 failed, 0 errors, 0 skipped.
- Combined: 196 passed, 0 failed, 0 errors, 0 skipped.

Raw totals and testcase identities are in `pytest.json`; the command list is in `pytest.txt`.

## Reproduce

```bash
python3 tools/theme-siteadapt-1230-0942-96_escape_cleanup.py \
  --baseline-ref 30d354e48 \
  --out docs/theme-siteadapt-1230-0942-96/results.json \
  --md docs/theme-siteadapt-1230-0942-96/results.md
python3 tools/theme-siteadapt-1230-0942-96_escape_cleanup.py \
  --check docs/theme-siteadapt-1230-0942-96/results.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  pytest -q tests/test_theme_siteadapt_1230_0942_96_retest_escape_cleanup.py
```

## Reference qualification and error judgment

The reference is the operating-system process table plus the child exit status, not a physical benchmark. The engineering indicator is escaped-descendant count: baseline 4, current 0. A physical-error question such as “是否 <3%” is **not applicable** because no physical reference exists for this infrastructure check.

## Limitations and checks not run

- Non-Linux execution was not tested; without the Linux subreaper facility the receipt records that descendant cleanup was not available.
- No remote CPU-runner timing was performed.
- The full repository test suite was not run.
- Independent model-family review is pending.
- This infrastructure result does not establish SUBOFF physical accuracy or engineering availability.

Safety note: this software check does not replace professional review or sign-off for ship-related engineering work.
