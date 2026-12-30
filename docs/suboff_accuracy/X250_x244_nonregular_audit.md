# X250 — non-regular-file open boundary audit of X244

## 1 Case and contract

X244 is a filesystem boundary gate for SUBOFF evidence archives. Its reader promises one regular, single-link file, but opens the final path before `fstat`. The reviewed failure mode is a FIFO at a required evidence path, which can block the validator before it can reject the object.

## 2 Method

Six predeclared invalid cases replace the manifest, report, or Markdown with a FIFO, directory, symbolic link, or hard link. Each gate runs in an independent subprocess with a 2-second timeout. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` archives. X250 pre-stats the final component through a directory descriptor, rejects non-regular or multi-link objects, then opens with `O_NOFOLLOW|O_NONBLOCK` and rechecks `fstat` identity before and after reading.

## 3 Results

- X244 FIFO timeouts: **3/3**.
- X244 other non-regular rejections: **3/3**.
- X250 invalid rejections: **6/6**; within timeout: **6/6**.
- Honest accepts — X244: **4/4**; X250: **4/4**.
- Crashes: **0**; audit thresholds passed: **True**; target gate pass: **False**.

| case | kind | X244 status | X244 ok | X250 status | X250 ok | X250 wall_s |
|---|---|---|---:|---|---:|---:|
| fifo_manifest | fifo | timeout | False | returned | False | 0.078889 |
| fifo_report | fifo | timeout | False | returned | False | 0.080717 |
| fifo_markdown | fifo | timeout | False | returned | False | 0.082717 |
| directory_manifest | directory | returned | False | returned | False | 0.076506 |
| symlink_report | symlink | returned | False | returned | False | 0.080133 |
| hardlink_markdown | hardlink | returned | False | returned | False | 0.079438 |

## 4 Severity-ranked findings

- **F1 high — FIFO blocks before file-type rejection.** X244 calls `os.open` without `O_NONBLOCK` and checks `fstat` only afterward. All three required-path FIFO cases exceeded the 2-second timeout.
- **F2 medium — the reader contract is not enforced at open time.** Directory, symlink, and hard-link controls were rejected, but only after or instead of an open; the implementation does not establish the promised regular-file boundary before the potentially blocking operation.
- **F3 informational — X250 closes the tested boundary.** Pre-stat plus no-follow nonblocking open rejected all six invalid objects quickly and accepted all four honest controls.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact timeout/rejection counts, four honest accepts, zero crashes, and all X250 invalid cases returning within 2 seconds.

## 6 Checks performed and not run

- Performed: pinned-artifact fixture construction; three FIFO cases; directory, symlink, and hard-link controls; independent subprocess timeouts; four honest controls; pre-stat/no-follow/nonblocking reader checks.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, transient mutate-and-restore races, retries, and rollback.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- A timeout under this harness demonstrates the blocking path; it is not a formal proof of infinite blocking on every platform.
- X250 addresses the tested non-regular-file boundary. It does not claim to detect an adversary that restores every byte and inode before the post-check.
- This is a static evidence-gate audit; no physical field cloud or solver comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x250_x244_nonregular_audit.py audit
python3 tools/suboff_accuracy/x250_x244_nonregular_audit.py check
PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x250_test_x244_nonregular_audit.py
```

X244 as a fail-closed filesystem boundary for non-regular files: **request changes**. X250 strict reference and evidence: **pending independent review**.