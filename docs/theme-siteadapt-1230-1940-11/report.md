# SME FP64 application benchmark output-witness hardening

## 1. Case and acceptance contract

The SME FP64 application arm is used as performance evidence for the SUBOFF fast path. This change does not make a physical accuracy or speed claim. It closes an evidence-integrity gap: a GEMM route that stops writing, or writes non-finite values, could previously finish with no `error` and still be consumed as a successful application timing record.

| parameter | value |
|---|---:|
| lattice | D3Q19 |
| dtype | float64 |
| L | 4 |
| grid (nz, ny, nx) | 8, 8, 24 |
| workers P | 1 |
| timed steps | 40 |
| warmup steps | 1 |
| GEMM calls per worker | 82 |

Predeclared faults: eight no-write cases (first/second GEMM, stop after call 1/2/3/4) and four non-finite injection cases (first/second GEMM, stop after call 1/2).

## 2. Method

1. A spawnable probe worker patches `torch.mm` only inside the child process and encodes the fault in the existing tag field; no production test hook was added.
2. Before every warmup and timed step, the benchmark poisons the two GEMM output regions (`rhoJ` and `fpost`) with NaN outside the timed interval.
3. Immediately after each step, and outside the timed interval, the worker requires finite streamed populations and collision output.
4. The parent rejects any success-shaped worker record whose `finite` flag is missing or not exactly true.
5. The probe runs all 12 faults plus an unmodified legal control and binds the evidence to SHA-256 hashes of the benchmark and probe worker.

## 3. Results

| metric | pre-fix evidence | fixed evidence |
|---|---:|---:|
| fault cases | 12 | 12 |
| faults returning success | 12 | 0 |
| faults returning error | 0 | 12 |
| successful finite records | 6 | 0 |
| successful non-finite records | 6 | 0 |
| legal control passed | True | True |
| status | LEGACY_FALSE_ACCEPTS | PASS |

Per-fault fixed outcome:

| case | rejected | error |
|---|---:|---|
| no_write-first-after-1 | True | AssertionError: non-finite application output after timed step 0 |
| no_write-first-after-2 | True | AssertionError: non-finite application output after timed step 0 |
| no_write-first-after-3 | True | AssertionError: non-finite application output after timed step 1 |
| no_write-first-after-4 | True | AssertionError: non-finite application output after timed step 1 |
| no_write-second-after-1 | True | AssertionError: non-finite application output after warmup step 0 |
| no_write-second-after-2 | True | AssertionError: non-finite application output after timed step 0 |
| no_write-second-after-3 | True | AssertionError: non-finite application output after timed step 0 |
| no_write-second-after-4 | True | AssertionError: non-finite application output after timed step 1 |
| nonfinite-first-after-1 | True | AssertionError: non-finite application output after timed step 0 |
| nonfinite-first-after-2 | True | AssertionError: non-finite application output after timed step 0 |
| nonfinite-second-after-1 | True | AssertionError: non-finite application output after warmup step 0 |
| nonfinite-second-after-2 | True | AssertionError: non-finite application output after timed step 0 |

Legal control:

```json
{
  "error": null,
  "fallback_calls": 82,
  "finite": true,
  "grid": [
    8,
    8,
    24
  ],
  "native_calls": 0,
  "reported": null,
  "sample_count": 40,
  "steps": 40,
  "success": true,
  "warmup": 1,
  "worker_count": 1
}
```

Test evidence:

| suite | exit code | raw summary |
|---|---:|---|
| pytest_audit | 0 | 65 passed, 1 warning in 5.45s |
| pytest_deadline | 0 | 41 passed, 1 warning in 29.33s |
| pytest_focused | 0 | 29 passed, 1 warning in 61.13s (0:01:01) |
| pytest_output_witness | 0 | 35 passed, 1 warning in 7.24s |
| pytest_shm_cleanup | 0 | 17 passed, 1 warning in 25.76s |
| pytest_sme_f64 | 0 | 6 passed, 8 skipped, 1 warning in 5.29s |

## 4. Figures

No figure is included. This is a backend evidence-integrity and failure-injection task; it has no physical field cloud or analytic/reference curve. The relevant visual evidence is the fault table and raw JSON records above.

## 5. Notes and limitations

- The witness proves no-write/partial-write and non-finite rejection; it does not prove correctness of a route that writes plausible but wrong finite values.
- Poisoning and finite checks are outside the timed interval, but they change cache state before each step. No performance improvement or regression claim is made.
- The legal control remains finite with 82 fallback GEMM calls and 40 timing samples.
- The historical deadline evidence was regenerated because its validator binds the benchmark source hash; the rerun preserved 9/9 checks.
- The prefix JSON retains the pre-fix probe-worker hash under the current worker filename after a spawn-compatibility rename; the fixed JSON hash matches the current worker.
- No remote job was used. Results are container micro-scale implementation evidence, pending independent review.

## 6. Error judgment and disposition

Physical error against experiment/reference: **not applicable**. This task has no physical reference datum, so the question “是否 <3%” cannot be answered as a physics accuracy claim. The implementation contract result is 12/12 predeclared faults rejected after the change, with the legal control unchanged in finiteness and call count. Disposition: **implementation complete, pending independent verification**.
