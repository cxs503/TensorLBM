# Adversarial audit of the merged production common-GEMM route

## 1. Case and contract

The audited change connects the two collision matrix products of the production SUBOFF fast
path to the shared dispatcher `tensorlbm.gemm_step._mm_out`.  The default `torch` arm must stay
bitwise identical to the direct `torch.mm` calls it replaced; the opt-in `smallk` arm
(`TENSORLBM_GEMM_MM=smallk`) must not change the drag history.  The published evidence reports a
`Backend recorded` column, a bitwise field/drag comparison and a single-shot step time per arm.

This audit asks four questions that the published evidence does not answer:

1. **Which kernel actually executed** for each collision product, as opposed to which backend
   name the run summary recorded?
2. Do the field digests and drag histories of the two arms agree, and do they agree with the
   published evidence?
3. Is the published single-shot step-time ratio reproducible under an interleaved A/B with
   repetitions?
4. What is the dispatcher's fallback surface (silent fallbacks, thread contract, autograd
   behaviour)?

| Parameter | Value |
|---|---:|
| L | 20.0 |
| Grid (nz, ny, nx) | 42 x 42 x 120 |
| Cells | 211680 |
| Processes | 1 |
| Threads per rank | 2 |
| Pinning | none |
| Warm steps | 2 |
| Measured steps | 20 |
| Re | 1000.0 |
| Inlet velocity | 0.06 |
| Tau | 0.5036 |
| Stream / init | slice / uniform |
| C_T normalisation | `F_x / (0.5 rho0 u_in^2 A_ref)`, `A_ref = 2 pi (r/L) L^2 = 146.632 lu^2` |
| Kernel variant | portable (no SVE / SME / non-temporal store), `MAX_K = MAX_R = 32`, float32/float64 |

## 2. Method

Nothing in the production sources was modified.  Three new tools carry the task prefix:

* `tools/theme_siteadapt_1229_1943_42_route_audit.py` — runs the production CLI in fresh
  subprocesses, recomputes every derived quantity from the raw run outputs (final field file,
  force history), and writes one evidence JSON.
* `tools/theme_siteadapt_1229_1943_42_route_probe_child.py` — launched instead of
  `python -m tensorlbm.suboff_fast_cpu`; because the production workers use the `spawn` start
  method, this wrapper is re-imported as the main module of every worker, where a post-import
  hook wraps `small_k_mm_out` and counts **executed** kernel calls per product shape.  A 20 ms
  sampler records the peak OS thread count of the worker.  Probe runs are never used for timing.
* `tools/theme_siteadapt_1229_1943_42_route_verify.py` — fail-closed contract over the evidence:
  recomputed digests, executed-kernel counts per production product, thread observation,
  repetition count, pairing and timing claims.

Design of the measurement (fixed before the runs):

* **Interleaved A/B with pairs.**  Two discarded warm-up runs (one per arm), then 10 pairs; the
  order inside a pair alternates.  A pair is the unit of analysis because the shared runner's
  load drifts over minutes.
* **Predeclared decision rule for the published speed-up claim.**  Supported only if the per-arm
  `[min, max]` step-time ranges are disjoint *and* the median ratio is at least 1.2.  A second
  stage of 5 further pairs was added after the first stage because the ranges overlapped; all
  runs of both stages are kept in the evidence and the rule is applied to the pooled sample.
* **Fallback hunt.**  10 further instrumented runs of the opt-in arm, because a timing run is
  uninstrumented and a slow run cannot otherwise be told apart from a silent fallback.
* **Operator micro timing.**  15 interleaved repetitions per product at the production width,
  same thread budget for both arms, descriptive only (no utilisation or efficiency claim).

## 3. Results

### 3.1 Executed kernel evidence

| Arm | Product | Calls | Executed by the kernel | Fell back |
|---|---|---:|---:|---:|
| torch | 4x19 @ 19x211680 | 0 | 0 | 0 |
| torch | 19x29 @ 29x211680 | 0 | 0 | 0 |
| smallk | 4x19 @ 19x211680 | 22 | 22 | 0 |
| smallk | 19x29 @ 29x211680 | 22 | 22 | 0 |

Peak OS threads of the worker: 3 (torch probe), 3 (smallk probe), at most 4 across the 10 hunt
runs, against a requested budget of 2 — the opt-in kernel honours the `--threads` contract.

### 3.2 Numerical equivalence

All 22 runs of the evidence (20 timing + 2 probe) and all 10 hunt runs produced

* field digest `f7cb445e14d7768a34f206f1325e4621ee241278a1c26d843841ab5bcd877e09`
  (shape `[19, 42, 42, 120]`, float32, finite),
* drag-history digest `c94b4f8392e7eb5a881ef29f02921af57050c1f2f3b39539b4e16c91c99e2017`,
* maximum relative C_T difference between any two runs `0.0`.

Both digests are **identical to the published evidence** (`result.json` both arms and
`baseline.json`), so the published bitwise claims are independently reproduced.  The published
internal claims were recomputed from their own stored histories and match.  `C_T` is still in
its start-up transient at step 20 (`C_T(1) = 15.9504`, `C_T(20) = 3.19733`); no steady-state or
physical accuracy claim is made.

### 3.3 Step time (10 interleaved pairs)

| Arm | n | median ms/step | min | max |
|---|---:|---:|---:|---:|
| torch | 10 | 43.984 | 42.537 | 56.697 |
| smallk | 10 | 25.096 | 23.608 | 43.055 |

| Quantity | This audit | Published |
|---|---:|---:|
| torch median ms/step | 43.984 | 42.749 |
| smallk median ms/step | 25.096 | 24.737 |
| ratio of medians | 1.7526 | 1.7281 |
| paired median ratio | 1.7360 | n/a (single shot) |
| pairs with the opt-in arm faster | 10 / 10 | n/a |
| per-arm ranges disjoint | no | n/a |

Per-pair ratios: 1.781, 1.544, 1.104, 1.817, 1.767, 1.687, 1.705, 1.826, 1.003, 2.274.  Two
opt-in runs (pairs `s1-r3`, `s2-r4`) ran at the default arm's speed; the predeclared rule is
therefore **not** met, while direction and magnitude reproduce the published ratio within 1.4 %.

### 3.4 Operator micro timing (production width, 2 threads, 15 interleaved repetitions)

| Product | torch.mm median ms | kernel median ms | ratio | bitwise equal |
|---|---:|---:|---:|---|
| 19x29 @ 29x211680 | 27.399 | 10.438 | 2.625 | yes |
| 4x19 @ 19x211680 | 10.188 | 6.626 | 1.538 | yes |

The two products account for 37.6 ms of the default step and 17.1 ms of the opt-in step, which
explains the observed 19 ms step-time difference without invoking any other mechanism.

### 3.5 Fallback hunt (10 instrumented opt-in runs)

44 of 44 kernel calls executed in every run (`calls = used = 44`, `fallback = 0`); step time
median 25.881 ms, min 25.053, max 36.805.  The two slow runs of the hunt (34.9 and 36.8 ms) still
executed the kernel on every call, so the slow opt-in runs in the A/B are load noise and **not**
silent fallbacks.

### 3.6 Dispatcher semantics (in-process probe)

| Case | Requested | Outcome | Kernel executed | Result vs `torch.mm` |
|---|---|---|---:|---|
| out shape mismatch | torch | RuntimeError | 0 | - |
| unknown backend name | not-a-backend | ValueError | 0 | - |
| `requires_grad` input | torch | RuntimeError | 0 | - |
| `requires_grad` input | smallk | returns | 1 | non-differentiable, `grad_fn = None` |
| K = 33 (> MAX_K) | smallk | returns | 0 | bitwise equal |
| R = 33 (> MAX_R) | smallk | returns | 0 | bitwise equal |
| bfloat16 operands | smallk | returns | 0 | bitwise equal |
| non-contiguous `out` | smallk | returns | 0 | bitwise equal |
| `out` dtype mismatch | smallk | RuntimeError | 0 | - |
| `mode="float32"` forward | smallk | returns | 1 | bitwise equal |
| production shapes, float32/float64 | smallk | returns | 4 | bitwise equal |

### 3.7 Published evidence under the strict contract

`route_verify.py --published docs/theme_siteadapt_1229_1722_25/result.json` reports four
violations: `executed_kernel_missing` for both arms and `timing_repetitions` for both arms.  The
audited evidence passes the same contract with zero violations, including the source-digest
check.

## 4. Findings

| # | Severity | Finding | Evidence |
|---|---|---|---|
| F1 | medium (evidence integrity) | The run summary records the *requested* dispatcher name (`gemm_backend = os.environ["TENSORLBM_GEMM_MM"]`).  Five probed conditions fall back silently while the summary still says `smallk`, so a route evidence table built from the summary cannot distinguish an executed kernel run from a fallback. | sections 3.6, 3.7 |
| F2 | low (code) | Under the opt-in arm, `_mm_out` with a grad-requiring input returns a tensor with `requires_grad = False` and `grad_fn = None`, whereas the default arm raises.  A caller that misuses the inference-only helper loses the autograd connection silently instead of loudly.  The production fast path never passes grad-requiring tensors. | section 3.6 |
| F3 | informational | The published speed-up reproduces in direction (10/10 pairs) and magnitude (paired median 1.736 vs published 1.728), but the predeclared disjoint-range rule was not met because two of ten opt-in runs were slow.  The fallback hunt shows those runs still executed the kernel. | sections 3.3, 3.5 |
| F4 | informational | The published `source_sha256` for `gemm_step.py` does not match this tree because a later unrelated commit added relaxation-time validation; `_mm_backend`, `_mm`, `_mm_out` and `_smallk_mm` are byte-identical between the audited revision and this tree, and `suboff_fast_cpu.py` matches. | section 5 |

Recommended remediation (not applied by this audit, which only adds files):

* record the executed dispatcher in the run summary (for example a counter of kernel hits and
  fallbacks next to the requested name) and have route evidence carry it;
* make the opt-in arm reject grad-requiring inputs the way the default arm does.

## 5. Verification

```
PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_1943_42_route_audit.py \
  tests/test_theme_siteadapt_1229_1722_25_suboff_gemm_route.py \
  tests/test_gemm_step.py tests/test_small_k_gemm.py        -> 249 passed, 0 failed, 0 skipped
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_suboff_fast_cpu.py
                                                          ->   6 passed, 0 failed, 0 skipped
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1943_42_route_verify.py \
  --evidence docs/theme_siteadapt_1229_1943_42/evidence.json --require-source-match
                                                          -> exit 0, 0 violations
```

The 26 new tests cover: the committed evidence passing the contract (with and without the
source-digest check), the published evidence failing it, 15 evidence mutations that must each be
rejected with a specific code (field digest, drag value with and without digest update, silent
fallback, missing product, contaminated default arm, thread oversubscription, missing thread
observation, single timing run, failed run, non-finite history, duplicate run id, pair claim,
micro-timing claim, unsupported speed-up), the executed-kernel counts, the semantics matrix, the
fallback hunt, the probe child's import hook, the verifier CLI exit codes, and a micro re-run of
the audit tool.  Logs: `docs/theme_siteadapt_1229_1943_42/pytest.txt`.

Reproduction:

```bash
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1943_42_route_audit.py \
  --out docs/theme_siteadapt_1229_1943_42/evidence.json --stage s1 \
  --L 20 --steps 20 --warm 2 --threads 2 --reps 5 --skip-probe --skip-semantics --skip-micro
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1943_42_route_audit.py \
  --out docs/theme_siteadapt_1229_1943_42/evidence.json --extend docs/theme_siteadapt_1229_1943_42/evidence.json \
  --stage s2 --L 20 --steps 20 --warm 2 --threads 2 --reps 5 --skip-probe --skip-semantics --skip-micro
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1943_42_route_audit.py \
  --out docs/theme_siteadapt_1229_1943_42/evidence.json --extend docs/theme_siteadapt_1229_1943_42/evidence.json \
  --stage s3 --L 20 --steps 20 --warm 2 --threads 2 --skip-timing \
  --published docs/theme_siteadapt_1229_1722_25/result.json \
  --published-baseline docs/theme_siteadapt_1229_1722_25/baseline.json
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1229_1943_42_route_audit.py \
  --hunt 10 --hunt-out docs/theme_siteadapt_1229_1943_42/fallback_hunt.json --stage h1 \
  --L 20 --steps 20 --warm 2 --threads 2
```

## 6. Error judgment and limitations

| Quantity | Reference | Difference | Below 3 %? |
|---|---|---:|---|
| Field digest, both arms | published `result.json` and `baseline.json` | exact SHA-256 match | yes |
| C_T history digest, both arms | published `result.json` | exact SHA-256 match | yes |
| C_T maximum relative difference between arms | default arm | 0.0 | yes |
| Default arm median ms/step | published 42.749 | +2.9 % | yes |
| Opt-in arm median ms/step | published 24.737 | +1.5 % | yes |
| Ratio of medians | published 1.7281 | +1.4 % | yes |
| Operator results, kernel vs `torch.mm` | `torch.mm` | bitwise equal | yes |

No experimental drag reference is used, so no physical-accuracy claim is made; the 20-step
window is a start-up transient.  Timings come from a shared CPU runner without exclusive
allocation, so no utilisation, effective-efficiency or waste claim is made; they are used only
to check whether a published ratio reproduces.  The comparison is limited to `L = 20`, one
process, float32 and 20 measured steps; multi-process scaling and the wider kernel variants
(SVE / SME) were not exercised.  Executor verification is not independent; the result is pending
independent review.
