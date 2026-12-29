# BF16 SME GEMM for the neural-geometry surrogate training step

**BLOCKED — the arm64 native probe did not start within 5984 s of queue wait, so BF16 SME correctness and performance remain unmeasured.**

目前不能回答「bf16 算力能用起来吗」：内核、加载器、训练臂、测试和基准脚本已完成并通过容器回落验证，但 arm64 原生探针在队列中超过 5984 秒未获调度；按两小时队列不可用退出条件收口，不把未运行的原生路径算作已验证能力。

## 1. Case, workload, and acceptance contract

The target is the full-batch MLP in `examples/hybrid_compute_demo/nn_surrogate.py`:
`518 -> 4096 -> 1024 -> 1`, with ReLU after the first two hidden layers.  The
input contains six condition/time parameters and 512 downsampled density
values.  Each arm uses seed 7, Adam at learning rate `1e-3`, MSE loss, and 60
epochs unless a row explicitly says otherwise.

The three forward products are `B x 518 by 518 x 4096`,
`B x 4096 by 4096 x 1024`, and `B x 1024 by 1024 x 1`.  Backward products are
their transposed counterparts.  The demonstration batch is small (at most 1800
rows for the six-design-point plan), so the experiment is configured to scan larger
batches to look for a useful BF16 crossover.

Predeclared gates (see `docs/evidence/gemm_sme_bf16/experiment_plan.json`):

- SME versus torch BF16 matmul: maximum relative error `<= 1e-2`.
- BF16-SME final train and validation loss versus FP32: ratio `<= 1.02`.
- Every recorded loss must be finite.
- A `DONE` training claim at the real batch requires speedup `>= 1.0x`.
- Error versus FP32 on BF16-quantized inputs is reported, not gated.

The error metric is the maximum absolute difference divided by the maximum
absolute reference value, matching the existing SME FP64 test convention.  It
is not an elementwise relative error near zero.

## 2. Method

### 2.1 Native kernel

`src/tensorlbm/kernels/sme_bf16_gemm.c` implements row-major
`C[M,N] = A[M,K] @ X[K,N]` with BF16 inputs and FP32 output.  It uses inline
assembly rather than ACLE, matching the portability constraint of the existing
FP64 kernel.

The selected instruction form is the **unpacked B16B16 outer product**:
`BFMOPA ZA.S, ..., Z.H, Z.H`.  Native BF16 tensors are already contiguous
16-bit values, so the unpacked form can load them directly.  The packed form
would require reinterpreting pairs of BF16 values as 32-bit words and an extra
packing pass, with no benefit for this storage layout.  Both forms accumulate
into FP32; the choice here is therefore about data movement, not arithmetic
precision.

At a 512-bit streaming vector length, the kernel uses a `16 x 16` FP32 ZA tile.
It packs the A panel once in K-major order, processes complete 16-column tiles
with predicated 16-element BF16 loads, and stores 16 FP32 rows from ZA.  M tails
are zero-padded and copied back.  K needs no vector tail because each outer
product consumes one K value.  The short final N band uses portable scalar
FP32 accumulation; in particular, the `1024 -> 1` layer does not use a wasteful
16-column SME tile.  OpenMP parallelizes row-tile by column-band rectangles.

The extra memory is `O(K * ceil(M/16) * 16 * 2)` bytes for the packed A panel.
The native path is opt-in through `TENSORLBM_SME_BF16_GEMM=1`; thread count is
controlled by `TENSORLBM_SME_BF16_THREADS`.  The shared loader probes
`/proc/cpuinfo` and `getauxval` for SVE, SME, and BF16, builds with the system
compiler into a content-addressed `/tmp/tensorlbm_sme_bf16_gemm` cache, and
falls back to torch on a missing feature, unsupported vector length, or build
failure.  Public matrix helpers reject non-CPU/non-BF16 inputs.

### 2.2 Autograd and training integration

The autograd function saves BF16 A and X, runs the forward product through SME
when available, and computes `dA = grad @ X^T` and `dX = A^T @ grad` through the
same kernel after casting the FP32 output gradient to BF16.  Gradients are
returned as BF16.  The backward path is first-order only
(`once_differentiable`).

`nn_surrogate.py` gains an optional `_SmeBf16Linear`.  It initializes in FP32
and then casts to BF16, exactly matching the existing torch-BF16 arm's random
initialization for the same seed.  The SME product produces FP32, bias is added
in FP32, and the result is cast back to BF16 before ReLU.  The default FP32 and
torch-BF16 paths remain torch Linear.  The documented `--dtype both` dispatch
was also restored to iterate FP32 then BF16; the previous tuple wrapping made
that documented mode fail before training.

### 2.3 Controlled comparisons

The microbenchmark uses identical BF16 operands for SME and torch BF16, and
BF16-quantized operands cast to FP32 for torch FP32 and the system BLAS SGEMM.
It rotates route order deterministically, performs two warmups and five timed
calls by default, and reports median milliseconds and GFLOP/s.  Threads are
`1`, `16`, and `64`; the 64-thread run is bound across two NUMA domains.

The training A/B runs FP32, torch BF16, and BF16-SME in one job on one node with
the same synthetic 518-dimensional data, seed, architecture, optimizer, and 60
epochs.  Arm order rotates by batch.  These synthetic data are only timing and
numerical-stability inputs; they are not evidence of neural-geometry surrogate
accuracy.  A single CPU profile per arm reports the self-CPU-time share of
`aten::mm`, `aten::addmm`, and the wrapped SME call.

## 3. Results

### 3.1 Runtime probe and native build

| Item | Result |
|---|---|
| Probe job | `smeb16_probe_4` |
| Queue wait | 5984.379565 s |
| Remote output | 0 bytes |
| Native build | not_run |
| Runtime features | not_run |
| B=2048 three-layer smoke | not_run |

The scheduler tunnel was up, but the job remained pending until the queue-inclusive timeout.  A longer follow-up probe was cancelled after the two-hour exit condition was met.  See `docs/evidence/gemm_sme_bf16/remote_blocker.json`.

No runtime feature evidence was produced because the probe never started.  The planned evidence path is `docs/evidence/gemm_sme_bf16/probe.json`; hardware would be described only by instruction-set family.

### 3.2 Numerical equivalence

| Comparison | Shapes | Maximum relative error | Gate | Status |
|---|---:|---:|---:|---|
| SME vs torch BF16 | 18 forward/backward real-shape products | not_run | `<= 1e-2` | BLOCKED |
| SME vs FP32 on BF16-quantized inputs | same | not_run | report only | BLOCKED |

No native numerical claim is made.  The container tests exercise the torch fallback, dtype rejection, autograd wrapper, dispatch toggle, and training-arm initialization; they do not execute the arm64 assembly.

No raw per-shape values were produced; the planned evidence path is `docs/evidence/gemm_sme_bf16/equivalence.json`.  The FP32 comparison would be diagnostic only: BF16 input rounding is not an FP32 correctness target.

### 3.3 Loss curves and training A/B

| Batch | Arm | s/epoch | Speedup vs FP32 | Blind RMSE | Train/val loss ratio | GEMM share | Status |
|---:|---|---:|---:|---:|---:|---:|---|
| 1800 | FP32 | not_run | 1.0x baseline | not_run | 1.0 | not_run | BLOCKED |
| 1800 | torch BF16 | not_run | not_run | not_run | not_run | not_run | BLOCKED |
| 1800 | BF16-SME | not_run | not_run | not_run | not_run | not_run | BLOCKED |

No 60-epoch loss curve was produced because the remote training job was cancelled before start.  The `<= 2%` final-loss gate and the all-finite gate are therefore **not_run**, not passed.

No per-epoch data were produced; the planned evidence path is `docs/evidence/gemm_sme_bf16/training_ab.json`.

### 3.4 Microbenchmark and crossover

| Threads | Batch grid | Routes | Median ms / GFLOP/s | Status |
|---:|---|---|---|---|
| 1 | 2048, 8192, 32768, 131072 | SME, torch FP32, torch BF16, system BLAS | not_run | BLOCKED |
| 16 | same | same | not_run | BLOCKED |
| 64 | same | same | not_run | BLOCKED |

The crossover batch is unknown.  There is no measured basis for claiming either a BF16 speedup or a BF16 slowdown.

No raw rows or timed samples were produced; the planned evidence paths are `docs/evidence/gemm_sme_bf16/micro_1.json`, `micro_16.json`, and `micro_64.json`.

## 4. Figures

No result figure is emitted because the remote jobs produced no numerical data.  The platform progress report states this explicitly rather than substituting a mock or fallback plot.  The repository keeps only JSON/Markdown evidence.

## 5. Notes, limitations, and adversarial review

- The third layer has `N=1` and therefore uses the portable scalar N-tail.  A
  three-layer training claim does not mean every layer is native.
- The packed A panel can be large at `B=131072`; peak memory is workload
  dependent.
- The profiler share is a self-CPU-time decomposition, not a wall-clock causal
  attribution.
- Slow-batch readings are retained as controls and excluded from fast-batch
  conclusions.
- The full repository suite was not run: collection finds more than 21,000
  tests and 40 optional-dependency collection errors.  The targeted
  GEMM/collision regression set was run; the remote SME tests were not run because the probe was blocked.
- Independent review is pending.  The executor does not self-approve the
  completion claim.

## 6. Error judgment and completion level

- Container fallback regression: **229 passed, 29 skipped**; enabled-on-non-SME fallback: **8 passed, 21 skipped**.
- Native SME vs torch BF16: **not_run**; the `<= 1e-2` gate cannot be judged.
- Native training loss vs FP32: **not_run**; the `<= 2%` gate cannot be judged.
- Explicit `<3%` answer: **unknown for the native path** because no native reference measurement was produced.  No performance or accuracy claim is inferred from fallback tests.

| Phase | Completion level | Evidence |
|---|---|---|
| P0 code + container tests | 仅容器验证 | `docs/evidence/gemm_sme_bf16/container_tests.json` |
| P1 arm64 probe | 阻塞 | `docs/evidence/gemm_sme_bf16/remote_blocker.json` |
| P2 parity + loss curves | 未做（阻塞） | no remote output |
| P3 microbenchmark + A/B | 未做（阻塞） | jobs cancelled before start |
| P4 report + site check | 已实测 | this file and `docs/evidence/gemm_sme_bf16/jobs.json` |

## 7. Reproduction

```bash
TENSORLBM_SME_BF16_GEMM=1 \
  python benchmarks/sme_bf16_gemm_benchmark.py eq \
  --out /tmp/sme_bf16 --batches 2048,8192 --threads 37

TENSORLBM_SME_BF16_GEMM=1 \
  python benchmarks/sme_bf16_gemm_benchmark.py micro \
  --out /tmp/sme_bf16 --batches 2048,8192,32768,131072 \
  --threads 64 --repeats 5 --warmup 2

python benchmarks/sme_bf16_gemm_benchmark.py ab \
  --out /tmp/sme_bf16 --batches 1800,4096,8192,32768,131072 \
  --epochs 60 --threads 37 --seed 7
```

The training script can also be invoked directly:

```bash
TENSORLBM_SME_BF16_GEMM=1 TENSORLBM_SME_BF16_THREADS=37 \
  python examples/hybrid_compute_demo/nn_surrogate.py \
  --data-dir <data-dir> --out-dir <out-dir> --dtype bf16sme \
  --epochs 60 --threads 37 --history
```

## 8. Machine-time ledger and site self-check

| Job | Requested CPUs | Exclusive | Waited s | Wall s | rc | Outcome |
|---|---:|:---:|---:|---:|---:|---|
| `smeb16_probe_1` | 64 | yes | unknown | unknown | n/a | cancelled while pending |
| `smeb16_probe_2` | 64 | yes | unknown | unknown | n/a | cancelled while pending |
| `smeb16_probe_3` | 64 | no | unknown | unknown | n/a | cancelled for longer timeout |
| `smeb16_probe_4` | 64 | no | 5984.379565 | n/a | n/a | timed out, 0-byte output |
| `smeb16_probe_5` | 64 | no | unknown | unknown | n/a | cancelled after exit condition |
| `smeb16_eq_1` | 64 | yes | 0 | 0 | n/a | cancelled before start |
| `smeb16_micro_1` | 128 | yes | 0 | 0 | n/a | cancelled before start |
| `smeb16_ab_1` | 64 | yes | 0 | 0 | n/a | cancelled before start |

Confirmed exclusive node time: **0.0 node-hours**.  Queue wait is reported separately and is not counted as node allocation.  An alternate generic-scheduler attempt (`cj16805`) was killed after 0.4 min because it was assigned a non-arm64 node; it is excluded from numerical evidence.

`site_gate.scan_strict` returned `[]` for every new or modified source, test, benchmark, document, and JSON evidence file.  `git diff --check origin/main...HEAD` passed.  Final `git status --short | head` before staging the report showed only the three intended report/evidence files:

```text
?? docs/evidence/gemm_sme_bf16/jobs.json
?? docs/evidence/gemm_sme_bf16/remote_blocker.json
?? docs/gemm_sme_bf16.md
```
