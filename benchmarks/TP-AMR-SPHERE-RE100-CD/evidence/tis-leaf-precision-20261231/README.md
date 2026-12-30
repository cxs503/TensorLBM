# Experimental FP64 parents / FP32 leaf AMR storage

Follow-up to TensorLBM #4568 (merged), TensorPlatform #1721
(run 52844351639), and the completed five-way original depth8 diagnostic.
The old all-FP32 storage promotion gates remain failed and unchanged.

## Scope and API

TensorLBM owns fixed-block lattice numerics and solver-local verification;
orchestration remains in TensorPlatform/TensorPhysics. This opt-in API
`NestedStaticBlockAMR3D(..., precision_policy="fp64_parents_fp32_leaf")`
requires a FP64 CPU root without AD. All levels receiving interface reflux
remain FP64; only the finest leaf stores FP32. The leaf ghost samples
are interpolated/rescaled in parent precision and explicitly converted to
FP32. Actual FP32 pre-stream flux is already accumulated in FP64. Restriction
decodes the stored leaf before averaging and rescales in FP64; correction
is then written directly to actual FP64 parent populations, not a read-only
ledger or a deferred fictitious residual. The default uniform path is
unchanged. Callbacks on the mixed path must preserve device and dtype.
Checkpoint restore rejects incompatible level dtypes. Callers must use
normal hierarchy APIs, preserve the selected precision, and include policy
in their checkpoint configuration. No GPU, AD, D3Q27-specific validation,
moving boundaries, topology-changing AMR, or resistance certification here.

The largest memory saving is half the leaf population bytes, not half the
hierarchy. For nine equal 10^3 allocated levels this is only 5.56% of the
population storage, not peak memory or a throughput guarantee.

## Measured short controls

Local real CPU, PyTorch 2.16.0+cpu, source base 98b9bd145 (exact local
working-tree runtime and driver blobs recorded in evidence). Four interfaces,
four root steps; all three leaf collision methods pass original legacy and
per-substep diagnostics. Absolute root-cell-unit drifts:

| Leaf collision | Mass | Max Cartesian momentum |
|---|---:|---:|
| Native FP32 | 2.971490e-8 | 3.596625e-10 |
| FP64 nearest to FP32 | 2.243041e-10 | 1.918963e-10 |
| Cost consensus | 1.472245e-10 | 2.769696e-11 |

Five actual regression tests pass, including independent physical restriction
moment reduction, checkpoint bit-identity, dtype mismatch rejection, and
unchanged uniform path.

## Longitudinal acceptance protocol

Run the same fixed 8-interface, 64-root-step periodic D3Q19 trajectory with
uniform FP64 and the three mixed leaf collision policies. All 16,320
interface substeps per case must pass existing diagnostics; no limiter,
missing steps, nonfinite/negative owned state, or physical volume change.
Use the existing **FP64** drift budget: max absolute mass or momentum
drift divided by initial total mass <= 1e-10. Require initial cast
perturbation within the same budget and identical initial inventory across
mixed candidates. Report separate no-regression tests for cost consensus
against nearest, without confusing storage acceptance with collision
promotion. The original five-way gate remains intact.

```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py \
  --depth 8 --steps 64 --dtype float64 --rounding nearest \
  --precision-policy fp64_parents_fp32_leaf \
  --collision-policy four_moment_consensus_cost \
  --progress-jsonl history.jsonl --out report.json
```

CI uses a dedicated independent matrix and fail-closed verifier. No
cylinder/SUBOFF progression or industrial readiness claim until the
relevant numerical gates and physical references have been checked.

## Completed four-way CPU longitudinal run

All four cases ran depth 8, 64 root steps, 65,280 total reflux substeps,
and passed every physical/interface check. The separate storage gate is
19/19, cost-consensus comparisons 3/3. The original all-FP32 gate remains
failed; no threshold changed.

| Case | max abs mass | max abs momentum | substeps | CPU elapsed s |
|---|---:|---:|---:|---:|
| Uniform FP64 | 5.229595e-12 | 2.131628e-13 | 16320/16320 | 172.75 |
| FP32 leaf native | 1.449507e-10 | 2.354028e-11 | 16320/16320 | 166.00 |
| FP32 leaf nearest | 7.673862e-11 | 2.147260e-11 | 16320/16320 | 181.23 |
| FP32 leaf cost consensus | 5.286438e-11 | 4.405365e-12 | 16320/16320 | 428.27 |

The cost consensus is about 2.48x slower than uniform FP64 for this
concurrent CPU workload, not a validated speedup. Stored population byte
count is 1,292,000 vs 1,368,000, saving 76,000 (5.56%). Not peak memory.
Absolute root mass ~1000; normalized cost drift ~5.29e-14 mass and
4.41e-15 momentum. All three leaf schemes satisfy the strict FP64 budget.
The local source base 98b9bd145 and actual runtime/driver blobs are
recorded in long-manifest.json; these two blobs are identical in the code
commit f7bf4a7b4648b06a8ca3a9124351c4e628abbe47 in PR #4588.
The local reference base is deliberate for like-for-like comparisons
with the original archived trajectories, while the PR is based on main.
The original fallback CI five histories were downloaded and match the
previous local trajectories exactly (cross-original-reproduction.json).

All four raw reports are losslessly archived as gzip/base64. The restore
script reconstructs original report and JSONL bytes and checks SHA256.
The restored gate output matches the original gate byte-for-byte.

```bash
python benchmarks/TP-AMR-SPHERE-RE100-CD/evidence/tis-leaf-precision-20261231/restore_leaf_evidence.py --out /tmp/tis-leaf
python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_leaf_precision_gate.py --input /tmp/tis-leaf --out /tmp/tis-leaf-gate.json
```

## Existing regression coverage

Expanded CPU run of existing static/nested AMR/wall-force tests plus initial
leaf tests: 36 passed, 2 xfailed, 2 failed. The two strict all-FP32 MRT
residual tests reproduce identical failures on the pre-change code
(8.173287e-6 vs 2e-10, 6.488757e-6 vs 2e-11). No old tests or thresholds
were changed. New 50-step mixed-storage MRT tests on these exact physical
pulse/nested setups retain the original residual bounds and achieve
6.869472e-16 and 4.884981e-15 respectively, with composite global mass
relative drift 3.051587e-8 and 4.028632e-9 (within their original global
budgets, not the stricter periodic BGK budget). Final new test suite 7/7.
The old FP32 path remains unqualified for these strict bounds.
