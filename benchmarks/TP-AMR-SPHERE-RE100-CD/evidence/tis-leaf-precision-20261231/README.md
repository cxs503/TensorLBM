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
