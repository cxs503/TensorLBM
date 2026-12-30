# TIS eight-interface longitudinal CPU experiment

Depends on the mixed collision investigation in PR #4322. Its short CPU
regression must execute successfully on this stacked PR before any depth-8
jobs run. No result exists merely because the workflow is queued.

Five continuous trajectories run 64 root steps, archived at every completed
root step, with cumulative metrics evaluated at 8, 16, 32 and 64 steps.
Each trajectory has 8 refinement interfaces, 9 levels, and 64*(2^8-1) =
16,320 expected per-substep reflux samples (not an observed count).
The fine level takes 16,384 advances. Every root step must have all 8
aggregate checks and exact per-interface sample coverage. Native FP64 with
nearest reflux is the reference; native FP32 and FP64-nearest BGK with
joint reflux are controls; mixed four-moment BGK with joint reflux is the
original candidate. The fifth, symmetry-aware consensus candidate is inherited
byte-for-byte (kernel and regression test) from #4329. Both independent short
CPU gates must execute successfully before the eight-interface matrix.

Proposed pre-measurement experimental thresholds, **not** established
industrial standards: max absolute global mass drift / initial mass and
max absolute Cartesian momentum drift / initial mass (lattice units) each
<= 1e-10 for FP64 reference and <= 1e-6 for FP32 candidate. Both candidates
must not worsen either maximum relative to either FP32 control. The consensus
candidate must additionally avoid transverse component drift regression against
FP64-nearest with FP32 storage. Report all three axes independently at each
prefix, require identical initial inventories for the four FP32 policies and
one execution commit across all five reports. The reference and both candidates must pass the existing unchanged legacy interface
tolerance (1e-6), complete candidate substep roundoff checks, and produce
no limited reflux samples. All trajectories must show finite, nonnegative
owned populations and unchanged physical owned volume. A missing or partial
trace is not a pass. Archive partial JSONL when a calculation fails or reaches
the CPU time budget; never substitute synthetic evidence.

Reproduce a single trajectory:
```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py \
  --depth 8 --steps 64 --dtype float32 --rounding joint \
  --collision-policy four_moment --progress-jsonl fp32-four-moment.jsonl \
  --out fp32-four-moment.json
```

The matrix gate consumes all five independently executed reports and traces.
The current cases are periodic closed fluid, fixed small nested boxes, not
a geometrically refined external-flow calculation. A 64-root-step pass is
an intermediate stress milestone, not a production duration certification.
Do not advance to cylinder drag validation until actual results are reviewed.
SUBOFF requires a separate geometry, boundary, grid-convergence and
experimental-resistance verification chain. No production maturity promotion.
