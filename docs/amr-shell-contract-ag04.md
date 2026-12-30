# AG-04: 3-level nested body-fitted shell AMR — sphere drag Re=100

This document describes the TensorLBM implementation of TensorPhysics HPC
agenda item **AG-04** (implementation half of TensorBench case
`TP-AMR-SPHERE-RE100-CD`): a 3-level nested body-fitted shell AMR (L1 shell
16 cells thick, factor 2 per level) for the Re=100 sphere drag problem, with
a machine-checkable conservation contract, checkpoint/resume bit-identity
evidence, and a fail-close withheld-metadata probe.

## Modules

| Module | Role |
|---|---|
| `src/tensorlbm/amr_shell_contract.py` | Fail-closed certification contract: per-interface mass/momentum exchange-balance ledger, `certify_shell_amr` gate (metadata → conservation → bit-identity), `ShellAMRWithheldError` |
| `src/tensorlbm/amr_shell_workload.py` | Assembles the 4-level hierarchy (root + L1/L2/L3 shells) from library public entrances, steps it with per-interface conservation recording, supports the segmented checkpoint/resume twin and the uniform-R16 memory reference |
| `src/tensorlbm/amr_capability_contract.py` | Gains the `nested_shell` refinement path (statically withheld, like every other path) plus `require_nested_shell_capability(evidence)` which delegates to the runtime certification |
| `benchmarks/TP-AMR-SPHERE-RE100-CD/run.py` | One workload command: phase A (uninterrupted 8000-step run), phase B (segmented twin), phase C (withheld-metadata probe), phase uniform (R16 memory denominator) → `metrics.json` |

## Conservation contract

Each root step, `NestedStaticBlockAMR3D.step` returns one
`PopulationRefluxLedger` per refinement interface. The contract ledger
converts each into an `InterfaceConservationCheck`:

- mass exchange = `|Σ_i replacement_mismatch_i|` (mass moved across the
  coarse/fine boundary before reflux correction);
- mass residual = `|Σ_i residual_i|` (post-correction imbalance);
- momentum exchange/residual per component `j` =
  `|Σ_i c_ij · replacement_mismatch_i|` / `|Σ_i c_ij · residual_i|` with the
  D3Q19 velocity table;
- relative errors = residual / max(exchange, 1e-30); a check passes when
  both relative mass and momentum errors are ≤ 1e-6.

`certify_shell_amr(ShellAMRRunEvidence)` is fail-closed: it requires all six
`REQUIRED_FRONTEND_METADATA` keys present and non-null, ≥1 conservation
check per interface, every check passing at the fixed certification tolerance
(1e-6 for both mass and momentum), and checkpoint/resume bit-identity evidence
equal to true. The TensorBench metric `conservation_checks_per_interface`
is zero if any recorded check fails or the error summary is missing or invalid;
raw counts and residuals stay in `_evidence` for diagnosis. Runtime tolerance
may be stricter but cannot relax certification. Any gap raises `ShellAMRWithheldError` with a stable withheld code.

The periodic nested BGK CPU regression in `tests/test_tis_amr_conservation.py`
exercises both normal reflux and deliberately limited reflux with real solver
populations. These tests check the conservation gate, not the sphere drag or
checkpoint certification. Historical failed sphere evidence is not rewritten.

## Reflux arithmetic and population precision

The kinetic register accumulates outgoing/incoming inventory in FP64, projects
with binary64 lattice weights, and measures the **stored** population increment
after rounding to the state dtype. Report residuals include representability
error rather than counting an ideal increment that was never written.
The existing fixed relative certification threshold is unchanged. For nearly
zero net mismatch even an FP64 roundoff-scale absolute residual can fail the
relative gate; this is reported, not silently suppressed.

Use `--population-dtype float64` for an explicit FP64 population state (the
default is still float32). Both shell and uniform memory-reference phases use
the selected population dtype; geometry and other temporary fields are not
promised to be FP64. This changes the workload checkpoint identity:
checkpoints made with the previous arithmetic or a different precision cannot
resume into this scheme. Restart those runs rather than silently mixing schemes.

See `tests/test_tis_reflux_state_precision.py` for independent stored-inventory
verification and a small FP64 checkpoint twin. The accompanying CPU evidence
is a short nonstationary sphere run, not a drag or production-scale memory
acceptance result.

## Per-substep physical-scale accuracy diagnostic (candidate)

The original certification tolerance and TensorBench metric are unchanged.
The new diagnostic compares four independent conserved moments of the raw
fine-minus-coarse transfer against the **stored** population correction (before
discarding projection error). For each moment, the gross scale is the absolute
outgoing plus incoming transport at both levels. The local correction-stencil
population inventory is also recorded to quantify representable roundoff.

The candidate requires finite nonnegative transport, positive gross scale and
no limiter activation. Each moment must satisfy both a 1e-6 gross-normalized
residual bound and either the existing 1e-6 net-relative bound or the explicitly
provisional FP64 envelope `32 * eps64 * (gross + stencil inventory)`.
This envelope is a diagnostic hypothesis, not a proved global error bound.
Missing evidence or a failed substep cannot be hidden by summing oppositely
signed residuals. A ratio-2 three-interface hierarchy must report 1, 2 and 4
samples per root step respectively. The diagnostic is exposed in phase A
evidence, not used to promote the existing certification gate.

## Opt-in balanced FP32 rounding

The default `nearest` mode and its checkpoint identity remain unchanged.
Use `--population-dtype float32 --reflux-rounding balanced` to try an
inventory-aware rounding correction. On each non-limited direction, choose
among adjacent FP32 representable values bracketing the FP64 ideal. Rank
eligible cells by relative rounding cost and choose a deterministic prefix
that reduces the actual directional inventory residual. Each new adjustment
is limited to one ULP, stays within the selected correction stencil, preserves
nonnegativity, and respects the per-cell correction cap. Limited directions
and FP64 populations retain the previous arithmetic; the reported residual
is still the measured stored correction, never a compensated bookkeeping value.

This is an opt-in CPU-validated numerical experiment, not a guarantee of global
moment or drag accuracy, GPU speedup, or differentiability. The additional sort
has a cost. The balanced shell checkpoint identity is distinct from nearest;
do not resume into a different rounding policy. The generic AMR caller must
also bind its rounding mode in its own checkpoint configuration. Neither the
legacy certification nor the candidate diagnostic thresholds are changed.

## Opt-in joint four-moment rounding

Use `--population-dtype float32 --reflux-rounding joint` to start from
balanced rounding and test bounded one- or two-cell adjacent-representable
moves, at most four accepted pairs per reflux. The target is the raw
fine-minus-coarse transport minus the actual stored correction, projected
onto mass and each Cartesian momentum component. A move must decrease the
sum of absolute moment residuals while increasing none of those four absolute
residuals. The stored increments are independently recomputed before commit;
otherwise the balanced result is retained. No new adjustment can violate
the local stencil, nonnegativity, or per-cell cap. A limited reflux skips
the joint stage. FP64 and existing nearest/balanced modes are unchanged.

Individual directional errors may increase: this deliberately targets the
four conserved physical moments rather than nonconserved kinetic modes.
The rule is per reflux on an identical input, not a guarantee for different
time-evolved trajectories. The bounded search is heuristic, not a global
integer optimizer; it may stop with nonzero residual. The extra candidates,
temporary arrays and pair search have not been GPU/AD/performance validated.
The joint checkpoint identity is separate. Existing certification remains
unchanged and a candidate diagnostic pass does not certify stationary drag.

## Independent composite inventory and depth stress test

`tensorlbm.amr_composite_inventory.measure_composite_inventory` measures
actual *owned* population inventory, independently of the reflux reports.
At each synchronized level it discards ghost cells and parent cells covered
by a child, and multiplies the remaining population totals by the physical
cell volume in root-cell units. The owned volume must tile the root domain.
The resulting mass, Cartesian momentum, minimum population and finite-state
flag complement the per-substep interface diagnostic, not replace it.

Run the periodic, fluid-only depth diagnostic:

```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py \
    --depth 8 --steps 2 --dtype float64 --rounding nearest --out depth8.json
```

Depth counts **refinement interfaces**, not total levels. This stresses real
subcycling on nested 4^3 interior boxes, not eight-layer body-fitted ship
geometry, and the uniform-finest-equivalent count is a theoretical volume
comparison, never an actually allocated reference grid. Use depth 0 for a
uniform root-only control; its collision and streaming stages are measured
separately. The example periodic test has no boundary flux,
solid or forcing; its time drift is not applicable to open-boundary or
moving-body simulations without an independently accounted budget. The
FP32 uniform control is a baseline for numerical drift, not a proof of its
source. Neither this diagnostic nor the short sphere run changes the
industrial certification gate.

## Checkpoint/resume twin

The twin reuses `amr_checkpoint.save_amr_checkpoint` /
`resume_amr_checkpoint` (schema `tensorlbm-nested-amr-checkpoint-v1`,
configuration-signature gated). Twin protocol: fresh process, rebuild the
hierarchy from scratch, run steps 1..4000, save, discard the live state,
rebuild again, resume from the checkpoint, run 4001..8000. Bit-identity =
all four level populations `torch.equal` to the uninterrupted run, final Cd
equal, and the 8000-entry force history elementwise equal.

## Memory measurement

Each phase runs in its own subprocess; peak memory = child `ru_maxrss`
(Linux, KiB). The uniform R16 denominator is measured by a short (300-step)
uniform 320×224×224 D3Q19 cumulant run of the same case — peak memory is
allocation-dominated and plateaus well before 300 steps.

## Run

```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/run.py \
    --all --out metrics.json
```

Smoke / CI (few steps, small grid):

```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/run.py \
    --phase a --steps 30 --nx 64 --ny 48 --nz 48 --radius 4
```

## Tests

`tests/test_amr_shell_contract.py` covers the three contract-class criteria:
withheld metadata refused (fail-closed), every interface carries ≥1
conservation check, and a small-case segmented twin is bit-identical to the
uninterrupted run.


## Experimental mixed-precision collision comparison (TIS)

The independent phase budget motivates testing FP64 evaluation of the existing
unforced D3Q19 BGK with FP32 population storage. The native collision remains
the default. The optional `fp64_nearest` policy isolates evaluation precision;
`four_moment` tests bounded adjacent-FP32 rounding moves relative to the
pre-collision mass and Cartesian momentum. An accepted per-cell result must
reduce the sum of absolute residuals without worsening any component. This
restriction applies to the *same input*, not to trajectories with different
rounding histories. The search is heuristic and has bounded tile memory; no
GPU, AD, forced-flow, negative-population or performance claim is made.

```bash
PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py \
    --depth 4 --steps 4 --dtype float32 --rounding joint \
    --collision-policy four_moment --out depth4-mixed.json
```

The TIS CPU workflow compares all three policies in root-only and nested AMR
runs, archives actual JSON and wall times, and applies a conservative
experimental gate: no increase of either trajectory maximum drift relative
to nearest FP64 evaluation in both scopes, strict root mass improvement
relative to native, and nested legacy interface checks passing. A failed gate
must not be treated as a production-ready result. Passing still does not
certify high-Re drag, geometry-dependent conservation, or industrial maturity.
No result is asserted here before executing the workflow.
