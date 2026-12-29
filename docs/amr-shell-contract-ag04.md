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
