# TIS CPU failure diagnosis, 2026-12-31

The original stacked implementation (abfc77cf; integrated branch 2d766e59,
identical tree) was run with PyTorch 2.16.0+cpu. TensorPlatform #1715 fallback
run 52746641618 reached actual CPU, both regression jobs passed 4 unit tests
each, but the collision and consensus promotion gates failed. Its dependent
eight-interface jobs were skipped. This PR is a separate experimental branch:
no default collision policy change, no tolerance change, no promotion.

## Root fix candidate

Among equally optimal feasible adjacent-population pairs, minimize the
additional squared rounding error measured in local ULP units, then retain
only consensus moves; recompute actual four moments before accepting.
The old consensus remains available unchanged.

64-step periodic root control, actual maximum absolute drifts:

| Policy | mass | x | y | z |
|---|---:|---:|---:|---:|
| FP64 nearest with FP32 storage | 4.079193e-6 | 1.287088e-6 | 9.629875e-7 | 3.147870e-7 |
| original consensus | 1.741573e-6 | 5.178154e-7 | 4.954636e-7 | 4.544854e-7 |
| cost consensus (local) | 1.661479e-6 | 5.569309e-7 | 1.601875e-7 | 1.601875e-7 |

The new candidate resolves the observed root transverse regression on this
trajectory, but **not** four-interface conservation (4 steps: max relative
mass 1.122979e-5, momentum 1.774566e-6; unchanged 1e-6 gate fails).
Only 2/60 substeps pass the candidate diagnostic; 58/60 are flagged by the
new storage-lattice necessary-condition diagnostic. This is conditional on
the cap, selected cells, FP32 storage, and existing FP64 arithmetic allowance,
not a bound on total PDE error or proof of universal impossibility. A zero
lower bound does not prove feasibility. Never clear a gate using it.

## Precision escalation control

The original full FP64 case completed depth 8, 64 root steps, 16,320 reflux
samples, all original legacy and candidate diagnostics passed. Global max
absolute mass drift 5.229595e-12, momentum 2.131628e-13. Max legacy relative
mass 1.525836e-8, momentum 1.035124e-10. CPU wall time 193.98 s (concurrent
local workloads, not a performance benchmark). This supports choosing full
FP64 for further strict closure development, not certifying external flow.

Five original depth-8 trajectories were started as diagnostic controls
despite the failed short gate, not as a release gate bypass. The four FP32
runs are separate ongoing negative-control investigations. No cylinder or
SUBOFF acceptance is asserted. A future targeted FP64 interface-storage
design must also validate precision across restriction, prolongation,
collision and streaming; silently dropping residuals is prohibited.

Actual completed trajectory summaries (with original raw JSON SHA256s)
are in completed-controls.json. Reproduce:

    PYTHONPATH=src python -m unittest discover -s tests -p test_tis_collision_precision.py -v
    PYTHONPATH=src python -m unittest discover -s tests -p test_tis_reflux_accuracy.py -v
    PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py --depth 0 --steps 64 --dtype float32 --collision-policy four_moment_consensus_cost --out root.json
    PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py --depth 4 --steps 4 --dtype float32 --collision-policy four_moment_consensus_cost --out amr.json
    PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_nested_inventory.py --depth 8 --steps 64 --dtype float64 --collision-policy native --rounding nearest --out fp64.json

Local independent unit tests: collision 5/5, reflux 4/4. Independent PR CI
retains failure on the AMR gate and uploads raw evidence.
