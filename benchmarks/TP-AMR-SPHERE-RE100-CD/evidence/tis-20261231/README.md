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
despite the failed short gate, not as a release gate bypass. All four FP32 runs also completed 64 root steps and failed their interface
conservation diagnostics. These are separate negative-control investigations. No cylinder or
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

## Independent additional regression

After the initial PR submission, the public cost-consensus path was tested
against all 48 D3Q19 signed coordinate permutations at tau 0.55/0.7/1.1:
144/144 exact matches. An independent scalar enumeration of one- and two-move
candidates on all 125 cells also matches the actual stored population
selection. Local collision regression is now 7/7. Original root nearest,
lexicographic and consensus 64-step histories were also rerun locally and
each was exactly equal to the corresponding original CI history.


## Completed five-way longitudinal matrix (original commit)

All 5 x 64 root steps completed; 81,600 actual interface substep records.
No nonfinite/negative population, no limiter activation, no missing trace.
Unchanged gate: 18/25 checks true, 7 false, no missing evidence/errors;
exit status 1. FP64 is the only case with all 16,320 diagnostic substeps
passing. Root mass and momentum drifts are absolute lattice quantities.

| Case | mass drift | max momentum drift | max legacy mass error | substeps passed |
|---|---:|---:|---:|---:|
| FP64 native | 5.229595e-12 | 2.131628e-13 | 1.525836e-8 | 16320/16320 |
| FP32 native | 1.302914e-3 | 2.478289e-5 | 2.216428e-2 | 8/16320 |
| FP64 nearest, FP32 state | 2.603446e-6 | 6.224299e-7 | 9.973046e-2 | 17/16320 |
| original four-moment | 1.666001e-6 | 2.861999e-7 | 2.768835e-2 | 5/16320 |
| original consensus | 3.442880e-6 | 9.608039e-7 | 1.002331e-1 | 16/16320 |

The new cost candidate was not included in these five original trajectories;
its verified scope remains root64/depth4 only. No promotion, no cylinder
or SUBOFF validation. Reuse the FP64 baseline for strict closure development.

Raw reports are archived losslessly as gzip/base64, to keep Git text blobs
compact; SHA-256 of every original report and original JSONL trace, execution
identity, and dependencies are in depth8-raw-manifest.json. The restore script
recreates exact report and trace bytes, verifies hashes, then the unchanged
upstream gate can be run again (expected exit 1):

    python benchmarks/TP-AMR-SPHERE-RE100-CD/evidence/tis-20261231/restore_depth8_evidence.py --out /tmp/tis-depth8-evidence
    python benchmarks/TP-AMR-SPHERE-RE100-CD/verify_depth8_gate.py --input /tmp/tis-depth8-evidence --out /tmp/tis-depth8-comparison.json

Locally, the restored gate output was byte-identical to depth8-comparison.json.
Additional regression suites (actual CPU): AMR 4, stored precision 5, joint
reflux 3, balanced reflux 4, reflux accuracy 4, collision 7 = 27/27.
Independent remote reproduction is tracked in TensorPlatform #1721, run
52844351639; queued is not a passing result.
