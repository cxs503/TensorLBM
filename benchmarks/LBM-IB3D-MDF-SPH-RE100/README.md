# 3D MDF sphere drag at Re=100

The [original verdict](verdict.json) contains the historical author claim.
The [evidence audit](../../docs/architecture/migrations/m31214-ib3d-mdf-evidence-intake-2026-12-10.json)
records which settings and observations its sources support.

| Recorded run | Drive drag | Marker drag | Scope |
| --- | --- | --- | --- |
| [R3, 4000 steps](../xval_ib3d_diffuse_interface_mdf/artifacts/physics_LBM-IB3D-MDF-SPH-RE100.json) | 1.0355, −2.78% at measured Re=105.49 | 0.8110, −23.86% at measured Re=105.49 | Drive within 8%. Marker outside 8%. |
| [Earlier 4000 steps](run_artifact_full4000.json) | 1.0495 | 0.8595 | Five iterations and accumulation disabled. |
| [Long-run record](../xval_ib3d_diffuse_interface_mdf/artifacts/physics_LBM-IB3D-MDF-SPH-RE100-LONG.json) | Nonfinite by saved step 3000 | Nonfinite by saved step 3000 | Five iterations and accumulation disabled. No tracked 20,000-step R3 evidence. |

The [case runner](run.py) keeps the earlier five-iteration configuration and
writes fresh output under `runs/ib3d_mdf_sphere_re100/`. For the one-iteration
R3 settings stated by the [original report](report.json), use a separate path.

```sh
python benchmarks/xval_ib3d_diffuse_interface_mdf/run_xval.py \
  --stage physics --impl mdf --kernel peskin4pt --n-iter 1 --accumulate --gain 0.1 \
  --diameter 8 --lateral 3.5 --streamwise 4 --depth 3 --re 100 --speed 0.1 \
  --dtype float32 --max-steps 4000 --report-interval 50 \
  --output runs/ib3d_mdf_sphere_re100/r3.json
```

The gain is documented in the report and absent from the raw parameter block.
## Fresh x86 CPU results

| Recorded run | Report and feedback interval | Drive drag | Marker drag |
| --- | ---: | --- | --- |
| [R3 replay, 4000 steps](evidence/cpu-x86_64-r3-replay-2026-12-10.json) | 50 steps | 1.0355, −2.78% at measured Re | 0.8110, −23.86% at measured Re |
| [Slow regression, 4000 steps](evidence/cpu-x86_64-regression-2026-12-10.json) | 100 steps | 1.0970, +2.32% at measured Re | 0.8206, −23.47% at measured Re |

The R3 replay reached measured Re=105.49 and reproduced both archived drag
coefficients to within 0.000002 absolute at 4000 steps. Relative to the
nominal Re=100 correlation the errors were −5.15% and −25.71%, respectively.
The drive criterion passes and the marker criterion fails under either
reference. The slow regression asserts only the drive criterion. The feedback
interval controls both sampling and the drive update. The 20,000-step R3
stability claim remains unverified.
