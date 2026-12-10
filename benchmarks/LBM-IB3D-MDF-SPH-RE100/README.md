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
This audit rechecked archived values and exercised the output path on two
real simulation steps. A fresh 4000-step scientific replay remains open.
