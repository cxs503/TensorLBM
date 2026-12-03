# Zou/He channel reconstruction campaign m29879

The [published payload](../../../../docs/m29879/report.json) and the three scripts from PR [#3263](https://github.com/cxs503/TensorLBM/pull/3263) are preserved. The payload has no figure attachments. The original results, convergence JSON and PNG paths named in the payload are absent from the source Git revision. The [registered channel case](../../../../benchmarks/cross_validation/zou_he_channel_2d/README.md) retains its separately sourced results and review.

The archived driver accepts a scratch output path. From the repository root, the following command runs a one-step path check using the current source. Its exit status is 1 because the one-step result fails the archived profile tolerance.

```sh
PYTHONPATH=src python development/verification/zou-he-channel/m29879/run_xval.py --steps 1 --out /tmp/tensorlbm-m29879
```

The unchanged renderer and convergence script resolve their data paths relative to the current working directory. Use a scratch working directory with an `xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/runs/` subdirectory for these scripts. Set `PYTHONPATH` to the checkout's absolute `src/` path for convergence, and use the archived driver with `--out` pointing into the scratch subdirectory to prepare the renderer input.
