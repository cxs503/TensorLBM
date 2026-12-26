# m35194 frazil calibration

The [calibration report](calibration.md), [structured results](calibration.json)
and [sweep cache](sweep_data.json) preserve the historical calibration at its
original bytes. The calibration is a separate follow-up to the owning case.

From the repository root, the relocated entry points are:

```bash
PYTHONPATH=src python benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/m35194-calibration/calibrate.py --reuse
python benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/m35194-calibration/make_calibration_md.py
```

`--reuse` reads the tracked sweep cache. Run in a disposable checkout to keep
the committed JSON and Markdown intact while regenerating results. Full
reproduction requires the solver run without `--reuse`. The
[original paths are pinned to the source revision](https://github.com/cxs503/TensorLBM/tree/c95b3c48fd95a6005ebcae638cf08162b94f0682/papers/artifacts/lbm-frazil-kd-phi-sweep).
