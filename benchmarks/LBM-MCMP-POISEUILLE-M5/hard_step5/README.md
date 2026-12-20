# Hard-H9-Step5 isolated audit and opt-in patch

This directory is the only benchmark-code location used by mission `m33601`.
It does not modify any existing repository file.

## Files

- `reference.py` — hand-derived two-layer Poiseuille solution plus an independent
  finite-volume BVP solve. It reproduces both registered flow rates and shows
  that the R3 interface speed was sampled at a row rather than at the interface.
- `audit.py` — evaluates runner JSON records against the predeclared gate and
  generates all report figures from those records.
- `co_moving_patch.py` — default-off, momentum-conserving streamwise co-moving
  projection. It is a diagnostic/partial fix for component slip; it does **not**
  repair the independent spurious-current failure.
- `run_patched.py` — one-click opt-in runner for the patch.
- `make_report.py` — renders the mission report from JSON outputs (zero hand-copied
  headline numbers).

## Reproduce the reference audit

```bash
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/audit.py reference \
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/reference_audit.json
```

## Reproduce the baseline and gate evaluation

```bash
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/run.py \
  --M 5 --ny 33 --steps 30000 \
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m5_ny33.json

PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/audit.py evaluate \
  artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m5_ny33.json \
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/results.json \
  --fig-dir artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures
```

The audit command exits `2` when the predeclared gate fails; this is expected for
the current solver and is not a tool error.

## Opt-in partial fix

```bash
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/run_patched.py \
  --M 5 --ny 33 --steps 30000 \
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/patched_m5_ny33_30k.json
```

Importing `co_moving_patch` alone changes nothing. Existing benchmark behaviour
is preserved until `install_patch()` is called explicitly.
