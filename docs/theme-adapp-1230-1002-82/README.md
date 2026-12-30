# Full SUBOFF geometry AD audit

This directory contains the predeclared plan, machine-readable evidence, report and figure for `theme-adapp-1230-1002-82`.

## Outcome

The full-geometry adapter is implemented and the regression suite passes, but the original fixed-step acceptance contract is **HONEST-FAIL**: `nose_len_mult` has relative error `1.65612870931e-5` at `h=1e-4`, slightly above the predeclared `1e-5` limit.  The `h=3e-5` run passes, and a separately labelled `h=1e-5` diagnostic passes all seven parameters.  See `ADDENDUM.md`; the threshold was not relaxed.

## Reproduce

From the repository root:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py \
  --output docs/theme-adapp-1230-1002-82/results.json \
  --markdown docs/theme-adapp-1230-1002-82/REPORT.md \
  --figure docs/theme-adapp-1230-1002-82/gradient_audit.png
```

Validate the stored evidence without rerunning the solver:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py \
  --check --output docs/theme-adapp-1230-1002-82/results.json
```

The original evidence check returns 1 because the predeclared acceptance gate failed.  The diagnostic evidence check returns 0:

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py \
  --fd-steps 1e-5 \
  --output docs/theme-adapp-1230-1002-82/diagnostic_h1e-5.json \
  --markdown docs/theme-adapp-1230-1002-82/diagnostic_h1e-5.md \
  --figure docs/theme-adapp-1230-1002-82/diagnostic_h1e-5.png
```

Run the regression and mutation tests:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_1002_82_full_geometry_ad.py
```

## Scope

The adapter evaluates the differentiable union SDF of the hull, sail and fins.  The audit checks derivative consistency against centered finite differences and the independent eager rollout.  It does not establish experimental SUBOFF drag accuracy or grid convergence.
