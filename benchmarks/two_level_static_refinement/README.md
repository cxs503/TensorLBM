# Two-level static refinement verification

This directory owns the formal verification runners for the D2Q9 2:1 static
local-refinement capability implemented by `src/tensorlbm/two_level_amr2d.py`
and `src/tensorlbm/two_level_gates.py`.

The p388w3-n10 runner maps the five declared campaign criteria to the existing
capability gates and writes fresh output only to ignored `artifacts/` and
`figures/` paths:

```bash
PYTHONPATH=src python \
  benchmarks/two_level_static_refinement/p388w3_n10_two_level_gates.py \
  --out artifacts/p388w3_n10_gates.json
```

The runner and its CI test do not include a committed current-run artifact, so
their presence is not a scientific acceptance record. The full cylinder arm
and all five unmodified thresholds must pass in a dependency-complete current
run before the campaign can be accepted.

The [p387w2-n05 launcher](p387w2_n05_two_level_gates.py) retains its separate
[historical report](../../docs/P387W2_N05_TWO_LEVEL_REFINEMENT.md), six criteria
and CLI options. Run from the repository root:

```bash
python benchmarks/two_level_static_refinement/p387w2_n05_two_level_gates.py \
  --out artifacts/p387w2_n05_gates.json
```
