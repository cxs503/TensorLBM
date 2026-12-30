# Single-node SUBOFF benchmark wall-clock deadline

## Scope and contract

`benchmarks/suboff_fast_cpu_node.py` previously called `subprocess.run` without a timeout.  A hung
solver, import, or worker-management path could therefore keep the benchmark driver alive
indefinitely.  This change adds `--max-wall SECONDS` as a per-repeat solver deadline.  The default
remains unbounded for backward compatibility; an explicitly supplied value must be finite and
positive.

On expiry the driver terminates the solver process group, retains partial stdout/stderr, records
`timed_out=true`, `returncode=124`, and a `wall timeout after ... s` error, and returns a non-zero
benchmark status.  The final drain is itself bounded so cleanup cannot recreate the original
unbounded wait.

Scenario: `infra-for:suboff`.  Serves: `pending-card` for SUBOFF production wall time and failure
observability.  It does not change the numerical scheme or claim engineering acceptance.

## Predeclared gates

- Historical unbounded pattern: still running after 1.0 s.
- Direct hang and process-tree hang: `--max-wall 0.10`, each returns in <2.00 s.
- Timeout record: `timed_out=true`, `returncode=124`, partial output retained.
- Process tree: no live child after return.
- Invalid deadlines `0`, `-1`, `nan`, `inf`: parser exit code 2.
- Valid micro case `L=4, P=1, steps=1, threads=1`: stable SRES fields and fx text unchanged with and
  without a 10 s deadline.  Timing-only SRES keys are excluded from equality.

## Results

| check | observed | gate |
|---|---:|---:|
| legacy unbounded probe | still_running_after_1s at 1.002 s | still running |
| direct hang elapsed | 0.105 s | <2.00 s |
| direct return code | 124 | 124 |
| process-tree hang elapsed | 0.105 s | <2.00 s |
| process-tree child alive | false | false |
| invalid values rejected | 4/4 | 4/4 |
| main timeout return code | 1 | 1 |
| stable SRES equal | true | true |
| fx text equal | true | true |
| fx rows | 2 | 2 |
| probe checks | 10/10 | all |
| pytest | 53 passed, 1 warning in 32.70 s | exit 0 |

Raw numbers are in `results.json`; command identities and hashes are in `verification.json`.
The evidence validator recomputes every check from raw fields rather than trusting the stored
boolean summary.

## Reproduction

```bash
PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme-siteadapt-1230-0345-30_benchmark_deadline.py \
  --output docs/theme-siteadapt-1230-0345-30/results.json

PYTHONPATH=$PWD/src:$PWD python3 tools/theme-siteadapt-1230-0345-30_benchmark_deadline.py \
  --check docs/theme-siteadapt-1230-0345-30/results.json

PYTHONPATH=$PWD/src:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q -p no:cacheprovider \
  tests/test_theme_siteadapt_1230_0345_30_benchmark_deadline.py \
  tests/test_suboff_fast_cpu_node_smoke.py \
  tests/test_theme_siteadapt_1230_0222_98_sres_contract.py
```

## Interpretation and limitations

- The deadline is opt-in; omitting `--max-wall` preserves the historical path.
- The deadline bounds the solver subprocess, not arbitrary time spent in node inspection before
  process launch.
- The micro equality check excludes timing fields (`ms_per_step`, `ms_min`, `mlups`,
  `setup_s_max`, `wall_s`) because they are expected to vary between processes.
- No physical reference value exists for this process-control change, so a C_T or other engineering
  error percentage is not applicable.  The applicable error judgment is exact equality of stable
  numerical outputs and the declared wall-clock budget.
- No figure is included because the artifact is a subprocess-control regression with no physical
  field.  Independent review is pending; this report does not self-certify engineering readiness.
