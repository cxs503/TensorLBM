DONE — Launcher contract rejects 15/15 invalid calls and propagates rank-ordered failures

# Full-node launcher startup contract hardening

## 1. Case and acceptance contract

The change targets `examples/suboff_multinode_fast/launch_fullnode.sh`, the local entry point used to start one process per NUMA domain for the SUBOFF full-node path. The physical solver is unchanged; the audited object is the process-start contract around it.

Two defects were reproduced at base commit `3e139db4fb74aafdd8c5c6b8c7679fd8466903dd`:

1. Without `--launcher`, `--nodes 2 --procs-per-node 1` started only one child, exported `WORLD_SIZE=2` to that child, and returned success.
2. When two local children failed with codes 7 and 9, the launcher returned the last waited failure code rather than a deterministic rank-ordered failure code.

The acceptance contract was declared before the fix: invalid numeric options must fail before spawning; local mode must reject multiple nodes without a launcher; valid local mode must start every rank; all children must be waited for; and the first rank-ordered failure code must be preserved.

## 2. Method

- Added a synthetic probe that writes a tiny child recorder, runs the real shell launcher, and captures return code, child count, rank tuple, and thread environment.
- Ran the probe against the unmodified base script and against the fixed script.
- Added fail-closed pytest coverage for 15 invalid calls, five missing option values, multi-node rejection, valid local startup, single/dual child failure, launcher-mode preservation, negative rank rejection, and the probe CLI.
- Added one real solver smoke through the local launcher: `L=12`, two ranks, two steps, one warm-up step, uniform initialization, one thread per rank.
- Ran the new tests together with the existing multi-node and node-smoke tests.

Key commands and exit codes:

```text
python3 benchmarks/theme_siteadapt_1229_2051_87_launcher_contract_probe.py --script <base-script> --suite baseline --output docs/theme-siteadapt-1229-2051-87/before.json
# exit 2 (expected: baseline violates the contract)

python3 benchmarks/theme_siteadapt_1229_2051_87_launcher_contract_probe.py --script examples/suboff_multinode_fast/launch_fullnode.sh --suite fixed --output docs/theme-siteadapt-1229-2051-87/after.json
# exit 0

bash -n examples/suboff_multinode_fast/launch_fullnode.sh
# exit 0

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme_siteadapt_1229_2051_87_launcher_contract.py tests/test_theme-siteadapt-1229-1651-07_multinode_smoke.py tests/test_suboff_fast_cpu_node_smoke.py
# exit 0; 36 passed, 1 warning
```

## 3. Results

| Check | Base | Fixed | Acceptance |
|---|---:|---:|---|
| Multi-node local request without launcher | rc=0, children=1, world=[2] | rc=2, children=0 | rc=2, children=0 |
| Invalid numeric calls | not gated | 15/15 rc=2; 15/15 zero children | 15/15 fail closed |
| Valid local `1 x 2` | rc=0, children=2 | rc=0, children=2, local_ranks=[0, 1] | all ranks run |
| Single child failure | rc=9 | rc=9 | nonzero propagated |
| Dual child failure (7, 9) | rc=9 | rc=7 | first rank failure 7 |
| Launcher mode | available | rc=0 | preserved |
| Combined pytest | — | 36 passed | >=10 passed |

Raw observations are in `before.json` and `after.json`; the compact machine-readable summary is `results.json`; complete pytest output is `pytest.txt`.

## 4. Figures

No field plot is included because this is a control-flow and process-contract correction, not a new flow-field computation. The relevant figures are the child-count/rank/return-code tables above and the raw JSON records. The real two-rank solver smoke is a finite-state execution check, not a performance or accuracy benchmark.

## 5. Notes and limitations

- The original local launcher assigned ranks through a shared counter. Two children could acquire ranks in an order different from process launch order, making “first failure” ambiguous. The fixed local path now supplies a consistent rank tuple for each child; launcher-provided rank semantics remain unchanged.
- The fix waits for every child before returning. It does not add cancellation for a hanging sibling; that would require a separate process-group policy.
- Multi-node execution still requires an external launcher. This change validates the local contract and preserves launcher mode; it does not claim a new remote multi-node performance result.
- One pytest collection warning is an existing pytest deprecation warning and does not affect the result.

## 6. Error decision and review status

There is no physical reference value in this task, so a percentage error and the question “是否 <3%” are not applicable. The applicable criteria are exact discrete invariants: return code, child count, rank tuple, and failure-code propagation. All declared invariants pass in the container evidence.

Completion level: **已实测** for synthetic contract tests and the real two-rank `L=12` smoke; **未做** for remote multi-node execution. Independent review: **待独立复核**.
