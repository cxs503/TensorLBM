# T04 verification debt: one-rank-per-node ladder launcher, PPN=4 container check

**task_key**: `theme-siteadapt-0101-1234-60` · **scenario**: `infra-for:suboff` ·
**serves**: `pending-card` (SUBOFF main anchor C_T; enables the L=240 P=16
multi-node fast path whose 1-node rung failed on the cluster with
`required count: 16, total count: 1` and whose fix was merged but only
validated at PPN<=2).

## What was verified

The reworked one-rank-per-node ladder launcher
(`examples/suboff_multinode_ladder.sh` + `launch_fullnode.sh`, merged via
#3974/m35917, hardened in m36239) was run in **local mode** in the container
at **PPN=4** (candidate) against a **PPN=1** single-rank reference on the tiny
`L=12`, `steps=8`, `warm=2`, `threads=1` case.

Predeclared acceptance (checked in `results.json` → `checks`):

| check | result |
|---|---|
| ref / cand return code zero | true / true |
| ref single rank / cand 4 ranks | true / true |
| all ranks finite | true / true |
| all ranks `steps_done == 8` | true / true |
| cand fx history length == 8 | true |
| cand z-slab balanced (distinct, increasing `z0`) | true |
| max relative fx deviation (cand vs ref) <= 1e-5 | true |

**Key number**: `max_relative_fx_deviation = 7.322533519152584e-07`
(<= 1e-5 tolerance). Candidate z-slab split: `z0 = [0, 7, 13, 19]`
(non-overlapping, ordered).

## How to reproduce

```
PYTHONPATH=src python3 benchmarks/theme-siteadapt-0101-1234-60_ladder_ppn4_smoke.py \
    --out docs/evidence/theme-siteadapt-0101-1234-60/results.json
# or the pytest (runs the same end-to-end check plus helper tests):
PYTHONPATH=src python3 -m pytest -q tests/test_theme-siteadapt-0101-1234-60_ladder_ppn4.py
```

## Scope and limits (honest)

* This is a **container** verification of the launcher *pattern* (rank
  derivation, z-slab decomposition, solver correctness) at PPN=4. It does
  **not** validate the cluster path (scheduler placement, the site launcher,
  inter-node gloo over TCP), which remains the open item from the campaign.
* The container self-detects as the `slow` memory batch (`memtotal_gb=1012`);
  the batch is recorded, never used to re-pin a node. No performance claim is
  made here (this is a correctness check, not a timing run).
* Only `fx` is compared for the force history: `fy`/`fz` are near-zero
  numerical noise on this case and their relative deviation is not a
  meaningful metric (matches the in-repo `multinode_smoke` convention).
* The container lacks the `hostname` utility; the launcher's registry path
  prints a non-fatal warning but is not exercised in local mode (ranks are
  supplied explicitly by the outer part), so this does not affect the result.

**Completion level**: container-verified (PPN=4 correctness). Cluster
validation of the one-rank-per-node rung remains pending (queue-congested).
*Independent review pending (the executor does not self-approve).*
