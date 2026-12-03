# Board Audit — m19572 (XVAL-LBM-AVERAGE-SURROUND-INIT) cross-verification

**Audit mission**: m29579 · **Subject**: m19572 (verifier-seat self-start, anchor `XVAL-LBM-AVERAGE-SURROUND-INIT`)
**Repo**: TensorLBM · **Branch**: agent/m29579 · **Audit date**: 2026-12-03
**Verdict**: **L2** (independent functional implementation) — declared by board-audit, machine-rechecked by maturity_gate.

---

## 1. What the subject claimed

m19572 (status `succeeded`, auto-approve) reported:
- **headline**: "复核 HEAD 发现**证据链断裂**——docs/ 与 experiments/xval_average_surround_init/ 都在，而 src/tensorlbm/free_surface_lbm_2d.py 没有 init…" (i.e. it *found* the wiring was missing and restored it on its working tree).
- **checks**: `pytest tests/test_free_surface_init_modes_xval.py -q → 15 passed`; `run_xval.py → 12.9 s, VERDICT operator max rel_f(average_surround)=2.399e-07 PASS, fixed_rho=1.0 FAIL`; bit-identical legacy regression; `make_tables.py` regenerated `xval_tables.mD`.
- **on_disk_changes**: 8 files (docs, experiments artifacts, `src/tensorlbm/free_surface_lbm_2d.py`, tests).
- **changed_files**: `[]` — **the repair was never committed**.

## 2. Independent reconstruction (this audit)

Work tree: `/root/tp-agent/work/m29579` (fresh checkout of `main`, HEAD `e9ad384b1`).

### 2.1 Three deliverables — existence check

| Deliverable | Claimed | Found on HEAD | Verdict |
|---|---|---|---|
| run_artifacts | `experiments/xval_average_surround_init/artifacts/{xval_results.json,xval_tables.md,xval_ref_vs_got.png,xval_run.log}` | `development/experiments/xval_average_surround_init/artifacts/{xval_results.json (13665 B), xval_tables.md (2454 B)}` only; **png + log absent** (never merged; only on `agent/m17714`) | **partial** |
| benchmark ref vs got | `2.399e-07` (average_surround) vs `1.0` (fixed_rho) | `xval_results.json` operator rows: C1 2.40e-08, C2 2.40e-07, C3 4.66e-08, C4 2.43e-08 — matches `tensor_benchmark_cases` id=62 (`measured 2.40e-07`) | **present, within <15%** |
| repro_cmd | `PYTHONPATH=src python experiments/xval_average_surround_init/run_xval.py` | **stale path** (`experiments/` → `development/experiments/`); corrected path **FAILS** at system level: `TypeError: koerner_step_2d() got an unexpected keyword argument 'init_mode'` (exit 1) | **NOT executable** |

### 2.2 Benchmark arbiter (tensor_benchmark_cases)

`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-AVERAGE-SURROUND-INIT'` → **1 row (id=62)**:
- metric: "max over cases of rel L-inf error of the born-cell PDF vector vs OSS literal ref; **measured 2.40e-07** (average_surround) vs 1.00 (fixed_rho, FAIL at multiphase-like contrast); system-level dam-break front diff across modes 0.00%, inventory drift 3.42e-04"
- tolerance: "<15% (owner standard); measured 2.40e-07"

The **operator-level** got value (2.40e-07) is inside the <15% gate — **but it is not reproducible on HEAD**: the system-level section of `run_xval.py` (which is the only path that exercises the solver birth sites) crashes with `TypeError` because `koerner_step_2d`/`free_surface_step_2d`/`_address_interface_layer`/`_init_new_2d` **do not accept `init_mode`** on HEAD.

### 2.3 Test suite

`pytest tests/test_free_surface_init_modes_xval.py -q` → **9 failed, 5 passed** (3.89 s). The 9 failures are all `TypeError: ... got an unexpected keyword argument 'init_mode'` (solver integration missing) plus 3 `test_legacy_path_is_bit_identical_to_pre_patch` `AssertionError` (current `_init_new_2d` with `refill_policy` is not bit-identical to the pre-patch replica). **The "15 passed" claim is false on HEAD.**

### 2.4 Root cause

The m17714 branch (commits `b49e67549`/`48c606fb2`) added the `init_mode` wiring into `free_surface_lbm_2d.py`; it was merged via `e72e72d1f` (Merge #2059), then **reverted** by `ab2685302` (m17768 "1 个文件被门禁滤除") which restored the `refill_policy`-based `_init_new_2d` and dropped the `free_surface_init_modes` import. m19572's repair (on its own working tree) was **never committed** (`changed_files: []`), so the current `main` is left with the module + tests but **no solver integration**.

## 3. Level judgement (functional substance)

- **L1 (math/unit)**: met — `free_surface_init_modes.py` has a real NumPy float64 oracle (`average_surround_reference:258-311`) and 5 passing unit tests (oracle parity, literal OSS port, D3Q19 symmetry, active-neighbour filter).
- **L2 (independent functional implementation)**: met — real code `input→compute→output`: `neighbour_average:163-197`, `birth_population:199-256`, mode registry `:53-97`; operator/sensitivity sections of `run_xval.py` run and produce the correct 2.40e-07 vs OSS ref.
- **L3 (system integration)**: **NOT met** — `free_surface_lbm_2d.py` on HEAD has **no** `init_mode`/`free_surface_init_modes` reference (grep: 0 hits); the 9 integration tests fail with `TypeError`.
- **L4 (benchmark verification, reproducible)**: **NOT met** — `repro_cmd` (even corrected path) exits 1 at the system-level section; the registered benchmark value is stale (measured on a tree that no longer exists).
- **L5**: not applicable.

**Verdict: L2.** The module is a genuine independent implementation, but the claimed "succeeded" deliverable (solver wiring + 15 passing tests + reproducible benchmark) is **not present on HEAD** and is **not reproducible**.

## 4. Findings (severity-ranked)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| F1 | **blocking** | Solver integration missing on HEAD — `init_mode` wiring reverted by m17768; 9/14 tests fail `TypeError` | `git log -S "free_surface_init_modes" -- src/tensorlbm/free_surface_lbm_2d.py` → `ab2685302`; `pytest ... -q` → 9 failed |
| F2 | **blocking** | `repro_cmd` not executable — stale path + system-level `TypeError` | `env PYTHONPATH=dev/experiments/.../run_xval.py` → exit 1, `koerner_step_2d() got an unexpected keyword argument 'init_mode'` |
| F3 | **high** | "15 passed" claim not reproducible — actual 9 failed / 5 passed | `pytest tests/test_free_surface_init_modes_xval.py -q` |
| F4 | **high** | Repair never committed — `changed_files: []`, `head_commit: null`; current `main` has no wiring | m19572 result `changed_files` |
| F5 | **medium** | run_artifacts incomplete — `xval_ref_vs_got.png`/`xval_run.log` absent from HEAD (only on `agent/m17714`) | `git ls-tree -r --name-only HEAD | grep xval_ref_vs_got` → empty |
| F6 | **medium** | Benchmark row (id=62) is stale — measured on a tree that no longer exists; not reproducible | `tensor_benchmark_cases` id=62 vs current `run_xval.py` crash |

## 5. Checks not run / limitations

- Did **not** run the full `test_free_surface_dispersion.py`/`test_lng_sloshing.py`/`test_wave_tank2d_tank.py` suites (out of scope; the xval suite alone is decisive).
- Did **not** attempt to re-apply the m17714 wiring (that would be a rework, not an audit).
- The m19572 working tree (`/root/tp-agent/work/m19572`) **does not exist** — its on-disk state cannot be independently re-inspected; only the report text and the current `main` are verifiable.

## 6. Disposition

**request changes / reopen** — the subject's `succeeded` status does not match the on-HEAD substance: the solver wiring is absent, tests are red, and the benchmark is not reproducible. A rework round should land the `init_mode` wiring on `main` (restore `free_surface_lbm_2d.py` integration + re-run the 14-test suite + regenerate artifacts) before this anchor can be confirmed at L3/L4.
