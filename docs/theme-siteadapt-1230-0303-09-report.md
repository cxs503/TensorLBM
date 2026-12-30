# m36484 — SUBOFF fast-path configuration contract (fail-closed)

Headline: **DONE — implementation complete, pending independent verification — 74/74 invalid & 27/27 mutated configs rejected**

## 1. Selected concrete task (verbatim CLAIMS line)

```json
{"task_key": "theme-adapp-1230-0230-00", "theme": "AD_APP", "topic": "T04-supplement (summarize_audit evidence table validation)", "title": "\u65b0\u589e summarize_audit \u8bc1\u636e\u8868\u751f\u6210\u51fd\u6570\u7684\u72ec\u7acb\u6d4b\u8bd5\uff1a\u5bf9 L=12 \u5c0f\u683c\u5b50 3 \u7a97\u53e3\u5ba1\u8ba1\u7ed3\u679c\u9a8c\u8bc1\u8868\u683c\u884c\u3001\u7a97\u53e3\u7075\u654f\u5ea6\u3001fp64 \u5bf9\u7167\u4e0e fast_path \u6f02\u79fb\u8ba1\u7b97\u7684\u6b63\u786e\u6027", "accept": "\u5bf9 L=12\u3001windows=[2,4,8] \u7684 run_audit \u7ed3\u679c\u8c03\u7528 summarize_audit\uff0c\u9a8c\u8bc1 table \u4e2d 12 \u884c\uff084 \u53c2\u6570\u00d73 \u7a97\u53e3\uff09\u7684 g_ad/g_fd/rel_err \u4e0e\u539f\u59cb\u884c\u9010\u9879\u4e00\u81f4\uff1bwindow_sensitivity \u7684 cosine \u4e0e rel_change \u5bf9\u72ec\u7acb\u53c2\u8003\u6700\u5927\u76f8\u5bf9\u5dee\u22641e-12\uff1bfp64_raw \u5bf9\u7167\u7684 rel_err \u4e0e\u539f\u59cb\u884c\u4e00\u81f4\uff1bfx_fast \u6f02\u79fb\u8ba1\u7b97\u6b63\u786e\uff1bpytest\u226510 \u901a\u8fc7\uff1b\u5168\u90e8\u65b0\u589e\u6587\u4ef6 site_gate=[]", "repo": "TensorLBM", "mission": "m36464", "scenario": "infra-for:suboff", "serves": "pending-card: SUBOFF \u53ef\u5fae\u5f62\u72b6\u4f18\u5316\u7684\u68af\u5ea6\u53ef\u4fe1\u5ea6\u8bc1\u636e\u2014\u2014summarize_audit \u662f\u4f18\u5316\u95ed\u73af\u7684\u8bc1\u636e\u95e8\uff0c\u672a\u6d4b\u8bd5\u610f\u5473\u7740\u4f18\u5316\u7ed3\u679c\u7684\u6b63\u786e\u6027\u65e0\u6cd5\u72ec\u7acb\u590d\u6838", "ts": "2026-12-30T03:34:20.376508+00:00"}
```

Scenario: `infra-for:suboff`; serves: `pending-card: SUBOFF 主锚 C_T 相对实验偏差` — stops silent pseudo-success
records from zero/negative/non-finite physical parameters and enum typos from entering the resistance error budget.

## 2. Case introduction

`tensorlbm.suboff_fast_cpu.SuboffFastConfig` (single-node production SUBOFF fast path) and
`tensorlbm.suboff_fast_dist.SuboffFastDistConfig` (multi-node / full-node fast path) take the physical
scalars that define a run (`L`, `re`, `u_in`, `eps`, `rho0`), the step counts (`steps`, `warm`,
`log_every`), the placement enums (`init`, `stream`, `pin`, `mode`) and derived numbers (`tau`, grid shape,
`P`).  Before this change only `max_wall` was validated (at driver entry); everything else was accepted at
construction and failed later — or silently changed the physics.

## 3. Method

- Added shared validators `_require_positive_real`, `_require_integer`, `_validate_fast_config` in
  `src/tensorlbm/suboff_fast_cpu.py` and `_validate_dist_config` in `src/tensorlbm/suboff_fast_dist.py`.
- `SuboffFastConfig.__post_init__` and `SuboffFastDistConfig.__post_init__` now validate the whole
  contract with `ValueError` before the grid is built; the drivers (`run_suboff_fast`, `run_suboff_fast_dist`,
  `_fullnode_rank`) repeat the validation before allocating shared memory or spawning workers, so a config
  mutated after construction cannot reach the solver either.  `max_wall` keeps its established driver-entry
  validation (`_coerce_max_wall`); `steps = 0` remains legal (zero-step dump runs are pinned by
  `tests/test_theme_siteadapt_1230_0141_76_dist_failure.py`).
- New probe/gate `tools/theme-siteadapt-1230-0303-09_config_contract_check.py` (`--check` one-shot JSON):
  74 predeclared invalid configurations (non-finite / non-positive / wrong-type physical scalars,
  tau <= 0.5 inputs, negative/float/bool step counts, log period, enum typos, non-dict `mults`, non-string
  paths, distributed placement fields), 27 post-construction mutations checked with `SharedMemory` /
  `get_context` / `init_process_group` monkeypatched to fail on any side effect, 7 valid configurations with
  exact `float.hex` fingerprints, and two tiny real L=4 solver runs (uniform/rest).
- Before/after evidence: the pre-change source (HEAD copy of the two modules) was probed with the same
  tool into `docs/theme-siteadapt-1230-0303-09-before.json`; the post-change source into
  `docs/theme-siteadapt-1230-0303-09-after.json`; the four high-impact silent acceptance cases were run in
  a tiny real solver into `docs/theme-siteadapt-1230-0303-09-counterexamples.json`.

## 4. Results

| probe | before (HEAD source) | after (this change) |
|---|---:|---:|
| invalid configs rejected with `ValueError` | 1/74 | 74/74 |
| invalid configs accepted at construction | 69/74 | 0/74 |
| invalid configs raised a non-`ValueError` | 4/74 | 0/74 |
| mutated configs rejected before side effects | 3/27 (`ValueError`) | 27/27 (`ValueError`) |
| valid fingerprints identical to before | — | yes (`valid` blocks equal) |
| tiny L=4 solver fingerprints identical to before | — | yes (`smoke` blocks equal) |

Before-fix outcome histogram of the 74 invalid configs: `{('accepted', None): 69, ('raised', 'ValueError'): 1, ('raised', 'OverflowError'): 1, ('raised', 'TypeError'): 1, ('raised', 'ZeroDivisionError'): 2}`; after: `{('raised', 'ValueError'): 74}`.
Mutation histogram before: `{('raised', 'AssertionError'): 24, ('raised', 'ValueError'): 3}`; after: `{('raised', 'ValueError'): 27}`.

### High-impact silent acceptance counterexamples (pre-change source, real L=4, 2 steps, P=1)

| case | construction | run result | value |
|---|---|---|---|
| `eps = +0.5` (control) | accepted | finite=True, no error | `fx_last = +1.041680` (`0x1.0aab8c0000000p+0`) |
| `eps = -0.5` (inverted hull mask) | accepted | finite=True, no error | `fx_last = -165.030121` (`-0x1.4a0f6c0000000p+7`) |
| `init = "uniform"` (control) | accepted | finite=True, no error | `fx_last = +1.041680` |
| `init = "typo"` (silent degradation) | accepted | finite=True, no error | `fx_last = +1.041680` (identical to uniform) |
| `log_every = 0` | accepted | deferred worker crash after shm/worker startup | `ZeroDivisionError: integer modulo by zero`, `nerr=1`, `reported=1` |
| `re = -1000` / `u_in = -0.06` | accepted (`tau = 0.49928 = 0x1.ff43419e30015p-2`) | deferred worker `ValueError: tau must be finite and greater than 0.5` | after resources |

After this change all of these raise `ValueError` at construction, before any grid/shared-memory/process work.

## 5. Figures

Not applicable: this is a configuration-contract / fail-closed backend task with no physical field or
benchmark curve.  Evidence is numerical JSON (before/after/counterexamples) plus pytest logs.

## 6. Error judgment vs baseline

- Baseline: the pre-change source tree (HEAD copy of `suboff_fast_cpu.py` and `suboff_fast_dist.py`).
- Valid-configuration fingerprints (tau hex, shape, grid coordinates, mults, max_wall, P) are **identical**
  before and after for all 7 valid configurations; the tiny L=4 solver force history is **bit-identical**
  (`uniform fx_last = 0x1.0aab8c0000000p+0`, `rest fx_last = 0x1.db84040000000p-1`, `tau = 0x1.005e5f30e7ff6p-1`).
- Relative deviation on the preserved numerical path: **0** (bitwise equal).  Is it < 3%? **YES** (0%).
- This is a contract/diagnostics scope; no experimental resistance reference is involved and no engineering
  acceptance is claimed here.

## 7. Test evidence

| suite | result | log |
|---|---|---|
| new contract tests | 111 passed, 0 failed, 0 skipped | `docs/theme-siteadapt-1230-0303-09_pytest_new.txt` |
| `test_theme-siteadapt-1230-0207-89_cpu_deadline.py` | 23 passed | `docs/theme-siteadapt-1230-0303-09_pytest_deadline.txt` |
| `test_suboff_fast_cpu.py` | 6 passed | `docs/theme-siteadapt-1230-0303-09_pytest_fast_cpu.txt` |
| `test_suboff_fast_dist.py` | 6 passed | `docs/theme-siteadapt-1230-0303-09_pytest_fast_dist.txt` |
| soft/hard pair (1609-71 + 1754-52) | 28 passed | `docs/theme-siteadapt-1230-0303-09_pytest_soft_hard.txt` |
| `test_theme_siteadapt_1230_0141_76_dist_failure.py` (steps=0 legal contract) | 10 passed | `docs/theme-siteadapt-1230-0303-09_pytest_dist_failure.txt` |
| node smoke + launcher contract + SRES contract | 64 passed | `docs/theme-siteadapt-1230-0303-09_pytest_smoke_launcher.txt` |
| GEMM route pair (1722-25 + 2219-63) | 22 passed | `docs/theme-siteadapt-1230-0303-09_pytest_gemm_routes.txt` |
| **pre-existing failures** `0044_44_production_gemm_provenance.py` | 3 failed / 25 passed | `docs/theme-siteadapt-1230-0303-09_pytest_preexisting_0044_44.txt` |
| **pre-existing failures** `1943_42_route_audit.py` | 2 failed / 24 passed | `docs/theme-siteadapt-1230-0303-09_pytest_preexisting_1943_42.txt` |

Pre-existing failure diagnosis (not caused by this task): both files validate committed evidence records
whose `source_sha256` pins already mismatch the HEAD tree for `gemm_step.py` and
`kernels/small_k_gemm.py` (verified by hashing `git show HEAD:<path>` against the recorded digests before this
change).  Re-generating those evidence artifacts is left to their owning tasks.

## 8. Commands and exit codes

- `PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-0303-09_config_contract_check.py --check` → rc 0
  (`VERDICT PASS`, writes `docs/theme-siteadapt-1230-0303-09-after.json`).
- pre-change probe via HEAD source copy → summary `verdict_pass: false` (74 invalid: 69 accepted, 4 other
  exceptions, 1 `ValueError`).
- pytest commands listed in section 7 (each `PYTHONPATH=$PWD/src python3 -m pytest ... -q`); all logs shipped.
- site_gate self-check on every new/modified file → `[]` (all files).

## 9. Deduplication

- `CLAIMS.jsonl` (latest 60 rows): `m36240` hardened `SuboffAdConfig` (different class), `m36374` hardened
  the T08 micro-benchmark config, `m36457` added only `max_wall` to `SuboffFastConfig`, `m36479` hardened
  `project_volume`.  No prior claim covers the CPU/distributed fast-path config contract.
- Repo history (last 30 commits) and the single open PR (#4241 governance) contain no overlapping change.
- Increment: construction-time fail-closed contract for both production fast-path config classes,
  driver re-validation before side effects, 74-case invalid matrix + 27 mutations, before/after + counterexample
  evidence, 111 new tests.

## 10. Resource use and limitations

- Wall clock: ~1.5 h; tool calls ~40; no remote compute jobs (container-only micro runs, all < 2 min each).
- Known limitations: `suboff_fast_cpu`/`dist` config fields that are file paths are type-checked but not
  existence-checked (unchanged); `mults` dict contents and `r_over_l` are not range-validated here; the
  distributed full-node launch path is validated only through config construction plus the pre-side-effect
  driver check (no multi-node run in the container).
- Pre-existing stale source-digest test failures (section 7) remain open, outside this task's ownership.
- Completion level: **已实测 (container)** for the contract probes and tiny solver numerics; multi-node
  production acceptance is **not** claimed.  **待独立复核** (independent verification required).
