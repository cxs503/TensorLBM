# X119 adversarial review

## Reviewed artifacts

| Artifact | SHA-256 |
|---|---|
| `tools/suboff_accuracy/x119_confirm_budget.py` | `1dfbac0ca7c50071fd6ab02fe86e81118f7dae8960ae9b8ff6c1359711379fbe` |
| `tools/suboff_accuracy/x119_test_confirm_budget.py` | `f0f979b3f4ebe060b7c7e74ae9e7492eb3847a308b609c78d8e4c0c9663e64cc` |
| `docs/suboff_accuracy/X119_confirm_budget.json` | `7ac2f45dd460a1d030ccc2d82f1424a953f2457f6ffc877e3a5040b996dd8041` |
| `docs/suboff_accuracy/X119_confirm_budget.md` | `e88a2f0118e0ebc3cbce5a6a0695f9c18721f63ecd85f9ea0c57da5d6c0d5cb7` |

## Independence limitations

- The reviewer is the executor and author of X119; this is a self-review, not an independent second-model review.
- Raw JSON and repository source were re-read, but no remote solver, independent run-length experiment, or physical C_T validation was performed.
- The related CH-H8 test file was executed without modification; its result is reported below rather than treated as an X119 pass.

## Scope and checks performed

- Reconstructed the execution path from raw evidence to protocol steps, wall time, node-hours, rank-hours, coverage status, and selection gate.
- Checked invalid numeric types, non-finite values, zero/negative values, missing protocol fields, insufficient warm-up, insufficient sample blocks, and insufficient sample fraction.
- Checked tampered committed JSON/Markdown with `--check`, mutated raw repeat geometry, failed repeats, changed return codes, and changed fast-reference provenance.
- Checked that the main anchor is selected by `A1`, not by list position.
- Checked that missing L/Re/u_in/procs evidence is withheld rather than invented.
- Ran `PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x119_test_confirm_budget.py`: **50 passed, 1 third-party deprecation warning**.
- Ran `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x119_confirm_budget.py --check`: **PASS**.
- Ran the related regression `PYTHONPATH=$PWD:$PWD/src pytest -q tools/suboff_accuracy/x119_test_confirm_budget.py tools/suboff_accuracy/chh8_test_recompute.py`: **65 passed, 1 failed**. The failure is the pre-existing CH-H8 assertion that the production fast path contains two direct `torch.mm` calls; the current source uses the common GEMM dispatcher. X119 did not modify that source or test.
- Strict site-information scan returned `[]` for all four implementation/evidence files.
- `git diff --check` passed.

## Severity-ranked findings

### F1 — Medium — fixed: anchor selection was order-dependent

- **Evidence:** the first implementation read `case["anchors"][0]`.
- **Counterexample:** reversing the anchor list changes the selected speed and Re while leaving the physical main anchor unchanged.
- **Remediation:** select exactly one anchor with `id == "A1"` and fail closed otherwise.
- **Verification:** `test_target_anchor_selection_is_order_independent` passes.

### F2 — Medium — fixed: rank count was mislabeled as core count

- **Evidence:** the first implementation computed `wall_h * procs` and called it `core_hours`; the raw L=240 evidence records multiple threads per rank.
- **Impact:** the field could understate actual core-hours and be misused as a resource metric.
- **Remediation:** rename the field to `rank_hours`; withhold rank count for the fast reference because its raw rung does not record it.
- **Verification:** `test_budget_separates_wall_time_and_node_hours` checks `rank_hours`; the fast-reference row has `procs=null` and `rank_hours=null`.

### F3 — Medium — fixed: cross-resolution cost ordering could imply a recommendation

- **Evidence:** the first implementation sorted all cost rows by wall time even though L and step semantics differ.
- **Impact:** an L=120 row could appear "cheaper" than an L=240 row without accuracy equivalence.
- **Remediation:** preserve evidence order, add `comparability_group`, and state that rows are not ranked across L or step semantics.
- **Verification:** `cost_only_rows` carries `comparability_group`; `selection_gate.cost_only_order_is_not_a_recommendation` remains true.

### F4 — Low — open: output pair is not written atomically

- **Evidence:** `main()` writes JSON and Markdown sequentially.
- **Impact:** an interrupted write can leave a stale JSON/Markdown pair; `--check` detects the mismatch but does not prevent it.
- **Remediation:** in a future revision, write both to temporary files and replace them only after both renders succeed.

### F5 — Low — open: frozen loaders are intentionally brittle

- **Evidence:** loaders require exactly three raw L=240 files, six successful repeats, the current two-node configuration, and the current failed-probe fast-reference provenance.
- **Impact:** adding new evidence causes a fail-closed error instead of automatic incorporation.
- **Assessment:** acceptable for this frozen audit snapshot; a future schema version should support explicit evidence-set versioning.

### F6 — Low — open: pilot L/Re are parsed from a free-text case label

- **Evidence:** `load_gpu_l90_pilot()` extracts L and Re from the `case` string.
- **Impact:** a wording change fails closed; silent misparse is unlikely because the regex requires explicit `L` and `Re` tokens.
- **Remediation:** add structured L/Re fields to future pilot evidence.

### F7 — Medium — out of scope: related CH-H8 code-routing assertion is stale

- **Evidence:** `chh8_test_recompute.py::test_production_fast_path_has_two_direct_mm_and_no_dispatch` fails with `0 == 2`; current `suboff_fast_cpu.py` calls `gs._mm_out`.
- **Impact:** CH-H8's code-routing claim no longer describes the current source. X119 exposes the corresponding measured/current source-hash mismatch but does not rewrite the historical audit.
- **Remediation:** a separate audit update should version the CH-H8 claim against the new source hash. No existing test was changed in X119.

## Overstated claims check

- X119 does **not** claim a validated cheapest configuration; `validated_cheapest` is `null` and `n_selection_eligible` is zero.
- X119 does **not** claim physical accuracy, stationarity, or a completed confirmation run; `physical_validation` and `cfd_validation` are false.
- The L=240 wall times are explicitly extrapolations from short throughput records.
- The fast reference is explicitly Grade C, from a failed probe with zero completed runs.
- The two-node and fast-reference budgets are conditional where raw L/Re/u_in/procs metadata are absent.

## Checks not run

- Remote solver execution and main-anchor C_T measurement.
- Independent run-length wall-clock validation.
- Same-batch factorial sweep over Ma, lattice, GEMM path, and checkpoint splitting.
- Full repository test suite.
- Independent second-model review.

## Disposition

**Approve with notes as a cost-only, fail-closed budget audit.** Do not use X119 to select a confirmation configuration until the withheld dimensions are measured and an independent reviewer reproduces the evidence. The open findings are non-blocking for the stated cost-only scope; F7 requires a separate historical-audit update.
