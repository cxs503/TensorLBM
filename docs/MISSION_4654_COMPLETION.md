# Mission 4654 repository-layout record

## 1. Why this report exists twice

The [original mission report at PR #672](https://github.com/cxs503/TensorLBM/blob/47c6c2fc222a44dc0b4c8d2176972342feaabac8/docs/MISSION_4654_COMPLETION.md)
described work on the branch for [PR #668](https://github.com/cxs503/TensorLBM/pull/668).
This page records the paths checked against the current repository. The original
report counted `AGENTS.md` among the root offenders. The
[layout policy](architecture/repository_layout_policy.json) allows it at the root.

## 2. Subsequent relocations

The [documentation ledger](architecture/migrations/docs-process-directories-2026-11-22.json)
records the three summary files under `docs/mission_summaries/`. The
[SDAA ledger](architecture/migrations/sdaa-script-directory-retirement-2026-11-24.json)
records the archived scripts, the maintained baseline launcher, and the
historical checkout needed by the debug trace.

## 3. Relocation table

The second column records the original report's intended destination area.
The third column selects the current path checked by CI. The compatibility
launchers for the SDAA debug trace and M2/M3 validation also remain in `tools/`.

<!-- m4654-relocation-table:begin -->
| root_file | m4654_target | current_path | status |
| --- | --- | --- | --- |
| AGENTS.md | docs/ | AGENTS.md | canonical-root |
| M1_P2_SUMMARY.md | docs/ | docs/mission_summaries/M1_P2_SUMMARY.md | relocated |
| MS2_SUMMARY.md | docs/ | docs/mission_summaries/MS2_SUMMARY.md | relocated |
| SDAA_ROUND3_SUMMARY.md | docs/ | docs/mission_summaries/SDAA_ROUND3_SUMMARY.md | relocated |
| bench_sdaa_baseline.py | benchmarks/ | tools/bench_sdaa_baseline.py | relocated |
| debug_trace.py | scripts/ | development/verification/sdaa-hardware/diagnostics/debug_trace.py | relocated |
| smoke_marker_m4630.py | tests/ | tests/smoke_marker_m4630.py | relocated |
| validate_m2m3.py | tests/ | development/verification/sdaa-hardware/m2m3-equivalence/validate_m2m3.py | relocated |
<!-- m4654-relocation-table:end -->

## 4. Verification

```bash
python tests/test_mission_4654_completion_doc.py
python tools/check_repository_layout.py
```

## 5. Evidence

The original workspace paths and test claims remain available in the
[historical report on main](https://github.com/cxs503/TensorLBM/blob/30a8f0028d395b27187889424f920619ec5133dd/docs/MISSION_4654_COMPLETION.md).
The two migration ledgers retain the original Git object IDs and SHA-256
fingerprints for the summary and SDAA files.

## 6. Scope

The guard checks the root policy, the recorded paths and the smoke marker.

## 7. Limitations

The original worktree logs and SDAA numerical runs are outside this path check.
