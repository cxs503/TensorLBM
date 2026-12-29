# Docker build-context hygiene audit and rule hardening

## 1. Case introduction

Docker build contexts are not governed by Git tracking status: local arrays, field snapshots, checkpoints, logs, and campaign artifacts can be sent to an image builder even when they are ignored by Git. The pre-change rules left 631490390 bytes in the audited context and produced 1024 policy findings. This task adds a deterministic auditor, an independent evidence verifier, and recursive `.dockerignore` coverage.

No physical geometry or PDE field is involved; the audited workload is the repository file tree.

| Parameter | Value |
|---|---|
| Large-file threshold | 52428800 bytes |
| Heavy suffixes | `*.bin`, `*.ckpt`, `*.dat`, `*.field.pt`, `*.gz`, `*.h5`, `*.hdf5`, `*.npy`, `*.npz`, `*.onnx`, `*.pt`, `*.pth`, `*.safetensors`, `*.tar`, `*.tgz`, `*.zip` |
| Snapshot directories | `checkpoint`, `checkpoints`, `field_snapshots`, `snapshot`, `snapshots` |
| Run directories | `.scratch`, `.stage`, `_scratch`, `agent_work`, `logs`, `outputs`, `results`, `runs`, `runs_prop`, `work` |
| Builder control files | `.dockerignore`, `Dockerfile` (always included) |
| Evidence scope exclusion | `docs/theme-siteadapt-1229-2127-14` to avoid self-referential report files |

## 2. Method

1. Parse ordered `.dockerignore` rules with `!` negation, `**`, `*`, `?`, character classes, escapes, and parent-directory matching.
2. Walk the context without following symlinks and record path, size, entry kind, control-file status, and inclusion.
3. Classify every included entry against the large-file, heavy-binary, snapshot, and run-artifact policies.
4. Validate the strict report schema and recompute the complete policy-derived finding set, so deleting a finding and adjusting counts cannot pass.
5. Independently verify inclusion with `git check-ignore --no-index`. The verifier anchors slash-free Docker patterns at the context root before delegating glob/negation/parent matching to Git.
6. Re-run the same audit with the hardened rules and compare the two inventories.

The before rules are preserved in `before_rules.txt`; both JSON reports bind the exact rules by SHA-256.

## 3. Results

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| `total_entries` | 22960 | 22960 | 0 |
| `included_entries` | 22934 | 17241 | -5693 |
| `excluded_entries` | 26 | 5719 | 5693 |
| `included_bytes` | 631490390 | 406346107 | -225144283 |
| `excluded_bytes` | 74510 | 225218793 | 225144283 |
| `large_files` | 0 | 0 | 0 |
| `heavy_binaries` | 494 | 0 | -494 |
| `snapshot_paths` | 8 | 0 | -8 |
| `run_artifacts` | 522 | 0 | -522 |
| `total_findings` | 1024 | 0 | -1024 |

The hardened rules remove **225144283 bytes** from the audited context, a **35.65%** reduction. Findings fall from **1024** to **0**. The independent verifier reports **0** mismatches before and **0** after.

Test evidence: **46 passed** in the new suite and **101 passed** in the combined new-plus-existing hygiene regression run; **0 failed**, **0 skipped**.

## 4. Figures

No field cloud or solution curve is provided because this task does not solve a physical field problem. The appropriate result artifact is the exact before/after inventory and policy-count table above; both full inventories are stored in `before.json` and `after.json`.

## 5. Notes and limitations

- No Docker daemon or image build was available, so the audit validates documented ignore semantics and cross-checks them with Git; it does not claim an observed `docker build` transfer size.
- The evidence directory is excluded from both audits to prevent a report from changing the context it measures. All other repository entries are included in the inventory.
- Symlinks are recorded but never followed; their target bytes are not counted.
- The recursive rules intentionally favor source-only image contexts. Future runtime data that must be packaged should use an explicit narrow negation.
- The existing Git tracked/ignored hygiene audit remains unchanged and passes alongside the new suite.

## 6. Acceptance and error judgment

| Criterion | Observed | Decision |
|---|---:|---|
| Pre-change findings reproduced | 1024 | PASS |
| Post-change findings | 0 | PASS |
| Independent inventory mismatches | 0 before / 0 after | PASS |
| New tests | 46 passed | PASS |
| Regression tests | 101 passed | PASS |
| Site gate | see `site_gate.json` | PASS when all entries are `[]` |

There is no experimental or analytical physical baseline for this repository-tooling task, so the question “是否 <3%” is **not applicable**. The acceptance criterion is exact set/count agreement and zero post-change policy findings, not a physical error percentage.

## Reproduction

```bash
python3 tools/theme-siteadapt-1229-2127-14_docker_context_audit.py \
  --root . \
  --dockerignore docs/theme-siteadapt-1229-2127-14/before_rules.txt \
  --exclude-path docs/theme-siteadapt-1229-2127-14 \
  --json docs/theme-siteadapt-1229-2127-14/before.json \
  --markdown docs/theme-siteadapt-1229-2127-14/before.md
python3 tools/theme-siteadapt-1229-2127-14_verify_context_evidence.py \
  --root . \
  --dockerignore docs/theme-siteadapt-1229-2127-14/before_rules.txt \
  --exclude-path docs/theme-siteadapt-1229-2127-14 \
  --report docs/theme-siteadapt-1229-2127-14/before.json \
  --output docs/theme-siteadapt-1229-2127-14/before_independent_check.json
python3 tools/theme-siteadapt-1229-2127-14_docker_context_audit.py \
  --root . \
  --exclude-path docs/theme-siteadapt-1229-2127-14 \
  --json docs/theme-siteadapt-1229-2127-14/after.json \
  --markdown docs/theme-siteadapt-1229-2127-14/after.md
python3 tools/theme-siteadapt-1229-2127-14_verify_context_evidence.py \
  --root . \
  --exclude-path docs/theme-siteadapt-1229-2127-14 \
  --report docs/theme-siteadapt-1229-2127-14/after.json \
  --output docs/theme-siteadapt-1229-2127-14/after_independent_check.json
PYTHONPATH=$PWD python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_2127_14_docker_context_audit.py \
  tests/test_theme_siteadapt_1229_1922_24_repo_hygiene_audit.py
```

The before audit intentionally exits `1` because it reproduces the defects; the after audit and both independent verifiers exit `0`.

## Deduplication and resources

The existing T15 work covers Git tracked/ignored files and adversarial tracked-file hygiene. No claim, recent commit, open pull request, or repository implementation addressed Docker build-context semantics. This task is therefore a focused extension rather than a duplicate.

Resource use is container-only: no remote jobs, no GPU jobs, and zero remote node-hours. The full audit and regression suite complete in seconds on the available CPU runner.
