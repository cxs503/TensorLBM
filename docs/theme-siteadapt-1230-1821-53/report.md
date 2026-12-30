# SME FP64 benchmark shared-memory setup cleanup

## Result

- Legacy leaked segments at allocation failures 2/3/4: `[1, 2, 3]`
- Fixed leaked segments at allocation failures 2/3/4: `[0, 0, 0]`
- Legal arm matches the pre-fix deterministic numerical contract: `True`
- Legal arm finite: `True`

## Defect and method

`run_app_once` built two shared-memory lists with comprehensions before entering its cleanup `try/finally`. If an allocation raised, the partially built list was lost and earlier segments were neither closed nor unlinked. The fix appends allocations incrementally inside the cleanup scope and nests shared-memory cleanup under worker cleanup so either failure path cannot skip the other.

The probe injects a real exception at each allocation call, records every created segment name, and attempts to reattach after the exception. Reattachment success is a leak; the probe unlinks any such segment to keep the run clean. A legal L=4, P=1, 40-step arm checks the deterministic numerical contract.

## Evidence

| allocation call | legacy created | legacy leaked | fixed created | fixed leaked | fixed exception identity |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 1 | 1 | 0 | True |
| 3 | 2 | 2 | 2 | 0 | True |
| 4 | 3 | 3 | 3 | 0 | True |

## Verification

- `PYTHONPATH=src:. python3 tools/theme-siteadapt-1230-1821-53_shm_cleanup_probe.py --out docs/theme-siteadapt-1230-1821-53/after.json --check`
- Focused regression suite: 228 passed, 8 skipped across the new probe tests and existing SME FP64 benchmark, deadline, output-witness, audit, and variant tests.
- All added or modified files passed the strict site-information scan with `[]`.
- Refreshed the existing deadline evidence because it binds the benchmark source SHA-256; its 9/9 checks passed again.

## Limits

This is implementation and regression evidence pending independent review. It does not make a performance claim and does not replace engineering acceptance. No field plot or analytical curve applies to this resource-cleanup defect; the evidence is the before/after leak table and executable fault injection.
