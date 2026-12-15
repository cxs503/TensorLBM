# Inclined Poiseuille wall benchmark

The [case definition](case.json) records the intended inclined-wall protocol.
The [m32222 R1 verdict](evidence/m32222/verdict.json) retains the original failure. Its two staircase
velocity ratios were 0.97646 at H=12 and 1.89882 at H=24 against a target of
1 within 1%. The output also records incomplete stationarity. The delivered
R1 runner uses halfway bounce-back in its time loop.

The [R2 report](REPORT_R2.md) and [R2 verdict](verdict.json) record another
failure. The reported BFL ratio was 0.1677 and the staircase ratio was −0.0029.
The current runner rejects the nonclosing geometry used for those diagnostics,
including the grid in the historical R2 command. Neither record establishes
second-order convergence for a valid periodic channel.

The [archived development patch](../../development/verification/inclined-poiseuille-bfl/m32222_fix_bc.py.txt)
is a historical source-editing script. It is preserved for inspection. Running
it would write to `run.py`. The [migration ledger](../../docs/architecture/migrations/m32222-inclined-poiseuille-root-file-2026-12-15.json)
records the original bytes and the limited checks on this case.
The [R2 intake ledger](../../docs/architecture/migrations/inclined-poiseuille-r2-intake-2026-12-15.json)
maps the archived R1 files, preserved R2 evidence and missing raw inputs.
