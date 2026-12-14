# Inclined Poiseuille wall benchmark

The [case definition](case.json) records the intended inclined-wall protocol.
The [m32222 verdict](verdict.json) retains the original failure. Its two staircase
velocity ratios were 0.97646 at H=12 and 1.89882 at H=24 against a target of
1 within 1%. The output also records incomplete stationarity. The delivered
runner uses halfway bounce-back in its time loop. The intended two-branch BFL
comparison and its convergence order still need measured results.

The [archived development patch](../../development/verification/inclined-poiseuille-bfl/m32222_fix_bc.py.txt)
is a historical source-editing script. It is preserved for inspection. Running
it would write to `run.py`. The [migration ledger](../../docs/architecture/migrations/m32222-inclined-poiseuille-root-file-2026-12-15.json)
records the original bytes and the limited checks on this case.
