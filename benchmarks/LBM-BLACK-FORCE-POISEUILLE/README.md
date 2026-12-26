# Body-force Poiseuille benchmark

This historical case runs a 10 × 10 D2Q9 channel with BGK collision, Guo
forcing and halfway bounce-back. The original acceptance criterion is less
than 3% relative error in centreline velocity. The full velocity profile is
diagnostic.

```sh
python benchmarks/LBM-BLACK-FORCE-POISEUILLE/run.py --out outputs/black_force_poiseuille
```

The command writes `verdict.json` and `profile.png` under the output directory.
Exit status 0 indicates a pass of the centreline criterion. The checked-in
[original verdict](verdict.json) and [independent audit](audit.json) are the
historical records. The historical command's original `profile.png` is absent
from the main Git tree. The [independent audit figure](../../docs/m35444/poiseuille_review.png)
belongs to a separate run.

The independent audit tools live under [`development/audit/m35444`](../../development/audit/m35444).
The [migration ledger](../../docs/architecture/migrations/m35444-poiseuille-audit-tools-2026-12-27.json)
records the original paths, checksums and replay commands.

The runner uses `tau=1.1` and `nu=0.2`. The original case specification lists
`tau=0.9`. The independent audit also records that the original profile
diagnostics compare values at different wall-normal coordinates. The error
figures from those diagnostics require that qualification. The centreline
criterion is independent of that profile comparison.
