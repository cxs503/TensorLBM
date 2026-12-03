# m29826 SCMP forcing comparison and m29856 audit

[Protocol](predeclared.json), [original results](results.json),
[campaign report](REPORT.md), and [independent audit](../../../../docs/m29856/REPORT.md).
The tracked historical aggregate result is FAIL. The individual historical
run outputs in `runs/` are absent from this checkout. This archive is distinct
from the [m29502 follow-up](../m29502/REPORT.md).

From the repository root:

```sh
python development/verification/pluggable-scmp-forcing/m29856/run_xval.py --help
python development/verification/pluggable-scmp-forcing/m29856/make_figure.py --results development/verification/pluggable-scmp-forcing/m29856/results.json
```

Fresh outputs default to `outputs/pluggable_scmp_forcing_m29856/`. The old
checkout and commands are available at the
[pinned revision](https://github.com/cxs503/TensorLBM/tree/b3cf0e9d7cb5576850bf47457de273c3a8f86094/xval/XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT).

[Migration record](../../../../docs/architecture/migrations/scmp-m29856-concurrent-handoff-2026-12-04.json).
