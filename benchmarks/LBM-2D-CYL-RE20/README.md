# LBM-2D-CYL-RE20

Steady two-dimensional flow past a circular cylinder at `Re=20`, validated
against `Cd=2.05` with an 8% relative tolerance.

## Reproduce

```bash
bash benchmarks/LBM-2D-CYL-RE20/run.sh
```

The script runs D=40 for 15000 steps and D=60 for 30000 steps, then writes:

- `benchmarks/LBM-2D-CYL-RE20/verdict.json`
- `docs/m33391/LBM-2D-CYL-RE20_R3_report.md`
- `docs/m33391/fig_*.png`
- `/tmp/report.json` (platform report payload)

Set `THREADS` to change CPU parallelism, for example `THREADS=4 bash ...`.

## Implementation

The runner uses TensorLBM's D2Q9 BGK collision/streaming, Zou/He inlet and zero-gradient outlet,
slip lateral boundaries, and **half-way bounce-back** on the cylinder surface
(primary boundary). Drag is measured with the per-link momentum ledger

```text
F_link = c_i * (f_i + f_opp(i))
```

which is the standard Ladd momentum-exchange expression. The **BFL**
(interpolated bounce-back) curved boundary is retained as an alternative
(`--boundary bfl`); at `q=1/2` the BFL per-link ledger reduces exactly to the
half-way Ladd expression, so the two share the same force estimator. The BFL
operator is evaluated on a fluid-margined patch around the cylinder for speed;
a regression test verifies exact equality with the full-grid library operator.

## Reference provenance

The design reference is Norberg (1993), Table 1, `Cd=2.05` at `Re=20`. The
sandbox could not retrieve the original table directly. The same value is
independently recorded in-repo in
`src/tensorlbm/verification/cylinder_flow/__init__.py` as Dennis & Chang (1970),
JFM 42:471. The value and tolerance are therefore retained unchanged, with this
provenance nuance disclosed in `case.json` and the final report.
