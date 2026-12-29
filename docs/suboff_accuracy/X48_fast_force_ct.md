# X48 — SUBOFF fast-path force-history to C_T audit

## Scope

This audit reads production `SRES` summaries and raw `fx` histories. It does not run a solver, assess stationarity, or claim SUBOFF physical accuracy.

Frozen reference loaded from repository JSON: WSA = 5.998 m², L = 4.356 m, C_T_ref = 0.00314206627053131.

## Results

| case | rows | integrity | max fx summary error | max C_T/C_D error | C_D tail | C_T tail | πDL→WSA increase (%) | πDL mislabel bias (%) | anchor error (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| L12_uniform | 40 | PASS | 1.007e-08 | 0.000e+00 | 3.689173537e+00 | 4.278262342e+00 | 15.968042677 | -13.769347406 | 136060.792732 |
| L12_rest | 40 | PASS | 7.924e-09 | 1.915e-16 | 3.675113221e+00 | 4.261956868e+00 | 15.968042677 | -13.769347406 | 135541.851609 |
| L20_uniform | 40 | PASS | 3.599e-09 | 1.915e-16 | 1.999351439e+00 | 2.318608730e+00 | 15.968042677 | -13.769347406 | 73692.483365 |
| L20_rest | 40 | PASS | 4.822e-09 | 0.000e+00 | 1.976255966e+00 | 2.291825363e+00 | 15.968042677 | -13.769347406 | 72840.070810 |

Overall integrity pass: **True** (4/4 cases).

All logged rows are cross-checked between stdout (`.6e`) and the `fx` file (`.7e`): maximum scaled error 4.559026e-07 against 1.0e-06.
The maximum summary/history scaled error is 1.006603e-08 against the derived 1.0e-07 bound; a raw 1e-12 comparison is not resolvable from this text format.
The coefficient identity is checked separately: maximum `(C_T/C_D)/(S_piDL/S_WSA)-1` scaled error is 1.914705e-16 against 1.0e-12.
The solver emits no full-history cryptographic hash, so coordinated tampering of both stdout and the fx file remains outside this gate.

The anchor-error column is diagnostic only: these are short local micro-smokes and are not stationary. The gated result is the force-history/normalisation identity, not agreement with the experiment.

## Reproduction

The JSON evidence embeds the raw rows, `SRES` payloads, input hashes, source pointers, and every check. Reproduce the four cases from the repository root with:

```bash
mkdir -p runs/x48
for L in 12 20; do
  for INIT in uniform rest; do
    NAME=L${L}_${INIT}
    PYTHONPATH=src python3 -m tensorlbm.suboff_fast_cpu --L "$L" --steps 40 --log-every 1 --threads 2 --pin none --init "$INIT" --fx-file "runs/x48/${NAME}.fx.txt" --tag "x48_${NAME}" > "runs/x48/${NAME}.sres.txt"
  done
done
PYTHONPATH=src python3 tools/suboff_accuracy/x48_fast_force_ct.py \
  --case L12_uniform runs/x48/L12_uniform.sres.txt runs/x48/L12_uniform.fx.txt \
  --case L12_rest runs/x48/L12_rest.sres.txt runs/x48/L12_rest.fx.txt \
  --case L20_uniform runs/x48/L20_uniform.sres.txt runs/x48/L20_uniform.fx.txt \
  --case L20_rest runs/x48/L20_rest.sres.txt runs/x48/L20_rest.fx.txt \
  --output docs/suboff_accuracy/X48_fast_force_ct.json \
  --markdown docs/suboff_accuracy/X48_fast_force_ct.md
```
