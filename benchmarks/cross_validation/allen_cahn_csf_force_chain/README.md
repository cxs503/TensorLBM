# XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN — committed run evidence

Anchor: `XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN` (missions m17410 round 1,
m22329 round 2, m29159 rework round 2).

Cross-validation of the TensorLBM Allen-Cahn / CSF **force chain**
(`phi -> mu(phi) -> F = mu grad(phi)`, plus the dynamic `F_p`/`F_v` terms and
the density-deviation pressure formulation) against the reference
implementation `lssfau/lbmpy`, `lbmpy/phasefield_allen_cahn/`
(Fakhari / van der Graaf, PhysRevE.96.053301). Reference values are read out
of the installed lbmpy source at run time — nothing hand-copied.

## Files

| file | content |
|---|---|
| `runs/xval_allen_cahn_force_chain.json` | full ref-vs-got benchmark: 7 cases x 2 operator variants, rel-L2 force, recovered sigma, spurious tangential fraction, radial force profiles, lbmpy provenance (sha256), decision block |
| `runs/xval_allen_cahn_force_chain.csv` | per-case one-line table (same numbers) |
| `runs/fig_force_chain_droplet.png` | radial force profile ref vs got (C2 droplet) |
| `runs/fig_force_error_slice.png` | force error field slice (C2 droplet, central7) |
| `runs/m22329_dynamic_chain_point.json` | dynamic chain point run (24^3, 10:1, 200 steps, density-deviation, terms st+p+v): finite, max\|u\|, Young-Laplace dp trace |

## Reproduction (repro_cmd)

```bash
# static force chain, ref vs got (writes artifacts/xval_m17410/, ~2 min CPU)
python3 benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_m17410_allen_cahn_csf_force_chain.py --quick

# dynamic chain point (writes artifacts/xval_ac_csf_force_chain_m22329/point.json)
python3 benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_ac_csf_force_chain_m22329.py --grid 24 --radius 7 \
    --width 1.75 --steps 200 --out artifacts/xval_ac_csf_force_chain_m22329

# integration guard (main solver -> force chain wiring)
python3 -m pytest tests/test_allen_cahn_csf_integration.py -q
```

The committed `runs/` copies above were produced by exactly these commands on
2026-12-02 (worktree m29159, branch agent/m29159); the JSON `decision` block
is byte-identical to the board-audit re-run recorded in
`docs/audit_m17410_verdict.md`.

## Graded metrics (threshold 15%, owner accuracy standard)

| case | variant | rel-L2 force (ref vs got) | within 15% |
|---|---|---|---|
| C1-planar | central7 | 5.02e-16 | yes (machine precision) |
| C1-planar | isotropic_d3q19 | 2.92e-16 | yes (machine precision) |
| C2-droplet-R16 | central7 | 1.121e-01 | yes |
| C2-droplet-R16 | isotropic_d3q19 | 1.17e-14 | yes (machine precision) |
| C3-droplet-W3 | central7 | 2.058e-01 | **no** (honest FAIL, anisotropic 7-pt family on thin interface) |
| C3-droplet-W3 | isotropic_d3q19 | 6.37e-15 | yes (machine precision) |
| C3-droplet-W4 | central7 | 1.121e-01 | yes |
| C3-droplet-W4 | isotropic_d3q19 | 1.17e-14 | yes |
| C3-droplet-W6 | central7 | 3.990e-02 | yes |
| C3-droplet-W6 | isotropic_d3q19 | 1.34e-14 | yes |

Recovered surface tension: isotropic sigma_err = -6.470e-02, bit-identical to
lbmpy's own value on the same analytic profile (shared discretisation bias,
not a porting error).
