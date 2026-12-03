# DIFF: OSS / literature vs TensorLBM — pluggable SCMP forcing (Guo / EDM / shift)

**Anchor:** `XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT` · repo `TensorLBM` · mission 29826

## 1. What the OSS / literature consensus provides

| source | method | what it gives |
|---|---|---|
| Guo, Zheng & Shi (2002) PRE 65, 046308 | Guo forcing `S_i = w_i(1−1/(2τ))[(c_i−u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]`, `u = v + F/(2ρ)` | second-order force injection, mass-conserving source (`ΣS_i=0`) |
| Kupershtokh (2004); Kupershtokh et al. (2009) | EDM `f_out = f − (f−f^eq(v))/τ + [f^eq(v+F/ρ) − f^eq(v)]` | exact momentum addition (`Σc_iΔf = F` per step) |
| Shan & Chen (1993); Sukop & Thorne (2006) | velocity shift `f_out = f − (f−f^ eq(v+τF/ρ))/τ` | historical first-order forcing |
| Yuan & Schaefer (2006) | CS EOS `ψ = √(2(ρcs²−p_ EOS)/cs²)`, `a=1, b=4, R=1` | EOS-derived pseudopotential, `T_c=0.09433` |
| lbmpy / TCLB / Palabos (OSS) | switchable forcing set on one SCMP kernel | the "pluggable" design pattern |

## 2. What TensorLBM implements (this anchor)

`src/tensorlbm/multiphase.py:940-1090` — `collide_sc_single_component`:

| scheme | formula (repo) | matches literature |
|---|---|---|
| `velocity_shift` | `u_eq = u + τF/ρ; f_out = f − (f−f_eq)/τ` | ✅ Shan-Chen / Sukop |
| `edm` | `f_out = f − (f−f_eq(u))/τ + [f_eq(u+F/ρ) − f_eq(u)]` | ✅ Kupershtokh |
| `guo` | `u_phys = u + F/(2ρ); S_i = w_i(1−1/(2τ))[(c_i−u_phys)·F/cs² + (c_i·u_phys)(c_i·F)/cs⁴]; f_out = f − (f−f_eq)/τ + S` | ✅ Guo 2002 eq. (20) |

**Verified in this round:** the momentum-injection identity
`Σᵢ cᵢ(fᵢ^out − fᵢ^BGK) = F` holds at **machine precision (1e-12)** for all
three schemes in both the repo (torch) and the reference (numpy) arms —
`runs/results.json → momentum_identity`.

## 3. Differences / gaps found

| # | difference | severity | evidence |
|---|---|---|---|
| D1 | **guo vs edm are NOT interchangeable at `(G=1, T=0.08, τ=1)`**: pressure-tensor `σ` differs by 233× (guo `9.6e-6` vs edm `2.245e-3`); guo vapour bulk density 20-24% below Maxwell | **BLOCKING for A4** (scheme-independence gate) | `runs/results.json → scheme_independence` |
| D2 | guo droplet `R_eq` expands 1-2 cells beyond the seed radius (spurious-current driven); edm contracts | non-blocking (documented) | `runs/*.json → final.R_eq` |
| D3 | m29502's claimed `ρ_l≈0.35, ρ_v≈0.01` is **not** the YS2006 CS Maxwell value (`ρ_l=0.2804, ρ_v=0.0311` at T=0.08) — the earlier report used an unverified anchor | **correction** | `ref_sc_numpy.maxwell_phase_cs(0.08)` |
| D4 | `τ=1` degeneracy: `velocity_shift` ≡ `edm` algebraically (both relax to `f_eq(u+F/ρ)`) | non-blocking (documented in `tests/test_xval_sc_edm_laplace_r2.py`) | — |

## 4. Disposition

The **implementation** of all three forcing schemes is correct (D1 is a
*physics* limitation of the SCMP model at this parameter set, not a code
defect).  The **edm** scheme is the recommended default for surface-tension
benchmarks at `(G=1, T=0.08)`; the **guo** scheme should be used with a
spurious-current-aware calibration (e.g., lower `G` or a flat-interface
measurement) when scheme-independence is required.
