# X363 — SUBOFF soft-geometry wetted-area (WSA) resolution dependence

Lane X363 · kind=audit (target X330) · scenario suboff · serves pending-card
(SUBOFF main-anchor C_T deviation; SP1 error-budget R08 stair-geometry row,
WSA column). Container-only: 0 solver steps, 0 remote jobs.

## 1 Question

X330 measured the soft/hard *ratio* of the 6-connectivity interface cell count
and showed it is resolution-dependent, but never reported the *absolute* soft
geometry WSA against the analytic bare-hull wetted area
`S_analytic = 5.991554684 m^2` (SP0 frozen convention, in-repo machine source
`suboff_analytic_wetted_area`). The main-anchor M1 denominator convention
(WSA vs analytic S) is exactly the quantity disputed by X55/X150/X274/X361, so
an absolute WSA(L) table is the missing column for the SP1 R08 row.

Prereg `prereg/X363.json` (kind=audit, target=X330) written before the
official run; HYPOTHESES.jsonl appended. Hypothesis: the soft geometry
6-connectivity WSA converges monotonically to S_analytic as L grows and some
L enters the +/-1% band (i.e. the 6-connectivity proxy is reliable at high
resolution). Falsification: non-monotonic trend, or L=60 |dev|>5%, or no L in
band.

## 2 Method

For each L in {20, 30, 40, 60}: build the production soft geometry
(`SuboffAdGeometry`, epsilon=0.5 lu, the production default) on the
`SuboffGrid.big(L)` grid; count the 6-connectivity interface cells (solid/band
cells with solid>0.5 and >=1 fluid neighbour — the identical definition X330
used, so the numbers are directly comparable); convert to physical WSA with
`WSA = N_if * (L_phys / L)^2`, `L_phys = 4.356 m`. The analytic reference is
`suboff_analytic_wetted_area(L) * (L_phys / L)^2` (resolution-independent to
quadrature error; the tool asserts the cross-L spread < 0.1%). The hard-mask
WSA is reported for the absolute soft/hard gap.

## 3 Result (zero hand-copy; every number from `X363_wsa_resdep.json`)

| L | N_if_soft | WSA_soft (m^2) | dev_soft vs S_analytic | N_if_hard | WSA_hard (m^2) | dev_hard | in +/-1% band (soft) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 20 | 75 | 3.55776 | -40.620% | 61 | 2.89365 | -51.705% | no |
| 30 | 276 | 5.81892 | -2.881% | 192 | 4.04794 | -32.439% | no |
| 40 | 627 | 7.43572 | +24.103% | 380 | 4.50650 | -24.786% | no |
| 60 | 1783 | 9.39777 | +56.850% | 825 | 4.34838 | -27.425% | no |

`s_analytic` cross-L spread = 0.0000% (quadrature-consistent).
`min_L_soft_in_band = None` (no resolution enters the +/-1% band).

## 4 Verdict (deviation + reference qualification; no "verification passed")

**HONEST-FAIL (falsified).** The preregistered hypothesis is falsified on all
three counts:

1. **Non-monotonic.** dev_soft goes -40.62% (L=20) -> -2.88% (L=30) ->
   +24.10% (L=40) -> +56.85% (L=60). It crosses zero between L=30 and L=40 and
   then diverges to the positive side; it does not converge to S_analytic.
2. **L=60 |dev| = 56.85% >> 5%** (the prereg falsification threshold).
3. **No L in {20,30,40,60} enters the +/-1% band.**

The 6-connectivity interface-cell-count x dx^2 proxy is therefore **not a
reliable estimator of the soft geometry's wetted area**, and it does not
converge to the analytic S as the resolution increases. The soft geometry's
"wetted area" is not well-defined in the same way as a sharp (hard) boundary:
the soft band (0<w<1) is a fuzzy region, and the 6-connectivity count of
cells at the edge of the solid region (w<0.5) is not a good proxy for its
area.

The hard-mask WSA is a consistent *underestimate* of S_analytic at every
resolution (-51.7% / -32.4% / -24.8% / -27.4%), which is the expected
behaviour of a first-order voxel proxy on a curved surface at these coarse
resolutions (the hard mask under-resolves the curved hull, so the interface
shell is too thin). The soft and hard proxies diverge in opposite directions
(soft overestimates at high L, hard underestimates at all L), so the X330
soft/hard *ratio* is a ratio of two unreliable absolute quantities.

**Reference qualification.** S_analytic = 5.991554684 m^2 is the SP0 frozen
analytic bare-hull wetted area (in-repo machine source
`suboff_analytic_wetted_area`, profile meridional metric quadrature); it is
resolution-independent to quadrature error (cross-L spread 0.0000%). The WSA
values here are first-order voxel proxies (6-connectivity interface cell count
x dx^2), not independent measurements; they are reported as deviations from
S_analytic, not as acceptance evidence. No C_T accuracy, stationarity, or
engineering-acceptance claim is made.

## 5 Implication for the SP1 R08 row

The R08 (stair-geometry) row should record that the 6-connectivity WSA proxy
is resolution-dependent and non-convergent for the soft geometry, so any
"WSA" quoted for a soft-geometry run must carry (L, epsilon, proxy
definition) and must not be treated as the analytic S. The main-anchor M1
denominator should remain the analytic S (SP0 convention), not a voxel WSA
proxy.

## 6 Limitations

- Container-only, 0 solver steps: this is a pure geometry measurement, not a
  dynamics run. No C_T is reported.
- epsilon=0.5 lu fixed in lattice units (production default); the band width
  relative to the hull size decreases as L grows (a confounder, noted).
- The 6-connectivity proxy is a first-order approximation; a gradient-based
  (SDF-normal) area estimate would be a better proxy but is out of scope here.
- Independent re-review pending (executor does not self-approve).
- **SDF anomaly (noted, not resolved).** At L=60 the in-repo hull SDF
  (`suboff_component_sdfs["hull"]`) reads -0.8338 ft on the hull axis at
  midship, exactly half the expected -1.6678 ft (= r_over_l * L_phys in ft),
  and crosses zero at ~3-4 lu transverse offset vs the expected 7.0 lu
  radius. The soft solid region (w<0.5) consequently has no interior cells
  (every w<0.5 cell has >=1 fluid neighbour) at every L tested. This does
  not change the non-convergence finding (which is a property of the
  6-connectivity proxy applied to whatever solid region the SDF defines),
  but it means the absolute WSA values here are for the SDF-defined solid,
  not necessarily the full DARPA SUBOFF hull volume. Flagged for a
  separate SDF-audit ticket; not resolved here.

## 7 Reproduce

```
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x363_wsa_resdep.py --build
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x363_wsa_resdep.py --check
```
