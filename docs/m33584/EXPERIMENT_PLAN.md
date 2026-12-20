# Experiment Plan — mission 33584

## Decision
Determine the smallest defensible solver/case correction that makes `LBM-OSC-CYL-CM-STOKES-BETA100` meet its predeclared acceptance rule without changing the reference, tolerance, geometry convention, or fit window.

## Alternatives
- A0: keep the R1 implementation (legacy all-solid-node momentum sum) and report honest FAIL.
- A1: replace only the E1 force estimator with the repository's validated wet-node Ladd momentum exchange, retaining the same flow solve and all cross-checks.
- A2: change the numerical model (MRT, boundary scheme, resolution, or forcing) if A1 does not pass.

## Hypothesis
H1 (leading): the R1 E1 estimator includes solid-interior links on the staircase cylinder and is biased high by about 30%; the wet-node estimator will remove this bias while leaving the flow field unchanged.

## Outcome metrics and unit of analysis
- Primary: `C_I(E1, D_halfway, nominal a0)` from the first-harmonic cosine coefficient of the force trace.
- Secondary: `C_Q`, E2 traction, area-diameter normalization, measured-acceleration normalization, fit-window/harmonic sensitivity, D=16/D=24 ladder, stability, and legacy-estimator diagnostic on the identical trajectory.
- Unit of analysis: one deterministic 2700-step D=24 run; D=16 is a resolution cross-check.

## Baseline/control
R1 stored result: `C_I=1.5121480189697931`, relative error `0.3040255424023742` versus `1.1596`. The R1 trajectory is the control for estimator-only comparison because A1 does not alter collision, streaming, forcing, boundary, or geometry.

## Predeclared thresholds and stopping rule
- PASS iff `|C_I - 1.1596| / 1.1596 <= 0.10` and the trace is finite/stable.
- No reference, tolerance, fit-window, harmonic-order, or diameter-convention changes after seeing results.
- Stop after A1 if the primary rule passes and regression tests pass; otherwise report honest FAIL and retain A2 as future work.

## Variables and confounders
- Changed variable: E1 force reduction only (all-solid-node sum -> wet-node fluid/solid links).
- Controlled: D2Q9 BGK, Guo forcing, halfway bounce-back, periodic box, D/box/KC/beta/u0, 2700 steps, transient/measurement windows, dtype, threads.
- Confounders: staircase diameter convention, finite-box confinement, under-resolved Stokes layer, KC=1 nonlinearity, force-estimator timing, and measured versus nominal acceleration. These are measured by existing cross-checks rather than tuned.

## Repetition rationale
The solver is deterministic and the acceptance decision is binary; one full D=24 run plus the predeclared D=16 resolution check is sufficient for the primary decision. Fit-window subwindows quantify temporal variability without claiming statistical independence.

## Environment
Repository `TensorLBM`, branch `agent/m33584`, Python/PyTorch CPU float64, one thread, cluster queue (no node selection). Exact command and raw JSON/NPZ paths are recorded in the verdict and report.

## Analysis
Use the existing least-squares harmonic decomposition and programmatically inject all numbers into the verdict/report. Compare A1 against the fixed reference and against the legacy estimator on the same run. Report relative errors, sensitivity ranges, and any deviations; do not substitute cross-checks for the headline metric.

## Safety/resource limits
No changes to `.git`, no push, no main-branch edits. Heavy runs are submitted to the cluster queue; local work is limited to short tests.

## Interpretation limits
A PASS validates this benchmark configuration and estimator correction, not all oscillatory-cylinder regimes. KC=1 nonlinearity and coarse Stokes-layer resolution remain limitations and must be reported even if the primary tolerance is met.

## Outcome and deviations
- A1 (wet-node E1) was implemented as a general correctness improvement, but it leaves the production headline unchanged because solid-interior populations are zeroed. It therefore does not satisfy the stopping rule.
- Diagnostic A2 controls were run without changing the declared benchmark: exact-momentum Guo (no effect), MRT (D=12 `C_I=1.4946`, no improvement), 10-period spin-up (D=12 `C_I=1.3752`, still outside tolerance), and box=8D (D=24 `C_I=1.2833`, +10.7%, but not the declared box=12D case).
- Decision: retain the fixed reference/tolerance/model, report honest FAIL, and document that the remaining gap is not an estimator or forcing bug. Required future conditions: owner-adjudicated reference/applicability decision for Re=100/KC=1, or a substantially different validated model/regime with converged spin-up and resolved Stokes layer.
- A3 initial-condition control: phase-shifted uniform-flow start at D=12 changes C_I by only 5.3e-5; not pursued as a production fix.
- A3 initial-condition control (D=24 confirmation): C_I=1.5121641424 versus 1.5121480190 at rest; optional phase hooks were reverted and no initial-condition change is retained.
- Long-spin-up control: D=24 after 20 transient periods gives C_I=1.3277377507 (+14.5%), residual 0.111. The trend is flattening and still fails; increasing spin-up would also violate the declared 2700-step case, so no spec change is made.
