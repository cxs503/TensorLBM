# R26–R29 · Drag, conservative transfer and discrete derivatives

These optional CPU benchmarks extend [the R25 D2Q9 experiment](../adnum_drag). They belong to TensorLBM because they implement and verify discrete boundary and kinetic operators. No public API, production solver, default case, workflow or gate changes. The companion archive and interpretation for the JCP study live in [TensorPapers PR 1335](https://github.com/cxs503/TensorPapers/pull/1335). This directory contains no experimental measurements or external solver dependency.

## Reproduction

Use Python 3.12, NumPy, CPU PyTorch for the independent gradient test, and a C++17 compiler supporting the flags in reproduce.py. The recorded build used g++ 14 on x86-64. Set PREVIOUS to the R21-R25 evidence directory of the companion archive, at TensorPapers revision 0211b041ce4450b6d1a378d1f26272c34d58048a or its descendant. Only data are read from that directory. Run in this directory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B test_transfer.py -v
scratch=$(mktemp -d)
python -B reproduce.py "$scratch/bin" --out "$scratch/raw" --previous "$PREVIOUS"
```

For a compile-only check omit both optional arguments. Keep the scratch path on a filesystem supporting hard links. The long serial campaign runs billions of cell updates, including full 3D finite differences. Output directories must be fresh. Each driver records failure or stops on errors. The no-filter channel can trigger the inherited state guard. Numerical agreement is more portable than timings or byte equality. Hashes identify exact artifacts.

## R26 · Fixed link policies

The wall is a D2Q9 circular BFL boundary. Compute linear interpolation on unmarked links and the quadratic update from R25 only where marked. Hold the mask fixed from rest through the full time horizon. The nominal quarter budget is ceil(48 N / 190). The separate 90% test uses a fraction of link count. Map each target to the nearest source wall angle within the same lattice direction. Use stable ordering by direction and fluid cell index. D40 uses transferred D20 scores, without computing a D40 adjoint. Keep the sensitivity to the mean drag separate from the maxima used for physical validation.

The variable-density case uses D20, lattice U = 0.05, fixed-pressure outlet, TRT product 3/16, 110 advective times. The other family uses U = 0.025, unit odd relaxation, constant reference density in velocity terms, impedance outlet, 150 advective times. Both use Re = 100, a 30-unit ramp, sample spacing 0.025 and the R25 channel. Always compare within the same family. Fewer quadratic evaluations do not imply a faster full solver.

## R27 · Matrix-free reverse sweep

The hand-coded vector-Jacobian products in reverse.cpp specialize the PyTorch graph to D20, a fully ramped pressure-outlet state, fixed solid topology and zero linear-to-quadratic blend. The term from the force sample and the term propagated through future states enter each link derivative exactly once. The native path computes both the link derivative and the volume indicator. It stores one full checkpoint every 16 steps, replays that block, and retains two velocity components and the link differences per replay step.

For collision adjoint b, use weighted moments h = sum(w b), m = sum(w b c), S = sum(w b ccᵀ). At velocity u, the equilibrium contributions to the momentum and density adjoints are

```math
g_j=\omega_e(9 S u-3 h u)+3\omega_o m,\qquad
g_\rho=\omega_e[h(1+1.5 |u|^2)-4.5 u^T S u].
```

The transpose adds the remaining linear even and odd parts and then reverses the boundary overwrites and streaming. A 2×2 mean-replacement defect is contracted with the postcollision adjoint every 16 steps. Use absolute contractions summed by diameter. The first prefix reaching a chosen share determines a fixed mesh for a fresh run, clipped to [4,19]. This is goal-based static refinement. No moving grid or derivative of a discrete ranking is assumed.

The validation replays start at 105 D/U and always use the same 1600-step horizon. Score the mean of the last 80 drag samples. Changing the training horizon changes the training objective. The early experiment starts at the end of the ramp and does not need a 100-unit pilot. The wall mask uses the top 48 gradients. The early mesh uses the 98% indicator prefix after 400 steps. Three shuffled blocks separately compare cold runs and reference solves. Cold cost includes pilot, snapshot, reverse sweep, selection and a restart from rest. Each campaign runs one timed child at a time, with other campaigns potentially active on the same machine.

## R28 · Population exchange

The interface lies between active columns. Coarse volume is four times the fine volume and one coarse step spans two fine steps. In each substep duplicate the coarse donor over two fine rows, shift by one fine row for a diagonal and bounce out-of-channel links locally. Accumulate four fine slots of weight 1/4 per coarse receiver. No overlapping or discarded ghost layer. The sender ledger debits outgoing populations independently of the receiving pulls, reversing the direction of wall reflections. After both substeps the receiver ledger adds each population in fine-volume units, with multiplier four on coarse cells. Record the maximum absolute per-step defects in mass, x and y momentum, then directions 0 through 8. Include physical wall impulses in the momentum accounting. This measures the interface exchange alone.

The last fine center is at cut D. With cell-centered volumes the outlet center lies half a fine spacing upstream of the uniform reference. A transverse fourth-difference filter and pairwise population averaging add local dissipation while preserving column or pair sums. A closed-pulse test checks the total weighted mass independently. Open inlet/outlet and curved BFL interpolation are outside the interface balance. Keep the raw no-filter failure. The R25 overlap diagnostic was a same-plane flux difference and has different units.

## R29 · Periodic three-dimensional Stokes cell

sphere.cpp uses the linearized D3Q19 BGK equation at relaxation time 1 and kinematic viscosity 1/6. The pressure perturbation and three postcollision momenta suffice to reconstruct all populations. A uniform x momentum density increment g drives a periodic simple cubic array with one fixed sphere. The input load is g L³. A dual number propagates derivatives of the wall distance and reflected population. The second linear streaming sweep transports tangent moments. Solid membership and interpolation branches are frozen locally. Centered radius checks use actual reruns at a ± 0.0001. No fitted hydrodynamic radius is used.

With Nf fluid nodes the wall force must approach g Nf. The pressure-gradient convention gives drag g L³. Superficial velocity U is the sum of postcollision x momentum minus the half-force correction on fluid nodes, divided by L³. The drag factor is K = g L³/(6πνaU). This is a periodic Stokes resistance, with neither an external wake nor inertial terms. The corresponding derivative at fixed box and drive is −K(1/a + U′/U). Agreement with the discrete finite difference does not establish convergence of the radius derivative. The archive compares to the [Sangani and Acrivos series](https://doi.org/10.1016/0301-9322(82)90047-7) and retains the separate measured wall force.

## Scope

Use the results only for these fixed geometries and parameters. This study does not demonstrate grid independence, a generally fastest method, an isolated-sphere drag law, turbulent or high-Reynolds-number accuracy, a SUBOFF validation, or production deployment.

## Follow-up experiments

- controls.py records matched D40 budgets using geometry-only ranking or one nested random ordering. These controls were added after the large-budget D40 result was observed. They do not estimate population-level success probabilities.
- factorial.py separates a wall-only change, mesh-only change and the joint intervention. The same upstream pilot also supplies a 1600-step alternative. A downstream split from that longer horizon has a different cost and must be reported separately.
- resume.cpp and resume.py reuse the early pilot directly at step 12000, after the ramp. Copy each fine state to the split, then average the four populations of each 2×2 group by direction in the remainder. Report nine weighted remap defects followed by the twelve interface diagnostics. The mesh-only route retains the linear wall and the joint route changes the selected links at the switch. Each first-run timing includes pilot generation, reverse, remap and continuation. After switching only at 30 D/U, neither of the two reporting windows contains pilot samples. This one-time change in mesh and wall history is a separate method from restarting the entire flow with a frozen policy.
