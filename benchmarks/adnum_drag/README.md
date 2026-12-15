# R21–R25 · goal-oriented drag diagnostics

This standalone TensorLBM benchmark extends [R20](../adnum_r20_cylinder). It owns the D2Q9 solvers, discrete adjoints, local controls and tests. [TensorPapers PR 1335](https://github.com/cxs503/TensorPapers/pull/1335) carries the measurements and reconstruction scripts. The defaults, public package and validation matrix of TensorLBM are unchanged.

## Running the study

Linux x86-64, recent g++ with C++17 and OpenMP SIMD support, Python 3.12, CPU PyTorch and NumPy. Each solver uses a single thread. Use a new destination with space for binary checkpoints and full CSV histories. Full runs involve multiple long grid refinements and deliberate stability failures. This is not a CI smoke test.

```sh
cd benchmarks/adnum_drag
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B test_drag.py -v
python -B campaign.py /tmp/drag-replay
```

For just the uniform physical test at D40 with the constant reference density formulation, build and run as follows. The same arguments apply to D50 with both 40s replaced by 50. Changing resolution changes lattice viscosity to keep Re fixed at 100.

```sh
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd -Wall -Wextra -DCONSTANT_DENSITY uniform.cpp -o /tmp/drag-constant
/tmp/drag-constant 40 .025 150 40 30 1 quadproject > /tmp/inc40.csv
```

Uniform arguments are diameter in cells, bulk lattice speed, duration in D/U, sample stride, inlet rise time, outlet switch (0 for fixed pressure or 1 for plane impedance), then optionally a collision and wall mode or a checkpoint step and file. Patches take the same first six arguments followed by a split location in diameters and optional transfer treatment. Only configurations registered in campaign.py are tested. Do not mix checkpoint formats. The developed-state Python and C++ replays expect a raw little-endian FP64 snapshot with nine contiguous planes, shape 9 × 82 × 441, x fastest, at step 40000 or 42000 of the D20 matched run.

## Model and physical tests

Use the DFG 2D-2 geometry in [the reference register](../verified/cylinder/re100_dfg/REFERENCE.md). The channel is 22D × 4.1D. The cylinder center is (2D, 2D), measured from the inlet and lower wall. The upper and lower walls use halfway bounce-back. Inflow is parabolic with the R20 half-cosine rise and a short antisymmetric seed. The outlet reconstructs normal momentum with zero transverse velocity. Momentum exchange uses the pre-stream outgoing population and the returned population for each cut link. For the reported peaks always take the maximum raw positive drag and lift, with reference density one, and normalize by 0.5 U²D. No density rescaling of reported forces. Use the final 40 D/U and report the preceding equal window independently. Interpolate positive lift crossings, with a spectrum cross-check. Report an incomplete trajectory if the original force or probe guard returns 3. A single probe cannot exclude all local failures.

The even relaxation time is 0.5 + 3UD/100. Default TRT sets the product of even and odd offsets from one half to 3/16. The project option resets the odd part to equilibrium on collision. BGK uses equal rates. The optional constant-density equilibrium uses density only in the zeroth term and reference density one in the velocity terms. Its macroscopic velocity is momentum divided by one. Boundary momentum and the plane impedance relation use the same convention. This remains a time-marching lattice model with pressure waves.

For q the fluid-to-wall fraction, set h=2q. The linear update for h<1 weights the local and upstream outgoing populations by h and 1−h. Otherwise it combines the local outgoing and opposite populations with weights 1/h and 1−1/h. In the quadratic option, for h<1 interpolate three outgoing values at 0, −1 and −2 links from the fluid node with weights h(h+1)/2, 1−h², h(h−1)/2. For h≥1 combine the local outgoing, local opposite and upstream opposite with weights 2/[h(h+1)], 2(h−1)/h, −(h−1)/(h+1). These stencils are specific to this well-separated circle. They are not a general near-contact wall model.

## R21 and R23

In the unmodified R20 long-rise D20 case, advance to 100 D/U and hold that incoming state fixed. Replay 1600 more steps. The objective averages the final 80 drag samples at stride 10. Reverse the discrete PyTorch map in blocks of 16 steps, saving only block starts across blocks. Include both the direct force term and changes propagated to subsequent states. The reverse seed at the end of a block is the cotangent returned from the next block. At each block start contract the nine sensitivities with 3wᵢcᵢₓ for a unit x-momentum impulse. Keep signed maps and accumulated absolute leverage separately.

An interpolation change does not differentiate the binary solid mask. For a radial perturbation at fixed link identity the derivative is R divided by the dot product of the cut-point radius vector with the lattice velocity pointing into the cylinder. This is negative. At q=1/2 the code uses the right branch for dJ/dq and an additional zero-valued differentiable input for the left slope. A positive radius increment takes the left q derivative. The signs for random directions are selected independently by link. A topology change invalidates this local derivative. These derivatives fix reference length, inlet, viscosity and initial state.

link_defect.py also differentiates a local interpolation blend B = L + α(Q−L) at α=0. This gives an operator perturbation in units of the objective. Rank its absolute components, freeze 48 links and compare nonlinear C++ replays, including a later time window. The quadratic trajectory is a discrete counterfactual. Proximity to it does not prove reduced physical error.

## R22

Let A be the section mean of the known boundary combination ρ + jₓ. The plane impedance approximation enforces mean uₓ − u_target = cₛ(ρ − 1). Thus ρ = (A+cₛ)/(1+u_target+cₛ), or 1+(A−1−u_target)/(1+cₛ) for constant reference density. This only treats the plane mode. The pulse experiment starts from the same checkpoint for both boundary types and differences positive and negative Gaussian pulses. At 18D use (δρ ± δuₓ/cₛ)/2 as approximate characteristics. No volumetric force or trajectory filtering is used to compute the physical peaks.

## R24

Compute a local defect by replacing each 2 × 2 tile of postcollision populations by its componentwise average, subtracting the original and contracting with the state adjoint. Ignore solid output nodes and unpaired edges. Sum absolute cell contributions over block starts. This is a coarsening indicator, not a rigorous estimator of the actual coarse-grid error. A fine prefix carries the cylinder. The complementary downstream grid has half the cells per diameter and takes one step for two fine steps. Ghost reconstruction transfers density, momentum and rescaled even nonequilibrium stress with tangential interpolation and midpoint-in-time fine ghosts. The clip [4,19] leaves at least three coarse diameters. Record flux mismatch at the coincident plane. There is no exact reflux correction.

The untreated and several modified interfaces can become unstable. The damp option applies conservative pairwise population exchanges near the transfer and outlet, plus a transverse fourth difference on the coarse field every other coarse step. The filter changes the local discrete equations. It is never used to process force data. Test numerical fidelity against the uniform D20 route separately from physical accuracy. A selected layout does not recover its pilot and reverse cost automatically.

Only smooth, confined laminar flow was studied. No production drag validation, turbulent-flow calibration, moving mask derivative or external hardware replication is claimed.
