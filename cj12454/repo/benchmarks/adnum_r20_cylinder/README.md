# ADNUM R20 · viscous cylinder control

This standalone TensorLBM CPU benchmark tests a physical observation and its sensitivity. It leaves the existing PyTorch MRT ladder intact. This is a separate implementation of D2Q9 with two relaxation times and interpolated curved links. It does not implement discontinuous Galerkin or the TensorDG mesh policy.

## Problem and observables

Use the [DFG 2D-2 periodic problem](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html) and compare with the historic [TensorLBM reference register](../verified/cylinder/re100_dfg/REFERENCE.md) and the [published OpenLB comparison](https://dimensionlab.org/validation/reference/openlb-schafer-turek-2d2-d80). The channel extends 22 diameters horizontally and 4.1 vertically. In physical diameter units the center is (2,2). Walls lie half a cell outside the first and last rows. The inlet and outlet are nodes. For D links per diameter the mesh has 22D+1 by 4.1D nodes.

The parabolic profile uses nominal bulk velocity 0.05 and is ramped from rest with a half-cosine. A 2.5 percent antisymmetric factor is active for the first ten convective units. The pressure outlet enforces unit density with zero transverse velocity. These lattice closures approximate the continuum boundary conditions. Cylinder intersections are computed from line-circle roots. For wall fraction r below one half, the reflected population interpolates between the outgoing population at the fluid node and that one lattice site upstream. Otherwise the two opposite postcollision populations at the fluid node are blended with weight 1/(2r) for the outgoing value. Link momentum exchange sums incoming and outgoing scalar populations times the lattice direction. Forces are normalized by half the product of reference density, bulk speed squared and diameter.

The even relaxation time is 0.5 + 3UD/Re. The two relaxation offsets have product 3/16. A nonfinite force or probe density outside (0.7,1.3) triggers exit 3. Keep the incomplete CSV for diagnosis. The diagnostic guard is not a proof of stability or mass balance.

Over 110 convective units sample every 0.025 D/U. Assess the last 40 units and retain the preceding 40 for drift. Compute positive-going crossing periods by interpolation and cross-check the lift spectrum with a Hann window and zero padding. Report **maxima** of raw drag and lift, separate from mean drag, rms or half excursions. Historical comparison bands are 3.22–3.24, 0.99–1.01 and 0.295–0.305 respectively. Missing one band is a miss. Finite-window peaks and the pressure outlet remain sensitive to acoustic transients. Do not normalize them into range.

## Differentiation

Compiling with RE_TANGENT propagates a unit dual derivative from Re through both relaxation rates, all streaming, collision, boundary updates, and link forces. The geometry, time horizon, U and sample sequence are fixed. The long-ramp D20 runs output every 50 lattice steps. Compare the last 320 samples of mean drag and lift RMS to separate complete simulations at Re 99.99 and 100.01. This differentiates smooth statistics. Neither the raw maximum nor the period estimator is used in the derivative claim. No long-time derivative convergence claim is made.

## Commands

Run in this directory with Python, NumPy and a C++17 compiler. Do not reuse output folders.

```sh
python -B test_channel.py
out=$(mktemp -d)
python run.py "$out/cylinder"
python run.py "$out/ramp" --rise 30 --levels 10 20
python tangent.py "$out/tangent"
python observables.py "$out"
```

The supplementary ramp followed a failed D10 trajectory and oscillations in the original drag peaks. Both runs preserve the original horizon and reference intervals. An initial experimental build with a SIMD directive failed before collecting samples. The shipped source does not use that directive. The unit tests compare the primal and differentiated executables, check derivatives on a short interval, validate the period extractor and reject invalid input. The R20 evidence in TensorPapers contains raw records including incomplete levels.
