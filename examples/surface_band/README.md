# Experimental 3-D TRT lattice Boltzmann surface band

A fixed 2:1 join below a fine waterline band. The small-amplitude surface
height is linearised about the mean plane. This is a wave response research
path with a spatially distributed displacement source. It cannot resolve
a watertight hull wall, changing wetted area, breaking, foam or propellers.

## Use

From the checkout with the package installed or `PYTHONPATH=src` set, run

```python
import torch
from tensorlbm.surface_band import surface_response

dx = .25
eta = (.04 * torch.cos(2 * torch.pi * (torch.arange(64) + .5) / 64)).repeat(4, 1)
volume = torch.zeros(12, 4, 64)
frames = surface_response(volume, eta, dx=dx, dt=.0036, steps=200,
                          lower_layers=8, speed=0., sponge=False, save_every=10)
assert frames.shape == (20, 4, 64)
```

Height is in metres with z up. The upper block has 12 layers of 0.25 m
and the lower block 8 layers of 0.50 m. For a uniform control use 28 upper
layers and zero lower layers. For a towed-source test use a smooth fraction
field B in [0,1], fully inside the upper block. The continuity source is
u0 ∂B/∂x where u0 is the signed background flow, ramping to −speed over 4 s.
The source integrates to zero over periodic x. Its width is a modelling
choice. No measured or reference wave elevations enter time stepping.
At z=0 the pressure perturbation is rho0 g eta, and eta_t + u0 eta_x = w.
Two near-surface layers estimate w. Use a symmetric span and a slip floor.
Use a long domain for the optional 8 m relaxation regions at each x end.

The PyTorch implementation uses TensorLBM's D3Q19 velocities, rational
weights and opposite links. The even relaxation is 1/(0.5 + 3 nu dt/dx²)
and the odd relaxation is one. The perturbation populations omit the
constant rest weights. The upper pressure condition uses anti-bounce-back.
The deep level takes one step per two upper steps at constant lattice speed.
A downward packet is the average over four sites and two times. Upward
packets split in the opposite direction. Oblique links require a half-fine-cell
tangential correction since adjacent cell centres are 1.5 fine spacings apart.
A reflected link carries the transverse component at a slip plane.
This only balances the inter-level packets. The open pressure surface and end
sponges do not supply a closed VOF mass budget. Simple interpolation of
the levels in an earlier prototype amplified a 40 mm standing wave to 68 mm
and was rejected. The default 0.04 m²/s is numerical damping, not molecular
water viscosity. A coarse hull trial at 0.01 m²/s tripped the stability guard.
The experiment leaves free_surface_step and its MRT/VOF ledger unchanged.

## Local verification

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_surface_band.py tests/test_free_surface_dispersion.py
```

On base `43355b9` plus this patch, Python 3.12, PyTorch 2.7.1 CPU and
GCC 14.2 on Linux x86-64, 36 tests passed. The C++17 float benchmark in
this directory accepts contiguous arrays through the test harness.
It is compared with the PyTorch implementation on every sample of
160 steps with nonuniform height and displacement, both uniform and
two-level. Maximum absolute height discrepancy was below 6.1e-8 m.
The C++ checks skip when g++ is unavailable.

For 40 mm standing waves, depth 7 m, 10 s and the above two levels,
the 16 and 8 m periods were 3.251495 and 2.304752 s against
3.214358 and 2.263642 s. Peak modal amplitudes during the final
two seconds were about 33.48 and 25.07 mm. Short waves still damp too
quickly. This is a regression test of phase, damping and the grid
interface, with no field validation or GPU measurements. Do not infer
ship-wave accuracy from these periods.
