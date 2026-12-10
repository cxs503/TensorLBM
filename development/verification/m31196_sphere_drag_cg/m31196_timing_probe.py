#!/usr/bin/env python3
"""Local timing probe: BFL sphere Re=100 D=16, big domain, 4 threads (short test)."""
import os, time
os.environ["OMP_NUM_THREADS"] = "4"
import torch
torch.set_num_threads(4)

from tensorlbm.general_sim import (
    CollisionModel, ForceMethod, GeneralSimConfig, GeneralSimEngine,
    GeometryConfig, GeometrySource, LatticeModel, OutputConfig, OutputFormat,
    PhysicsConfig, SolverConfig, WallTreatment,
)

D = 16
steps = 100
ulb = 0.05
tau = 3.0 * ulb * D / 100.0 + 0.5

cfg = GeneralSimConfig(
    name="tiny_re100_d16",
    geometry=GeometryConfig(source=GeometrySource.PARAMETRIC_SPHERE,
                            sphere_radius=0.5, sphere_center=(0.0, 0.0, 0.0)),
    physics=PhysicsConfig(density=1000.0, viscosity=1.0e-6,
                          inlet_velocity=1.0e-4, reference_length=1.0),
    solver=SolverConfig(lattice=LatticeModel.D3Q19, collision=CollisionModel.MRT,
                        resolution=D, domain_padding=(3.0, 4.0, 3.0, 3.0, 3.0, 3.0),
                        max_steps=steps, snapshot_interval=10**9,
                        force_sample_interval=10, device="cpu",
                        wall_treatment=WallTreatment.BOUNCE_BACK,
                        mass_correction=True, mass_correction_interval=200,
                        force_method=ForceMethod.MOMENTUM_EXCHANGE,
                        mem_variant="wet_node"),
    output=OutputConfig(directory="/tmp/tiny_out", formats=[]),
)
eng = GeneralSimEngine(cfg)
t0 = time.time()
setup = eng.setup()
print("setup:", {k:setup[k] for k in ("Re", "tau", "u_lb", "nu_lb", "Ma", "domain_lu", "total_cells")},
      "in", round(time.time() - t0, 1), "s", flush=True)
t1 = time.time()
out = eng.run(steps=steps)
t2 = time.time()
print(f"run {steps} steps in {t2-t1:.1f}s = {(t2-t1)/steps*1000:.1f} ms/step", flush=True)
