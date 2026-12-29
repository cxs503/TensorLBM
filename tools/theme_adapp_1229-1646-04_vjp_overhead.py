#!/usr/bin/env python3
"""VJP Overhead Benchmark for TensorLBM AD.

Measures overhead for 3 scopes:
1. Forward (no_grad)
2. Backward (checkpointed, segment=1)
3. Checkpointed Backward (segment>1)

Compares disk vs. RAM checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from tensorlbm.diff3d import (
    abc_initial,
    checkpointed_gradient,
    full_bptt_gradient,
    kinetic_energy,
    step3d,
    constants,
)
from tensorlbm.diff3d_opt import checkpointed_gradient_mem


def measure_forward(f0, tau, steps, c, w, reps=10):
    """Measure forward pass overhead."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            f = f0.clone()
            for _ in range(steps):
                f = step3d(f, tau, c, w)
        times.append(time.perf_counter() - t0)
    return {"mean": sum(times) / len(times), "min": min(times), "max": max(times)}


def measure_backward_disk(f0, tau, steps, c, w, segment=1, reps=10):
    """Measure backward pass overhead (disk checkpoints)."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = checkpointed_gradient(f0, tau, steps, loss_fn=kinetic_energy, segment=segment)
        times.append(time.perf_counter() - t0)
    return {"mean": sum(times) / len(times), "min": min(times), "max": max(times)}


def measure_backward_mem(f0, tau, steps, c, w, segment=1, reps=10):
    """Measure backward pass overhead (RAM checkpoints)."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = checkpointed_gradient_mem(f0, tau, steps, loss_fn=kinetic_energy, segment=segment)
        times.append(time.perf_counter() - t0)
    return {"mean": sum(times) / len(times), "min": min(times), "max": max(times)}


def main():
    device = "cpu"
    dtype = torch.float64
    n = 16  # Small grid for container testing
    tau = 0.8
    steps = 32
    segment = 4

    f0 = abc_initial(n, amp=0.05, dtype=dtype, device=device)
    c, w = constants(device=device, dtype=dtype)

    print("Measuring Forward...", flush=True)
    fwd_res = measure_forward(f0, tau, steps, c, w, reps=5)
    print(f"Forward: {json.dumps(fwd_res)}", flush=True)

    print("Measuring Backward (disk, segment=1)...", flush=True)
    bwd_disk_seg1_res = measure_backward_disk(f0, tau, steps, c, w, segment=1, reps=5)
    print(f"Backward (disk, seg=1): {json.dumps(bwd_disk_seg1_res)}", flush=True)

    print("Measuring Backward (RAM, segment=1)...", flush=True)
    bwd_mem_seg1_res = measure_backward_mem(f0, tau, steps, c, w, segment=1, reps=5)
    print(f"Backward (RAM, seg=1): {json.dumps(bwd_mem_seg1_res)}", flush=True)

    print("Measuring Backward (disk, segment=4)...", flush=True)
    bwd_disk_seg4_res = measure_backward_disk(f0, tau, steps, c, w, segment=4, reps=5)
    print(f"Backward (disk, seg=4): {json.dumps(bwd_disk_seg4_res)}", flush=True)

    print("Measuring Backward (RAM, segment=4)...", flush=True)
    bwd_mem_seg4_res = measure_backward_mem(f0, tau, steps, c, w, segment=4, reps=5)
    print(f"Backward (RAM, seg=4): {json.dumps(bwd_mem_seg4_res)}", flush=True)

    result = {
        "task": "vjp_overhead_benchmark",
        "n": n,
        "tau": tau,
        "steps": steps,
        "segment": segment,
        "forward": fwd_res,
        "backward_disk_seg1": bwd_disk_seg1_res,
        "backward_mem_seg1": bwd_mem_seg1_res,
        "backward_disk_seg4": bwd_disk_seg4_res,
        "backward_mem_seg4": bwd_mem_seg4_res,
    }
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
