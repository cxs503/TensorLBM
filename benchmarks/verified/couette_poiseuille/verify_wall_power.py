"""Check steady mechanical power using wall momentum exchange and fluid gradients."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run


def measure(height):
    speed = 0.02
    viscosity = 0.1
    acceleration = -6*viscosity*speed/height**2
    steps = 20*height**2
    remaining = steps
    exchange = []
    bounce = run.apply_bounce_back

    def record_last_reflection(f, rho, u_wall, device):
        nonlocal remaining
        bounce(f, rho, u_wall, device)
        remaining -= 1
        if remaining == 0:
            for i in run._Y_UP:
                j = run.OPPOSITE[i]
                # Total x momentum returned to fluid minus incident x momentum.
                change = run.C[j, 0]*f[j, -1, :] - run.C[i, 0]*f[i, -2, :]
                exchange.append(float(change.mean()))

    stream = run.stream
    physical_profile = []

    def capture_final_profile(f):
        streamed = stream(f)
        if remaining == 0:
            rho, ux, _ = run.macroscopic(streamed)
            physical_profile.extend((ux + acceleration/(2*rho))[1:-1].mean(dim=1).tolist())
        return streamed

    with patch.object(run, "apply_bounce_back", record_last_reflection), patch.object(
        run, "stream", capture_final_profile
    ):
        result = run.run_case(ny=height+2, u_wall=speed, accel=acceleration,
                              steps=steps, checkpoint=height**2, dtype="float64")
    velocity = np.array(physical_profile)
    # Lattice force density is g at unit reference density; power scale nu U²/H.
    scale = viscosity*speed**2/height
    wall = sum(exchange)*speed/scale
    body = acceleration*velocity.sum()/scale
    gradient = np.gradient(velocity, edge_order=2)
    dissipation = viscosity*float(gradient @ gradient)/scale
    error = abs(wall+body-dissipation)/4
    passed = result["all_ok"] and max(abs(wall/4-1), abs(dissipation/4-1), error) < .005
    return dict(height=height, wall=wall, body=body, dissipation=dissipation,
                relative_closure_error=error, relative_gate=.005, passed=passed,
                top_population_exchange=exchange, physical_profile=velocity.tolist(),
                raw_profile=result["profile"]["u_num"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [measure(height) for height in (16, 32)]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    raise SystemExit(0 if all(row["passed"] for row in rows) else 1)
