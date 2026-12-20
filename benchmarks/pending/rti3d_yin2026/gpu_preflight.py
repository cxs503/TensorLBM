"""Execute a fail-closed CUDA preflight and compare deterministic CPU receipts."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CPU = HERE / "evidence" / "p1"

CASES = {
    "flat": ["--case", "flat", "--steps", "300"],
    "stable": ["--case", "stable", "--steps", "300"],
    "linear100": ["--case", "linear", "--re", "100"],
    "linear500g0": ["--case", "linear", "--re", "500", "--gravity-factor", "0"],
    "linear5000dsm": ["--case", "linear", "--re", "5000", "--dsm"],
    "mrt5000_b.05": [
        "--case",
        "linear",
        "--re",
        "5000",
        "--dsm",
        "--collision",
        "mrt",
        "--mrt-blend",
        ".05",
    ],
}
for radius in (6, 8, 10):
    CASES[f"drop{radius}"] = [
        "--case",
        "droplet",
        "--steps",
        "300",
        "--re",
        "12.8",
        "--weber",
        "25.6",
        "--droplet-radius",
        str(radius),
        "--droplet-grid",
        str(2 * radius + 12),
    ]


def compare(reference, actual, dtype):
    issues = []
    if actual["health_pass"] is not True:
        issues.append("health gate")
    if reference["actual_steps"] != actual["actual_steps"]:
        issues.append("step mismatch")
    # CPU/GPU deterministic FP64 tolerance or explicit FP32 screening tolerance.
    if abs(actual["max_ma"] - reference["max_ma"]) > (1e-6 if dtype == "fp64" else 2e-4):
        issues.append("max Mach mismatch")
    for key in ("mode_amplitude", "mixing_width_over_w", "sigma_relative_error"):
        if key in reference["final"]:
            ref = reference["final"][key]
            val = actual["final"][key]
            tol = (1e-5 if dtype == "fp64" else 0.01) * max(abs(ref), 0.1)
            if abs(val - ref) > tol:
                issues.append(f"{key} mismatch")
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dtype", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--device", default="cuda:0")
    a = parser.parse_args()
    if not a.device.startswith("cuda"):
        parser.error("CUDA required; CPU execution is not GPU evidence")
    a.out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "dtype": a.dtype,
        "device": a.device,
        "runs": {},
        "preflight_pass": False,
        "scientific_verified": False,
    }
    for name, opts in CASES.items():
        out = a.out / name
        cmd = [
            sys.executable,
            str(HERE / "run_cac.py"),
            "--device",
            a.device,
            "--dtype",
            a.dtype,
            "--nl",
            "8",
            "--tile-z",
            "8",
            "--steps",
            "600",
            "--every",
            "30"
            if name != "linear5000dsm" and name != "linear100" and name != "linear500g0"
            else "60",
            "--field-every",
            "300",
            "--volume-stride",
            "1",
            "--out",
            str(out),
            *opts,
        ]
        # Match CPU sampling times, not merely the final state.
        reference = json.loads((CPU / name / "result.json").read_text())
        every = reference["requested_steps"] // (reference["samples"] - 1)
        cmd[cmd.index("--every") + 1] = str(every)
        with (a.out / f"{name}.log").open("w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        actual = out / "result.json"
        result = json.loads(actual.read_text()) if actual.exists() else None
        issues = (
            compare(reference, result, a.dtype)
            if result and result.get("health_pass")
            else ["runner failed or health gate"]
        )
        if rc:
            issues.append(f"exit {rc}")
        receipt["runs"][name] = {"command": cmd, "issues": issues, "result": result}
        (a.out / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if issues:
            print(name, issues, file=sys.stderr)
            return 2
    receipt["preflight_pass"] = True
    (a.out / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
