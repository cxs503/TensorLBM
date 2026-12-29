#!/usr/bin/env python3
"""TP-AMR-SPHERE-RE100-CD — one workload command for the AG-04 nested shell AMR.

Runs (i) the 3-level nested body-fitted shell AMR sphere drag case for 8000
steps, (ii) the segmented checkpoint/resume twin of the same case, (iii) the
withheld-metadata contract probe, then emits ``metrics.json`` with the five
flat spec keys:

  cd_rel_error_vs_schiller_naumann_1.0917
  memory_ratio_vs_uniform_r16
  checkpoint_resume_bit_identical
  conservation_checks_per_interface
  withheld_metadata_refused

Only library public entrances are called (``tensorlbm.amr_shell_workload``,
``tensorlbm.amr_shell_contract``, ``tensorlbm.amr_capability_contract``,
``tensorlbm.amr_checkpoint``); no kernel is reimplemented here.  Each heavy
phase runs in its own subprocess so ``ru_maxrss`` is a clean per-phase peak.

Usage (one command, full run):
    PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/run.py \
        --all --out metrics.json

Smoke / CI (few steps, small grid):
    PYTHONPATH=src python benchmarks/TP-AMR-SPHERE-RE100-CD/run.py \
        --phase a --steps 30 --nx 64 --ny 48 --nz 48 --radius 4
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tensorlbm.amr_capability_contract import require_nested_shell_capability
from tensorlbm.amr_shell_contract import (
    WITHHELD_SHELL_METADATA_NOT_EMITTED,
    WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE,
    ShellAMRConservationLedger,
    ShellAMRRunEvidence,
    ShellAMRWithheldError,
    certify_shell_amr,
    emit_shell_amr_metadata,
    passing_conservation_check_count,
)
from tensorlbm.amr_shell_workload import (
    ShellWorkload,
    ShellWorkloadParams,
    UniformSphereParams,
    run_uniform_sphere,
)

REFERENCE_CD = 1.0917310910948732  # Schiller-Naumann Cd(Re=100), full precision

#: (dest, default) — argparse converts the dash form to the underscore dest.
_PARAM_DEFAULTS = (
    ("nx", 192),
    ("ny", 128),
    ("nz", 128),
    ("radius", 8.0),
    ("steps", 8000),
    ("warmup_steps", 5000),
    ("ramp_steps", 500),
    ("shell_margin", 16),
    ("wake_cells", 45),
    ("l2_margin", 8),
    ("wall_margin", 2),
    ("cv_margin", 5),
    ("sponge_width", 16),
    ("sponge_strength", 0.2),
    ("ghost_interpolation", "trilinear"),
    ("collision", "cumulant"),
    ("lattice", "D3Q19"),
    ("ratio", 2),
    ("ghost", 1),
    ("population_dtype", "float32"),
    ("reflux_rounding", "nearest"),
)


def _peak_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _params_from_args(args: argparse.Namespace) -> ShellWorkloadParams:
    return ShellWorkloadParams(
        nx=args.nx,
        ny=args.ny,
        nz=args.nz,
        radius=args.radius,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        ramp_steps=args.ramp_steps,
        shell_margin=args.shell_margin,
        wake_cells=args.wake_cells,
        l2_margin=args.l2_margin,
        wall_margin=args.wall_margin,
        cv_margin=args.cv_margin,
        sponge_width=args.sponge_width,
        sponge_strength=args.sponge_strength,
        ghost_interpolation=args.ghost_interpolation,
        collision=args.collision,
        lattice=args.lattice,
        ratio=args.ratio,
        ghost=args.ghost,
        population_dtype=args.population_dtype,
        reflux_rounding=args.reflux_rounding,
    )


def run_phase_a(args: argparse.Namespace) -> dict[str, object]:
    """Uninterrupted 8000-step AMR run with per-interface conservation."""
    params = _params_from_args(args)
    device = torch.device(args.device)
    w = ShellWorkload(params, device)
    ledger = ShellAMRConservationLedger(3)
    summary = w.run(
        0,
        params.steps,
        conservation=ledger,
        report_interval=args.report_interval,
    )
    return {
        "phase": "a",
        "cd": summary["cd"],
        "reference_cd": REFERENCE_CD,
        "reference_error_pct": summary["reference_error_pct"],
        "state_hash": summary["state_hash"],
        "n_force_samples": summary["n_force_samples"],
        "force_history": [float(v) for v in w.force_samples],
        "conservation_counts": ledger.counts(),
        "conservation_min_checks": ledger.min_checks_per_interface(),
        "conservation_all_passed": ledger.all_passed(),
        "conservation_max_relative_error": ledger.max_relative_error(),
        "conservation_accuracy_diagnostic": ledger.accuracy_diagnostic(),
        "peak_memory_kib": _peak_kib(),
        "cell_saving_fraction": summary["cell_saving_fraction"],
        "params": params.to_dict(),
    }


def run_phase_b(args: argparse.Namespace, phase_a_evidence: dict[str, object]) -> dict[str, object]:
    """Segmented checkpoint/resume twin; bit-identity vs the uninterrupted run."""
    params = _params_from_args(args)
    device = torch.device(args.device)
    split = params.steps // 2
    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="tp_amr_sphere_"))
    ckpt = workdir / "twin.ckpt"

    # Segment 1: steps 1..split, checkpoint saved at split.
    w1 = ShellWorkload(params, device)
    w1.run(
        0,
        split,
        checkpoint_path=str(ckpt),
        checkpoint_interval=split,
        report_interval=args.report_interval,
    )

    # Segment 2: fresh hierarchy, resume, steps split+1..steps.
    w2 = ShellWorkload(params, device)
    start_step = w2.resume(str(ckpt))
    assert start_step == split
    summary2 = w2.run(
        split,
        params.steps,
        report_interval=args.report_interval,
    )

    ref_hash = phase_a_evidence["state_hash"]
    ref_force = phase_a_evidence["force_history"]
    twin_hash = summary2["state_hash"]
    twin_force = [float(v) for v in w2.force_samples]
    bit_identical = (
        twin_hash == ref_hash
        and len(twin_force) == len(ref_force)
        and all(a == b for a, b in zip(twin_force, ref_force))
        and abs(summary2["cd"] - float(phase_a_evidence["cd"])) == 0.0
    )
    return {
        "phase": "b",
        "bit_identical": bool(bit_identical),
        "twin_state_hash": twin_hash,
        "ref_state_hash": ref_hash,
        "twin_cd": summary2["cd"],
        "ref_cd": float(phase_a_evidence["cd"]),
        "twin_force_len": len(twin_force),
        "ref_force_len": len(ref_force),
        "force_equal_count": sum(1 for a, b in zip(twin_force, ref_force) if a == b),
        "peak_memory_kib": _peak_kib(),
        "checkpoint_path": str(ckpt),
    }


def _probe_ledger() -> ShellAMRConservationLedger:
    """Positive-control ledger: one passing check per interface (all zeros)."""
    ledger = ShellAMRConservationLedger(3)
    for i in range(3):
        ledger.record_from_reflux_ledger(
            i,
            1,
            type(
                "Ledger",
                (),
                {
                    "replacement_mismatch": torch.zeros(19, dtype=torch.float64),
                    "residual": torch.zeros(19, dtype=torch.float64),
                },
            )(),
        )
    return ledger


def run_phase_c() -> dict[str, object]:
    """Withheld-metadata contract probe (fail-closed)."""
    metadata = emit_shell_amr_metadata(
        subcycling="ratio-2 finest substeps",
        ratio=2,
        exchange_scheme="reflux-corrected 2:1 nested block exchange",
        geometry_remesh_provenance="static body-fitted shell plan",
        flux_inventory_ledger="per-interface PopulationRefluxLedger",
        refinement_decision_evidence="L1/L2/L3 shell margins",
    )
    ledger = _probe_ledger()

    def _bundle(
        meta: dict[str, object],
        cons: ShellAMRConservationLedger,
        bit: bool | None,
    ) -> ShellAMRRunEvidence:
        return ShellAMRRunEvidence(
            metadata=meta,
            conservation=cons,
            checkpoint_bit_identical=bit,
            cd=REFERENCE_CD,
            state_hash="probe",
        )

    # (a) full evidence but one coupling-metadata field withheld -> must raise.
    withheld_meta = dict(metadata)
    withheld_meta["flux_inventory_ledger"] = None
    refused_a = False
    try:
        certify_shell_amr(_bundle(withheld_meta, ledger, True))
    except ShellAMRWithheldError as exc:
        refused_a = exc.code == WITHHELD_SHELL_METADATA_NOT_EMITTED

    # (b) full metadata but interface 1 with zero conservation checks -> must raise.
    empty_ledger = ShellAMRConservationLedger(3)
    refused_b = False
    try:
        certify_shell_amr(_bundle(metadata, empty_ledger, True))
    except ShellAMRWithheldError as exc:
        refused_b = exc.code == WITHHELD_SHELL_NO_INTERFACE_CONSERVATION_EVIDENCE

    # (c) positive control: full runtime evidence -> must certify.
    certified = False
    try:
        cert = certify_shell_amr(_bundle(metadata, ledger, True))
        certified = cert.status == "CERTIFIED"
    except ShellAMRWithheldError:
        certified = False

    # Also exercise the capability-contract delegation (fail-closed).
    delegated_refused = False
    try:
        require_nested_shell_capability(_bundle(withheld_meta, ledger, True))
    except ShellAMRWithheldError:
        delegated_refused = True

    return {
        "phase": "c",
        "withheld_metadata_refused": bool(refused_a and refused_b and certified),
        "refused_a": refused_a,
        "refused_b": refused_b,
        "certified": certified,
        "delegated_refused": delegated_refused,
    }


def run_phase_uniform(
    args: argparse.Namespace | None = None,
) -> dict[str, object]:
    """Uniform R16 (320x224x224) reference run — memory-ratio denominator."""
    params = UniformSphereParams(
        steps=(args.uniform_steps if args is not None else 300),
        population_dtype=(args.population_dtype if args is not None else "float32"),
    )
    device = torch.device("cpu")
    result = run_uniform_sphere(params, device, report_interval=0)
    return {
        "phase": "uniform",
        "peak_memory_kib": result["peak_memory_kib"],
        "mid_run_peak_memory_kib": result["mid_run_peak_memory_kib"],
        "steps": result["steps"],
        "tau": result["tau"],
        "wall_time_s": result["wall_time_s"],
        "params": params.to_dict(),
    }


def _emit_metrics(phases: dict[str, dict[str, object]]) -> dict[str, object]:
    a = phases["a"]
    b = phases["b"]
    c = phases["c"]
    u = phases["uniform"]
    cd_err = abs(float(a["cd"]) - REFERENCE_CD) / REFERENCE_CD
    mem_ratio = float(a["peak_memory_kib"]) / float(u["peak_memory_kib"])
    return {
        "cd_rel_error_vs_schiller_naumann_1.0917": cd_err,
        "memory_ratio_vs_uniform_r16": mem_ratio,
        "checkpoint_resume_bit_identical": 1.0 if b["bit_identical"] else 0.0,
        "conservation_checks_per_interface": float(
            passing_conservation_check_count(
                a.get("conservation_counts"),
                a.get("conservation_all_passed"),
                a.get("conservation_max_relative_error"),
            )
        ),
        "withheld_metadata_refused": 1.0 if c["withheld_metadata_refused"] else 0.0,
        "_evidence": {
            "phase_a": a,
            "phase_b": b,
            "phase_c": c,
            "phase_uniform": u,
        },
    }


def _run_subprocess(phase: str, args: argparse.Namespace) -> dict[str, object]:
    """Run one phase in a fresh subprocess (clean ru_maxrss) and parse JSON."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--phase",
        phase,
        "--out",
        "-",
    ]
    for dest, _default in _PARAM_DEFAULTS:
        value = getattr(args, dest, None)
        if value is not None:
            cmd += [f"--{dest.replace('_', '-')}", str(value)]
    for dest in ("device", "workdir", "report_interval", "uniform_steps"):
        value = getattr(args, dest, None)
        if value is not None:
            cmd += [f"--{dest.replace('_', '-')}", str(value)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=7200,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"phase {phase} subprocess failed (rc={proc.returncode}): {proc.stderr[-2000:]}",
        )
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["a", "b", "c", "uniform", "all"], default="all")
    parser.add_argument("--all", action="store_true", help="run all phases (alias for --phase all)")
    parser.add_argument("--out", default="metrics.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--report-interval", type=int, default=0)
    parser.add_argument("--uniform-steps", type=int, default=300)
    for dest, default in _PARAM_DEFAULTS:
        parser.add_argument(
            f"--{dest.replace('_', '-')}",
            type=type(default),
            default=default,
            dest=dest,
        )
    args = parser.parse_args()
    if getattr(args, "all", False):
        args.phase = "all"

    if args.phase == "all":
        workdir = Path(args.workdir or tempfile.mkdtemp(prefix="tp_amr_sphere_"))
        workdir.mkdir(parents=True, exist_ok=True)
        # Phase A first (its evidence feeds the twin comparison).
        phase_a = _run_subprocess("a", args)
        (workdir / "phase_a_evidence.json").write_text(json.dumps(phase_a))
        b_args = argparse.Namespace(**{**vars(args), "workdir": str(workdir)})
        phases = {
            "a": phase_a,
            "b": _run_subprocess("b", b_args),
            "c": _run_subprocess("c", args),
            "uniform": _run_subprocess("uniform", args),
        }
        metrics = _emit_metrics(phases)
        out = Path(args.out)
        out.write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))
        return

    if args.phase == "a":
        result = run_phase_a(args)
    elif args.phase == "b":
        # Phase B needs Phase A's evidence; read it from the workdir.
        workdir = Path(args.workdir or ".")
        a_path = workdir / "phase_a_evidence.json"
        if not a_path.exists():
            raise FileNotFoundError(
                "phase b requires phase a evidence at "
                f"{a_path} (run --phase a --workdir {workdir} first)",
            )
        phase_a = json.loads(a_path.read_text())
        result = run_phase_b(args, phase_a)
    elif args.phase == "c":
        result = run_phase_c()
    else:  # uniform
        result = run_phase_uniform(args)

    if args.out == "-":
        print(json.dumps(result, indent=2))
    else:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
