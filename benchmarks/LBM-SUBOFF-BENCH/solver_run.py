#!/usr/bin/env python3
"""SUBOFF S0 (bare hull, AFF-1 / configuration 1) resistance benchmark - solver driver.

Executed on the compute node.  Reads every parameter from
``benchmarks/LBM-SUBOFF-BENCH/case.json`` (the pre-declared case) and from
in-repo reference files (zero hand-copy), runs the TensorLBM wall-model LES
runner for one anchor and writes a machine artifact.

Usage:
    PYTHONPATH=src python benchmarks/LBM-SUBOFF-BENCH/solver_run.py \
        --run-id S0-A1 --anchor A1 --grid G1 --out benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import platform
import socket
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def _load_json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


def anchor_speed_mps(case: dict, anchor_id: str) -> tuple[float, float, str]:
    """Anchor speed (m/s), measured resistance (N) and its provenance.

    Read from the in-repo dimensional Table 14 registry (configuration 1 rows).
    """
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    spec = next(a for a in case["anchors"] if a["id"] == anchor_id)
    points = get_tow_tank_resistance_points("bare_hull")
    hit = [p for p in points if abs(p.speed_knots - float(spec["speed_kn"])) < 1e-9]
    if not hit:
        raise SystemExit(f"anchor {anchor_id} speed {spec['speed_kn']} kn not in Table 14 registry")
    p = hit[0]
    return float(p.speed_mps), float(p.resistance_n), str(p.source_citation)


def extract_field_slice(path: str) -> dict:
    """Mid-plane streamwise velocity + solid mask from a runner field dump.

    The runner stores ``u = stack((ux, uy, uz))`` with the tensor layout
    ``(nz, ny, nx)``; the span-wise mid plane is therefore ``u[0][nz//2]``.
    """
    import torch as _torch
    import numpy as _np

    try:
        blob = _torch.load(path, map_location="cpu", weights_only=False)
        u = blob["u"] if isinstance(blob, dict) and "u" in blob else blob
        solid = blob.get("solid") if isinstance(blob, dict) else None
        arr = _np.asarray(u[0])
        if arr.ndim == 3:  # (nz, ny, nx) -> span-wise mid plane
            arr = arr[arr.shape[0] // 2, :, :]
        out = {
            "u_x_midplane": [[round(float(v), 8) for v in row] for row in arr],
            "shape": list(arr.shape),
            "source": str(path),
        }
        if solid is not None:
            sarr = _np.asarray(solid)
            if sarr.ndim == 3:
                sarr = sarr[sarr.shape[0] // 2, :, :]
            out["solid_midplane"] = [[int(v) for v in row] for row in sarr]
        return out
    except Exception as exc:  # pragma: no cover - diagnostics only
        return {"error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument(
        "--shard", type=int, default=None, help="1-based shard index into case.json shard_plan"
    )
    ap.add_argument("--nshards", type=int, default=None)
    ap.add_argument("--anchor", default=None)
    ap.add_argument("--grid", default="G1")
    ap.add_argument("--resolved-reynolds", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--dump-fields", action="store_true")
    ap.add_argument(
        "--checkpoint-path", default=None, help="checkpoint file (enables chunked runs)"
    )
    ap.add_argument("--checkpoint-interval", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--window-start",
        type=int,
        default=None,
        help="global post-warmup window start (steps); recorded for the analysis, "
        "independent of the chunk-local --warmup used by the runner",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    case = _load_json("benchmarks/LBM-SUBOFF-BENCH/case.json")
    cfg_case = case["solver_config"]

    # ---- shard dispatch: run id -> (anchor, grid, variant overrides) -------
    if args.shard:
        plan = case["shard_plan"]
        if not 1 <= args.shard <= len(plan):
            raise SystemExit(f"shard {args.shard} outside plan of {len(plan)}")
        args.run_id = plan[args.shard - 1]
    if not args.run_id:
        raise SystemExit("--run-id or --shard is required")

    spec = None
    for grp in ("primary", "diagnostics"):
        for r_ in case["runs"][grp]:
            if r_["id"] == args.run_id:
                spec = r_
    if spec is None:
        raise SystemExit(f"run id {args.run_id} not declared in case.json")
    args.anchor = spec["anchor"]
    args.grid = spec["grid"]
    overrides = case.get("run_config_overrides", {}).get(args.run_id, {})
    if "resolved_reynolds" in overrides and args.resolved_reynolds is None:
        args.resolved_reynolds = float(overrides["resolved_reynolds"])
    if "steps" in overrides and args.steps is None:
        args.steps = int(overrides["steps"])
    if "warmup" in overrides and args.warmup is None:
        args.warmup = int(overrides["warmup"])
    grid = case["grids"][args.grid]
    if args.steps is None and grid.get("steps"):
        args.steps = int(grid["steps"])
    if args.warmup is None and grid.get("warmup_steps"):
        args.warmup = int(grid["warmup_steps"])

    # --- anchor kinematics (machine read; no hand-copy) ---
    v_ms, rt_n, citation = anchor_speed_mps(case, args.anchor)
    refs = _load_json("benchmarks/pending/suboff_highre_resistance/refs_lock.json")
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    re_anchor = v_ms * l_max / nu

    threads = int(args.threads if args.threads is not None else cfg_case["threads"])
    torch.set_num_threads(threads)

    steps = int(args.steps if args.steps is not None else cfg_case["steps"])
    warmup = int(args.warmup if args.warmup is not None else cfg_case["warmup_steps"])
    resolved_re = float(
        args.resolved_reynolds
        if args.resolved_reynolds is not None
        else cfg_case["resolved_reynolds"]
    )

    from tensorlbm.suboff_wallmodel_les_runner import (
        SuboffWallModelLesConfig,
        run_suboff_wallmodel_les,
        write_artifact,
    )

    fields_path = None
    if args.dump_fields:
        fields_path = f"/tmp/suboff_fields_{args.run_id}.pt"

    # Per-anchor AFF-1 reference (zero hand-copy): the runner dataclass default
    # ct_reference=0.003667 is the fully appended hull (AFF-8) anchor, so the
    # bare-hull benchmark must pass the Table 14 configuration-1 value derived
    # from the anchor registry with the same formula as run.py (path P1).
    hull_type = case["hull_configuration"]["solver_hull_type"]
    if hull_type.upper() != "BARE_HULL":
        raise SystemExit(
            f"anchor registry is Table 14 configuration 1 (bare hull) but the case "
            f"requests hull_type={hull_type}"
        )
    ct_reference = rt_n / (0.5 * rho * v_ms * v_ms * wsa)
    reference_source = (
        f"{citation} [configuration 1, bare hull; "
        f"C_T = RT_N / (0.5 * rho * V_mps^2 * WSA_m2), WSA = {wsa} m^2]"
    )

    cfg = SuboffWallModelLesConfig(
        nx=int(grid["nx"]),
        ny=int(grid["ny"]),
        nz=int(grid["nz"]),
        hull_length=float(grid["hull_length_lu"]),
        hull_type=hull_type,
        mesh_source=case["hull_configuration"]["solver_mesh_source"],
        ct_reference=ct_reference,
        reference_source=reference_source,
        reynolds=re_anchor,
        resolved_reynolds=resolved_re,
        lattice_speed=float(cfg_case["lattice_speed"]),
        ramp_steps=int(cfg_case["ramp_steps"]),
        wall_law=cfg_case["wall_law"],
        wall_mode=cfg_case["wall_mode"],
        smagorinsky_cs=float(cfg_case["smagorinsky_cs"]),
        positivity_limiter=bool(cfg_case["positivity_limiter"]),
        y_plus_lower_bound=float(cfg_case["y_plus_band"][0]),
        y_plus_upper_bound=float(cfg_case["y_plus_band"][1]),
        sponge_width=int(cfg_case["sponge_width"]),
        sponge_strength=float(cfg_case["sponge_strength"]),
        cv_margin=int(cfg_case["cv_margin"]),
        steps=steps,
        warmup_steps=warmup,
        report_interval=int(cfg_case["report_interval"]),
        wall_diagnostic_interval=int(cfg_case["wall_diagnostic_interval"]),
        checkpoint_interval=int(args.checkpoint_interval),
        checkpoint_path=args.checkpoint_path,
        resume=bool(args.resume),
        final_field_dump_path=fields_path,
        device=str(cfg_case["device"]),
    )
    cfg.validate()

    t0 = time.time()
    artifact = run_suboff_wallmodel_les(cfg)
    wall_s = time.time() - t0

    # --- optional field dump (mid-plane slice) for the report figures ---
    field_slice = None
    if fields_path:
        field_slice = extract_field_slice(fields_path)

    meta = {
        "run_id": args.run_id,
        "anchor": args.anchor,
        "grid": args.grid,
        "hull_configuration": case["hull_configuration"]["code"],
        "hull_type": case["hull_configuration"]["solver_hull_type"],
        "mesh_source": case["hull_configuration"]["solver_mesh_source"],
        "anchor_speed_kn": float(
            next(a for a in case["anchors"] if a["id"] == args.anchor)["speed_kn"]
        ),
        "anchor_speed_mps": v_ms,
        "anchor_RT_N": rt_n,
        "anchor_source_citation": citation,
        "ct_reference": ct_reference,
        "ct_reference_source": reference_source,
        "ct_reference_formula": "RT_N / (0.5 * rho * V_mps^2 * WSA_m2)",
        "ct_reference_registry": "SUBOFF_TOW_TANK_RESISTANCE_TABLE14 configuration 1 (bare hull)",
        "re_anchor": re_anchor,
        "re_anchor_formula": "V_mps * L_max / nu, L_max and nu read from refs_lock.json",
        "L_max_m": l_max,
        "nu_m2_s": nu,
        "rho_kg_m3": rho,
        "wsa_m2": wsa,
        "resolved_reynolds": resolved_re,
        "steps": steps,
        "warmup_steps": warmup,
        "window_start_steps": int(args.window_start) if args.window_start is not None else warmup,
        "threads": threads,
        "grid_shape": [int(grid["nx"]), int(grid["ny"]), int(grid["nz"])],
        "hull_length_lu": float(grid["hull_length_lu"]),
        "wall_clock_s": wall_s,
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": cfg.device,
    }
    # --- accumulate the drag series across resumed chunks ----------------------
    out = pathlib.Path(args.out or f"benchmarks/LBM-SUBOFF-BENCH/solver_runs/{args.run_id}.json")
    chunks = []
    if out.exists():
        try:
            prev = json.loads(out.read_text())
            prev_series = prev.get("ct_time_series") or []
            if prev_series:
                artifact["ct_time_series"] = list(prev_series) + list(artifact["ct_time_series"])
                chunks = list((prev.get("benchmark_meta") or {}).get("chunks") or [])
                chunks.append(
                    {
                        "resumed_from_step": prev["benchmark_meta"].get("resumed_from_step"),
                        "steps": prev["benchmark_meta"].get("steps"),
                        "n_series": len(prev_series),
                    }
                )
        except Exception as exc:
            print(f"WARNING: could not merge previous series: {exc}")
    meta["chunks"] = chunks
    meta["n_series_samples"] = len(artifact["ct_time_series"])
    artifact["benchmark_meta"] = meta
    if field_slice is not None:
        artifact["field_slice"] = field_slice

    out.parent.mkdir(parents=True, exist_ok=True)
    write_artifact(artifact, out)
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "out": str(out),
                "wall_clock_s": wall_s,
                "Ct_cv": artifact["result"]["Ct_cv"],
                "Ct_fric": artifact["result"]["Ct_fric"],
                "finite": artifact["result"]["finite"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
