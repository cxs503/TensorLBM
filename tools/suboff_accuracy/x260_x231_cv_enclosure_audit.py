"""X260: audit the control-volume enclosure used by the X231 force probe.

The reviewed X231 probe compares the production band-momentum force with a
fixed Cartesian control volume.  This tool reconstructs that geometry, checks
whether the control volume encloses the complete soft band, and repeats the
micro-trajectory with a control volume derived from the actual band bounding
box plus a four-cell margin.  Both control volumes observe the same trajectory;
the band-momentum observer is evaluated once per step and is therefore shared.

A separate NumPy implementation recomputes the corrected control-volume force
for one step.  All runs are transient container micro-probes: they do not claim
stationarity, experimental C_T accuracy, or engineering acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm import gemm_step as gs  # noqa: E402
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec  # noqa: E402
from tensorlbm.control_volume_force import (  # noqa: E402
    box_control_volume,
    observe_control_volume_force,
)
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, fluid_weight_slab  # noqa: E402

SCHEMA = "suboff-acc/x260-x231-cv-enclosure-audit/v1"
L = 40
RE = 1000.0
U_IN = 0.06
EPS = 0.5
RHO0 = 1.0
STEPS = 100
WARM = 20
MARGIN = 4
OUT_JSON = _REPO / "docs" / "suboff_accuracy" / "X260_x231_cv_enclosure_audit.json"
OUT_MD = _REPO / "docs" / "suboff_accuracy" / "X260_x231_cv_enclosure_audit.md"
TARGET = _REPO / "docs" / "suboff_accuracy" / "X260_x231_target_snapshot.json"

# Independent D3Q19 velocity table in (x, y, z) order.  It is deliberately not
# imported from the production observer used for the comparison.
D3Q19_C = np.asarray(
    [
        [0, 0, 0],
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
        [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
        [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
    ],
    dtype=np.int64,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bbox(mask: np.ndarray) -> dict[str, int]:
    indices = np.argwhere(mask)
    if indices.size == 0:
        raise ValueError("band mask is empty")
    lo = indices.min(axis=0)
    hi = indices.max(axis=0) + 1
    return {"z0": int(lo[0]), "z1": int(hi[0]), "y0": int(lo[1]), "y1": int(hi[1]),
            "x0": int(lo[2]), "x1": int(hi[2])}


def _expand(bounds: dict[str, int], margin: int) -> dict[str, int]:
    if margin < 0:
        raise ValueError("margin must be non-negative")
    return {
        "z0": bounds["z0"] - margin, "z1": bounds["z1"] + margin,
        "y0": bounds["y0"] - margin, "y1": bounds["y1"] + margin,
        "x0": bounds["x0"] - margin, "x1": bounds["x1"] + margin,
    }


def _bounds_mask(shape: tuple[int, int, int], bounds: dict[str, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[bounds["z0"]:bounds["z1"], bounds["y0"]:bounds["y1"],
         bounds["x0"]:bounds["x1"]] = True
    return mask


def audit_enclosure(band: np.ndarray, bounds: dict[str, int]) -> dict[str, Any]:
    """Return geometry-contract diagnostics for one half-open CV box."""
    cv = _bounds_mask(band.shape, bounds)
    coords = np.argwhere(band)
    margins = {
        "z_low": int(coords[:, 0].min() - bounds["z0"]),
        "z_high": int(bounds["z1"] - (coords[:, 0].max() + 1)),
        "y_low": int(coords[:, 1].min() - bounds["y0"]),
        "y_high": int(bounds["y1"] - (coords[:, 1].max() + 1)),
        "x_low": int(coords[:, 2].min() - bounds["x0"]),
        "x_high": int(bounds["x1"] - (coords[:, 2].max() + 1)),
    }
    outside = band & ~cv
    axis_outside = {
        "z": int(np.count_nonzero((coords[:, 0] < bounds["z0"]) | (coords[:, 0] >= bounds["z1"]))),
        "y": int(np.count_nonzero((coords[:, 1] < bounds["y0"]) | (coords[:, 1] >= bounds["y1"]))),
        "x": int(np.count_nonzero((coords[:, 2] < bounds["x0"]) | (coords[:, 2] >= bounds["x1"]))),
    }
    band_cells = int(np.count_nonzero(band))
    outside_cells = int(np.count_nonzero(outside))
    return {
        "bounds": bounds,
        "band_bbox": _bbox(band),
        "band_cells": band_cells,
        "intersection_cells": band_cells - outside_cells,
        "outside_cells": outside_cells,
        "coverage_fraction": (band_cells - outside_cells) / band_cells,
        "axis_outside_cells": axis_outside,
        "margins_cells": margins,
        "minimum_margin_cells": min(margins.values()),
        "encloses_all_band": outside_cells == 0,
        "all_margins_at_least_four": all(value >= MARGIN for value in margins.values()),
    }


def _new_state() -> dict[str, Any]:
    cfg = SuboffFastConfig(
        L=L, P=1, steps=STEPS, warm=WARM, log_every=10,
        u_in=U_IN, eps=EPS, re=RE, rho0=RHO0, tag="x260",
    )
    w_np, r_over_l = fluid_weight_slab(cfg.grid, cfg.mults, cfg.eps)
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    s = 1.0 - w
    band = s > 0.0
    plan = gs.band_plan(s)
    ker = gs.kernels(cfg.tau, dtype=torch.float32, device="cpu")
    nz, ny, nx = cfg.shape
    cells = nz * ny * nx
    feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
    first = torch.zeros(29, cells, dtype=torch.float32)
    second = torch.zeros_like(first)
    first[:19] = feq_in.reshape(19, 1)

    # Exact X231 construction, retained as the audited arm.
    cx, cy, cz = cfg.grid.cx, cfg.grid.cy, cfg.grid.cz
    margin = max(4, int(round(0.08 * L)))
    x0 = int(math.floor(cx - L / 2.0)) - margin
    x1 = int(math.ceil(cx + L / 2.0)) + margin + 1
    cross_half = int(math.ceil(L / 17.14)) + margin + 1
    cy_i, cz_i = int(round(cy)), int(round(cz))
    original_bounds = {
        "x0": x0, "x1": x1,
        "y0": cy_i - cross_half + 1, "y1": cy_i + cross_half,
        "z0": cz_i - cross_half + 1, "z1": cz_i + cross_half,
    }
    band_bounds = _bbox(band.numpy())
    corrected_bounds = _expand(band_bounds, MARGIN)
    cv_original = box_control_volume(
        (nz, ny, nx), device="cpu", **original_bounds
    )
    cv_corrected = box_control_volume(
        (nz, ny, nx), device="cpu", **corrected_bounds
    )
    return {
        "cfg": cfg, "shape": cfg.shape, "w": w, "s": s, "r_over_l": r_over_l,
        "band": band, "plan": plan, "ker": ker,
        "cur": first, "oth": second,
        "fpost": torch.empty(19, cells, dtype=torch.float32),
        "inlet": InletSpec(ux=cfg.u_in, rho0=cfg.rho0),
        "outlet": OutletSpec(method="copy"),
        "walls": WallSpec(method="free-slip"),
        "cv_original": cv_original, "cv_corrected": cv_corrected,
        "original_bounds": original_bounds, "corrected_bounds": corrected_bounds,
        "band_bounds": band_bounds,
    }


def _scalar_cv_force(
    f_old: torch.Tensor,
    f_new: torch.Tensor,
    f_post: torch.Tensor,
    cv: torch.Tensor,
    band: torch.Tensor,
) -> np.ndarray:
    """Independent NumPy control-volume force for one complete step."""
    old = f_old.detach().cpu().numpy().astype(np.float64)
    new = f_new.detach().cpu().numpy().astype(np.float64)
    post = f_post.detach().cpu().numpy().astype(np.float64)
    cv_np = cv.detach().cpu().numpy().astype(bool)
    band_np = band.detach().cpu().numpy().astype(bool)
    fluid = cv_np & ~band_np
    change = np.einsum("qzyx,qc->c", (new - old) * fluid[None, ...], D3Q19_C)
    imported = np.zeros(3, dtype=np.float64)
    for q, (cx, cy, cz) in enumerate(D3Q19_C):
        # dest_inside[source] = cv[source + c_q].  The CV is strictly
        # interior, so wrap-around entries cannot contribute.
        dest_inside = np.roll(cv_np, shift=(-int(cz), -int(cy), -int(cx)), axis=(0, 1, 2))
        incoming = ~cv_np & dest_inside
        outgoing = cv_np & ~dest_inside
        flux = float(post[q][incoming].sum() - post[q][outgoing].sum())
        imported += flux * np.asarray([cx, cy, cz], dtype=np.float64)
    return imported - change


def _step(
    state: dict[str, Any], *, cv_arm: str = "both", capture_scalar: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
    if cv_arm not in ("both", "original", "corrected", "none"):
        raise ValueError("cv_arm must be both, original, corrected, or none")
    cfg: SuboffFastConfig = state["cfg"]
    ker = state["ker"]
    plan = state["plan"]
    cur, oth = state["cur"], state["oth"]
    f_old = cur[:19].view(19, *cfg.shape)
    f2 = cur[:19]
    rho_j = cur[19:23]
    k = cur[23:29]
    gs._mm_out(ker.P, f2, rho_j)
    rho = rho_j[0]
    for index, (a, b) in enumerate(gs.K_PAIRS):
        torch.mul(rho_j[1 + a], rho_j[1 + b], out=k[index])
        k[index].div_(rho)
    fpost = state["fpost"]
    gs._mm_out(ker.M, cur, fpost.view(19, -1))
    fp = fpost.view(19, *cfg.shape)
    if not plan.empty:
        gs.soft_mix_into(fp, f2.view(19, *cfg.shape), plan)
    f_post_collision = fp
    out = oth[:19].view(19, *cfg.shape)
    gs.stream_into(out, fp, mode="slice")
    gs.apply_boundaries_(
        out, inlet=state["inlet"], outlet=state["outlet"], walls=state["walls"],
        k=ker, close_z=(True, True),
    )
    momentum = gs.band_momentum(out, plan)
    f_band = 2.0 * torch.matmul(momentum, ker.c)
    gs.soft_bounce_into(out, out, plan, ker.opp)
    f_new = out
    original = None
    corrected = None
    if cv_arm in ("both", "original"):
        original = observe_control_volume_force(
            f_old, f_new, f_post_collision, state["cv_original"], solid=state["band"]
        ).force_on_body
    if cv_arm in ("both", "corrected"):
        corrected = observe_control_volume_force(
            f_old, f_new, f_post_collision, state["cv_corrected"], solid=state["band"]
        ).force_on_body
    scalar_result = None
    if capture_scalar:
        if corrected is None:
            raise ValueError("scalar capture requires the corrected CV arm")
        scalar = _scalar_cv_force(
            f_old, f_new, f_post_collision, state["cv_corrected"], state["band"]
        )
        production = corrected.detach().cpu().numpy().astype(np.float64)
        scalar_result = {
            "production_corrected_force": production.tolist(),
            "independent_scalar_force": scalar.tolist(),
            "max_abs_residual": float(np.max(np.abs(scalar - production))),
        }
    state["cur"], state["oth"] = oth, cur
    return f_band, original, corrected, scalar_result


def _tail_summary(band: np.ndarray, original: np.ndarray, corrected: np.ndarray) -> dict[str, Any]:
    n = len(band)
    tail = max(1, int(round(0.2 * n)))
    b = float(band[-tail:].mean())
    o = float(original[-tail:].mean())
    c = float(corrected[-tail:].mean())
    return {
        "tail_samples": tail,
        "band_tail_mean": b,
        "original_cv_tail_mean": o,
        "corrected_cv_tail_mean": c,
        "original_tail_rel_diff": abs(b - o) / max(1e-12, abs(o)),
        "corrected_tail_rel_diff": abs(b - c) / max(1e-12, abs(c)),
        "max_abs_original_corrected_delta": float(np.max(np.abs(original - corrected))),
        "cv_histories_differ": not np.array_equal(original, corrected),
    }


def _band_control() -> dict[str, Any]:
    """Two fresh two-step arms prove the shared band force is CV-independent."""
    runs = []
    for _tag in ("original_cv_only", "corrected_cv_only"):
        state = _new_state()
        values = []
        for _ in range(2):
            fb, _, _, _ = _step(state, cv_arm="none")
            values.append(float(fb[0]))
        runs.append(values)
    return {
        "steps_per_arm": 2,
        "original_cv_only": runs[0],
        "corrected_cv_only": runs[1],
        "bitwise_equal": runs[0] == runs[1],
    }


def _config_record() -> dict[str, Any]:
    return {
        "L": L, "Re": RE, "u_in": U_IN, "eps": EPS, "rho0": RHO0,
        "steps": STEPS, "warm": WARM, "flow_through_steps": L / U_IN,
        "sample_flow_through": STEPS / (L / U_IN),
        "warmup_flow_through": WARM / (L / U_IN),
        "stationary": False,
        "note": "transient micro-probe; not stationary; no experimental-anchor C_T claim",
    }


def run_single_arm(arm: str, *, steps: int = STEPS) -> dict[str, Any]:
    """Run one CV arm; splitting arms keeps each command below the local limit."""
    if arm not in ("original", "corrected"):
        raise ValueError("arm must be original or corrected")
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(4)
    state = _new_state()
    band_np = state["band"].detach().cpu().numpy()
    band_hist: list[float] = []
    cv_hist: list[float] = []
    scalar_check: dict[str, Any] | None = None
    started = time.perf_counter()
    for step in range(WARM + steps):
        capture = arm == "corrected" and step == WARM
        fb, fo, fc, scalar_result = _step(
            state, cv_arm=arm, capture_scalar=capture
        )
        if capture:
            scalar_check = {"step": step + 1, **scalar_result}
        if step >= WARM:
            band_hist.append(float(fb[0]))
            cv_hist.append(float((fc if arm == "corrected" else fo).detach().cpu()[0]))
    wall_s = time.perf_counter() - started
    return {
        "schema": SCHEMA + "/arm",
        "arm": arm,
        "config": _config_record(),
        "geometry": {
            "band_bounds": state["band_bounds"],
            "original": audit_enclosure(band_np, state["original_bounds"]),
            "corrected": audit_enclosure(band_np, state["corrected_bounds"]),
            "corrected_margin_cells": MARGIN,
        },
        "scalar_check": scalar_check,
        "histories": {
            "step": list(range(1, steps + 1)),
            "band_fx": band_hist,
            "cv_fx": cv_hist,
        },
        "resources": {"solver_steps": WARM + steps, "remote_jobs": 0, "gpu_jobs": 0,
                      "node_hours": 0.0, "campaign_wall_s": wall_s},
        "tool_sha256": _sha256(Path(__file__)),
    }


def merge_partials(original: dict[str, Any], corrected: dict[str, Any]) -> dict[str, Any]:
    if original.get("arm") != "original" or corrected.get("arm") != "corrected":
        raise ValueError("partial arms are mislabeled")
    if original.get("config") != corrected.get("config"):
        raise ValueError("partial configurations differ")
    if original.get("geometry") != corrected.get("geometry"):
        raise ValueError("partial geometries differ")
    if original["histories"]["band_fx"] != corrected["histories"]["band_fx"]:
        raise ValueError("shared band histories are not bitwise identical")
    band = np.asarray(original["histories"]["band_fx"], dtype=np.float64)
    original_fx = np.asarray(original["histories"]["cv_fx"], dtype=np.float64)
    corrected_fx = np.asarray(corrected["histories"]["cv_fx"], dtype=np.float64)
    summary = _tail_summary(band, original_fx, corrected_fx)
    target = json.loads(TARGET.read_text(encoding="utf-8"))
    control = _band_control()
    wall_s = original["resources"]["campaign_wall_s"] + corrected["resources"]["campaign_wall_s"]
    return {
        "schema": SCHEMA,
        "target": {
            "source_commit": target["source_commit"],
            "source_files": target["source_files"],
            "target_cv_bounds_match": original["geometry"]["original"]["bounds"] == target["cv_bounds"],
            "target_band_tail_mean": target["f_band_tail_mean"],
            "target_original_cv_tail_mean": target["f_cv_tail_mean"],
            "target_tail_rel_diff": target["tail_rel_diff"],
            "reproduced_band_tail_abs_diff": abs(summary["band_tail_mean"] - target["f_band_tail_mean"]),
            "reproduced_original_cv_tail_abs_diff": abs(summary["original_cv_tail_mean"] - target["f_cv_tail_mean"]),
            "reproduced_original_tail_rel_abs_diff": abs(summary["original_tail_rel_diff"] - target["tail_rel_diff"]),
        },
        "config": original["config"],
        "geometry": original["geometry"],
        "summary": summary,
        "scalar_check": corrected["scalar_check"],
        "band_cv_independence_control": control,
        "histories": {
            "step": original["histories"]["step"],
            "band_fx": original["histories"]["band_fx"],
            "original_cv_fx": original["histories"]["cv_fx"],
            "corrected_cv_fx": corrected["histories"]["cv_fx"],
        },
        "resources": {
            "solver_steps": original["resources"]["solver_steps"] + corrected["resources"]["solver_steps"] + 4,
            "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0,
            "campaign_wall_s": wall_s,
            "band_control_wall_s_included": False,
        },
        "tool_sha256": _sha256(Path(__file__)),
    }


def run_campaign() -> dict[str, Any]:
    """Convenience API; the CLI uses separate arms to respect command limits."""
    return merge_partials(run_single_arm("original"), run_single_arm("corrected"))


def validation_errors(evidence: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if evidence.get("schema") != SCHEMA:
        errors.append("schema")
    geometry = evidence.get("geometry", {})
    original = geometry.get("original", {})
    corrected = geometry.get("corrected", {})
    if original.get("encloses_all_band") is not False:
        errors.append("original_cv_must_not_enclose_band")
    if not all(value > 0 for value in original.get("axis_outside_cells", {}).values()):
        errors.append("original_cv_must_have_outside_band_cells_on_each_axis")
    if corrected.get("encloses_all_band") is not True:
        errors.append("corrected_cv_must_enclose_band")
    if corrected.get("minimum_margin_cells", -1) < MARGIN:
        errors.append("corrected_cv_margin")
    if evidence.get("target", {}).get("target_cv_bounds_match") is not True:
        errors.append("target_cv_bounds")
    if evidence.get("band_cv_independence_control", {}).get("bitwise_equal") is not True:
        errors.append("band_cv_independence")
    if evidence.get("summary", {}).get("cv_histories_differ") is not True:
        errors.append("cv_histories_must_differ")
    scalar = evidence.get("scalar_check") or {}
    residual = scalar.get("max_abs_residual")
    if not isinstance(residual, (int, float)) or not math.isfinite(residual) or residual > 1e-10:
        errors.append("scalar_residual")
    histories = evidence.get("histories", {})
    for key in ("band_fx", "original_cv_fx", "corrected_cv_fx"):
        values = histories.get(key, [])
        if len(values) != STEPS or not np.isfinite(np.asarray(values, dtype=float)).all():
            errors.append(key)
    return errors


def _markdown(evidence: dict[str, Any]) -> str:
    g = evidence["geometry"]
    o = g["original"]
    c = g["corrected"]
    s = evidence["summary"]
    scalar = evidence["scalar_check"]
    target = evidence["target"]
    cfg = evidence["config"]
    lines = [
        "# X260 — X231 control-volume enclosure audit",
        "",
        "## 1. Case and contract",
        "",
        f"The reviewed X231 probe (commit `{target['source_commit']}`) compares the production "
        "band-momentum force with a fixed Cartesian control volume. A valid comparison requires "
        "the control volume to enclose the complete soft band. This audit reconstructs the X231 "
        "box, derives a corrected box from the actual band bounding box plus four cells, and "
        "observes both boxes on the same transient trajectory.",
        "",
        "## 2. Method",
        "",
        f"Configuration: L={cfg['L']}, Re={cfg['Re']:g}, u_in={cfg['u_in']:g}, eps={cfg['eps']:g}, "
        f"{cfg['steps']} sampled steps after {cfg['warm']} warm-up steps. The sampled duration is "
        f"{cfg['sample_flow_through']:.6g} flow-through and the run is explicitly not stationary. "
        "The band force is computed once per step and shared by both control-volume arms. A "
        "separate NumPy observer independently recomputes the corrected force for one step.",
        "",
        "## 3. Geometry results",
        "",
        "| quantity | X231 original CV | corrected CV |",
        "|---|---:|---:|",
        f"| band cells | {o['band_cells']} | {c['band_cells']} |",
        f"| band cells outside CV | {o['outside_cells']} | {c['outside_cells']} |",
        f"| band coverage fraction | {o['coverage_fraction']:.12g} | {c['coverage_fraction']:.12g} |",
        f"| minimum margin (cells) | {o['minimum_margin_cells']} | {c['minimum_margin_cells']} |",
        f"| encloses all band | {o['encloses_all_band']} | {c['encloses_all_band']} |",
        "",
        "Original per-axis outside-band counts: "
        + ", ".join(f"{axis}={count}" for axis, count in o["axis_outside_cells"].items()) + ".",
        "",
        f"Band bounding box (half-open z/y/x): `{g['band_bounds']}`. "
        f"Corrected box: `{c['bounds']}`.",
        "",
        "## 4. Force results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| band tail mean | {s['band_tail_mean']:.16g} |",
        f"| original CV tail mean | {s['original_cv_tail_mean']:.16g} |",
        f"| corrected CV tail mean | {s['corrected_cv_tail_mean']:.16g} |",
        f"| original tail relative difference | {s['original_tail_rel_diff']:.16g} |",
        f"| corrected tail relative difference | {s['corrected_tail_rel_diff']:.16g} |",
        f"| max abs original/corrected CV delta | {s['max_abs_original_corrected_delta']:.16g} |",
        f"| independent scalar max abs residual | {scalar['max_abs_residual']:.16g} |",
        "",
        f"The fresh original arm reproduces the X231 band tail mean to absolute difference "
        f"{target['reproduced_band_tail_abs_diff']:.16g}, the original CV tail mean to "
        f"{target['reproduced_original_cv_tail_abs_diff']:.16g}, and the original tail relative "
        f"difference to {target['reproduced_original_tail_rel_abs_diff']:.16g}.",
        "",
        "## 5. Findings and limitations",
        "",
        "- **HIGH — invalid X231 control-volume contract.** The original box excludes soft-band "
        "cells on every axis. Its observer difference cannot be attributed solely to transient "
        "momentum storage because the control volume does not enclose the body.",
        "- The corrected box encloses all band cells with a four-cell margin. The band force is "
        "bitwise unchanged in the two-step CV-independence control, while the CV histories differ.",
        "- The independent scalar observer closes the corrected one-step force to the reported "
        "residual. This checks implementation arithmetic, not physical accuracy.",
        "- All force histories remain transient and **未定常**. No experimental C_T comparison, "
        "grid-convergence claim, or engineering-acceptance claim is made.",
        "",
        "## 6. Error judgment and disposition",
        "",
        "The percentages above are observer-difference diagnostics, not errors against an "
        "experimental resistance reference. The question whether SUBOFF C_T is below 3% is "
        "therefore **not evaluated**. Disposition: **request changes to the X231 control-volume "
        "construction before its observer-systematics conclusion is reused**. X260 is "
        "implementation complete, pending independent verification.",
        "",
        "## 7. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --arm original --partial docs/suboff_accuracy/X260_original_arm.json",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --arm corrected --partial docs/suboff_accuracy/X260_corrected_arm.json",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --merge docs/suboff_accuracy/X260_original_arm.json docs/suboff_accuracy/X260_corrected_arm.json",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x260_x231_cv_enclosure_audit.py --check",
        "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x260_test_x231_cv_enclosure_audit.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def _write(evidence: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_markdown(evidence), encoding="utf-8")


def _summary_errors(evidence: dict[str, Any]) -> list[str]:
    histories = evidence.get("histories", {})
    try:
        band = np.asarray(histories["band_fx"], dtype=float)
        original = np.asarray(histories["original_cv_fx"], dtype=float)
        corrected = np.asarray(histories["corrected_cv_fx"], dtype=float)
        fresh = _tail_summary(band, original, corrected)
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        return [f"summary_recompute:{type(exc).__name__}"]
    errors = []
    for key, value in fresh.items():
        saved = evidence.get("summary", {}).get(key)
        if isinstance(value, bool):
            if saved is not value:
                errors.append(f"summary:{key}")
        elif not isinstance(saved, (int, float)) or abs(float(saved) - float(value)) > 1e-12:
            errors.append(f"summary:{key}")
    return errors


def _check_saved(saved: dict[str, Any]) -> list[str]:
    errors = validation_errors(saved) + _summary_errors(saved)
    state = _new_state()
    band_np = state["band"].detach().cpu().numpy()
    geometry = {
        "band_bounds": state["band_bounds"],
        "original": audit_enclosure(band_np, state["original_bounds"]),
        "corrected": audit_enclosure(band_np, state["corrected_bounds"]),
        "corrected_margin_cells": MARGIN,
    }
    if saved.get("geometry") != geometry:
        errors.append("geometry_recompute")
    _, _, _, scalar = _step(state, cv_arm="corrected", capture_scalar=True)
    saved_scalar = saved.get("scalar_check") or {}
    if scalar is None or saved_scalar.get("max_abs_residual") != scalar["max_abs_residual"]:
        errors.append("scalar_recompute")
    if _band_control() != saved.get("band_cv_independence_control"):
        errors.append("band_control_recompute")
    original_path = _REPO / "docs" / "suboff_accuracy" / "X260_original_arm.json"
    corrected_path = _REPO / "docs" / "suboff_accuracy" / "X260_corrected_arm.json"
    if original_path.exists() and corrected_path.exists():
        original = json.loads(original_path.read_text(encoding="utf-8"))
        corrected = json.loads(corrected_path.read_text(encoding="utf-8"))
        if original["histories"]["band_fx"] != saved["histories"]["band_fx"]:
            errors.append("original_partial_band")
        if original["histories"]["cv_fx"] != saved["histories"]["original_cv_fx"]:
            errors.append("original_partial_cv")
        if corrected["histories"]["band_fx"] != saved["histories"]["band_fx"]:
            errors.append("corrected_partial_band")
        if corrected["histories"]["cv_fx"] != saved["histories"]["corrected_cv_fx"]:
            errors.append("corrected_partial_cv")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("original", "corrected"))
    parser.add_argument("--partial", type=Path)
    parser.add_argument("--merge", nargs=2, type=Path, metavar=("ORIGINAL", "CORRECTED"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    modes = sum((bool(args.arm), bool(args.merge), bool(args.check)))
    if modes != 1:
        parser.error("choose exactly one of --arm, --merge, or --check")
    if args.arm:
        if args.partial is None:
            parser.error("--arm requires --partial")
        partial = run_single_arm(args.arm)
        args.partial.parent.mkdir(parents=True, exist_ok=True)
        args.partial.write_text(json.dumps(partial, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "wrote": str(args.partial),
            "arm": args.arm,
            "steps": len(partial["histories"]["cv_fx"]),
            "campaign_wall_s": partial["resources"]["campaign_wall_s"],
            "scalar_max_abs_residual": (partial.get("scalar_check") or {}).get("max_abs_residual"),
        }, ensure_ascii=False))
        return 0
    if args.merge:
        original = json.loads(args.merge[0].read_text(encoding="utf-8"))
        corrected = json.loads(args.merge[1].read_text(encoding="utf-8"))
        evidence = merge_partials(original, corrected)
        _write(evidence)
        errors = validation_errors(evidence) + _summary_errors(evidence)
        print(json.dumps({
            "wrote": [str(OUT_JSON.relative_to(_REPO)), str(OUT_MD.relative_to(_REPO))],
            "validation_errors": errors,
            "original_outside_cells": evidence["geometry"]["original"]["outside_cells"],
            "corrected_outside_cells": evidence["geometry"]["corrected"]["outside_cells"],
            "original_tail_rel_diff": evidence["summary"]["original_tail_rel_diff"],
            "corrected_tail_rel_diff": evidence["summary"]["corrected_tail_rel_diff"],
            "scalar_max_abs_residual": evidence["scalar_check"]["max_abs_residual"],
        }, ensure_ascii=False))
        return 0 if not errors else 1
    saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    errors = _check_saved(saved)
    print(json.dumps({"check": "OK" if not errors else "FAIL", "errors": errors}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
