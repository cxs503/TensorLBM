"""Variant-aware SUBOFF geometric sensitivity and X12 raw-force reanalysis.

The mother-hull helper ``suboff_analytic_wetted_area`` reads only
``r_over_l``.  This tool integrates the actual hull-form inverse-frame
variants, then reuses the raw force summaries from the earlier X12
micro-smoke to show how a variant-aware wetted-area denominator changes
C_T elasticities.  It runs no flow solver and makes no stationarity or
experimental-accuracy claim.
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

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.suboff_cad import (  # noqa: E402
    _HULL_NODES_FT,
    _SUBOFF_L_FT,
    SuboffConfig,
    _variant_nodes_ft,
    suboff_analytic_wetted_area,
    suboff_radius_profile,
)

AXES = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
HULL_FORM_AXES = AXES[1:]
SCHEMA = "suboff-acc/x19-variant-sensitivity/v1"
EXTRACT_SCHEMA = "suboff-acc/x19-x12-raw-extract/v1"


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _segment_edges(a: float, b: float, panels: int, *, bow: bool, stern: bool) -> np.ndarray:
    """Uniform panels plus geometric endpoint refinement at the two tips."""
    edges = np.linspace(a, b, panels + 1, dtype=np.float64)
    h = (b - a) / panels
    extra = h * 2.0 ** (-np.arange(20, 0, -1, dtype=np.float64))
    if bow:
        edges = np.unique(np.concatenate((edges, a + extra)))
    if stern:
        edges = np.unique(np.concatenate((edges, b - extra)))
    return edges


def variant_geometry(
    length: float,
    config: SuboffConfig | None = None,
    *,
    panels: int = 8000,
) -> dict[str, Any]:
    """Integrate wetted area and volume of a production hull-form variant.

    The axial inverse-frame map is evaluated at panel edges.  Conical
    frustums then give derivative-free area and volume integrals in lattice
    units.  Endpoint grading controls the square-root bow/stern tips.
    """
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be finite and positive")
    if panels < 3:
        raise ValueError("panels must be >= 3")
    cfg = config or SuboffConfig()
    nodes = np.asarray(_variant_nodes_ft(cfg), dtype=np.float64)
    mother = np.asarray(_HULL_NODES_FT, dtype=np.float64)
    parts: list[np.ndarray] = []
    last = len(nodes) - 2
    for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
        parts.append(_segment_edges(float(a), float(b), panels, bow=i == 0, stern=i == last))
    edges = np.unique(np.concatenate(parts))

    x_mother = np.empty_like(edges)
    for a, b, c, d in zip(nodes[:-1], nodes[1:], mother[:-1], mother[1:]):
        selected = (edges >= a) & (edges <= b)
        x_mother[selected] = c + (edges[selected] - a) * ((d - c) / (b - a))
    if not np.all(np.isfinite(x_mother)):
        raise ValueError("inverse-frame mapping produced non-finite coordinates")

    rho = np.asarray(suboff_radius_profile(x_mother / float(_SUBOFF_L_FT)), dtype=np.float64)
    radius_lu = float(cfg.r_over_l) * length / float(cfg.l_over_d_mult)
    radius = rho * radius_lu
    ft_per_lu = float(_SUBOFF_L_FT) * float(cfg.l_over_d_mult) / length
    dx = np.diff(edges) / ft_per_lu
    dr = np.diff(radius)
    area = float(np.sum(np.pi * (radius[:-1] + radius[1:]) * np.sqrt(dx * dx + dr * dr)))
    volume = float(
        np.sum(
            (np.pi / 3.0)
            * dx
            * (radius[:-1] ** 2 + radius[:-1] * radius[1:] + radius[1:] ** 2)
        )
    )
    if not (math.isfinite(area) and math.isfinite(volume) and area > 0.0 and volume > 0.0):
        raise ValueError("variant geometry produced invalid area or volume")
    return {
        "area_lu2": area,
        "volume_lu3": volume,
        "radius_lu": radius_lu,
        "ft_per_lu": ft_per_lu,
        "panels_per_segment": panels,
        "panel_count": int(edges.size - 1),
        "variant_nodes_ft": [float(v) for v in nodes],
    }


def central_elasticity(
    length: float,
    axis: str,
    h_rel: float,
    *,
    panels: int = 8000,
    config: SuboffConfig | None = None,
) -> dict[str, float]:
    """Central-difference elasticities of variant area and volume."""
    if axis not in AXES:
        raise ValueError(f"unknown axis: {axis}")
    if not math.isfinite(h_rel) or not 0.0 < h_rel < 1.0:
        raise ValueError("h_rel must lie in (0, 1)")
    base = config or SuboffConfig()
    center = float(getattr(base, axis))
    hi = SuboffConfig(**{**base.__dict__, axis: center * (1.0 + h_rel)})
    lo = SuboffConfig(**{**base.__dict__, axis: center * (1.0 - h_rel)})
    g0 = variant_geometry(length, base, panels=panels)
    gh = variant_geometry(length, hi, panels=panels)
    gl = variant_geometry(length, lo, panels=panels)
    denom = 2.0 * h_rel
    return {
        "area_elasticity": (gh["area_lu2"] - gl["area_lu2"]) / (denom * g0["area_lu2"]),
        "volume_elasticity": (gh["volume_lu3"] - gl["volume_lu3"]) / (denom * g0["volume_lu3"]),
    }


def analytic_scan(
    lengths: tuple[float, ...] = (40.0, 60.0, 120.0),
    h_values: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, Any]:
    """Run the frozen multi-length, multi-step analytic sensitivity scan."""
    rows: list[dict[str, Any]] = []
    parity: list[dict[str, Any]] = []
    for length in lengths:
        base = variant_geometry(length, SuboffConfig(), panels=8000)
        existing = suboff_analytic_wetted_area(length, config=SuboffConfig())
        parity.append(
            {
                "length_lu": length,
                "variant_area_lu2": base["area_lu2"],
                "mother_helper_area_lu2": existing,
                "relative_difference": base["area_lu2"] / existing - 1.0,
            }
        )
        for h_rel in h_values:
            for axis in AXES:
                coarse = central_elasticity(length, axis, h_rel, panels=4000)
                fine = central_elasticity(length, axis, h_rel, panels=8000)
                rows.append(
                    {
                        "length_lu": length,
                        "axis": axis,
                        "h_rel": h_rel,
                        "area_elasticity_4000": coarse["area_elasticity"],
                        "area_elasticity_8000": fine["area_elasticity"],
                        "area_convergence_rel": abs(
                            coarse["area_elasticity"] - fine["area_elasticity"]
                        )
                        / max(abs(fine["area_elasticity"]), 1e-30),
                        "volume_elasticity_4000": coarse["volume_elasticity"],
                        "volume_elasticity_8000": fine["volume_elasticity"],
                        "volume_convergence_rel": abs(
                            coarse["volume_elasticity"] - fine["volume_elasticity"]
                        )
                        / max(abs(fine["volume_elasticity"]), 1e-30),
                    }
                )
    return {"rows": rows, "mother_parity": parity}


def load_x12_extract(path: Path) -> dict[str, Any]:
    """Load and authenticate the pointer-bound X12 raw-force extract."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != EXTRACT_SCHEMA:
        raise ValueError("unexpected X12 extract schema")
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("X12 extract payload must be an object")
    if _canonical_sha256(payload) != obj.get("payload_sha256"):
        raise ValueError("X12 extract payload hash mismatch")
    rho0 = obj.get("rho0", {}).get("value")
    if not isinstance(rho0, (int, float)) or not math.isfinite(rho0) or rho0 <= 0.0:
        raise ValueError("X12 extract has invalid rho0 provenance")
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("X12 extract has no force rows")
    required = {"tag", "fx0", "fx1", "dparam_rel", "elasticity"}
    for row in rows:
        if not required.issubset(row):
            raise ValueError(f"X12 row missing fields: {sorted(required - set(row))}")
        if row["dparam_rel"] == 0.0:
            raise ValueError("X12 row has zero parameter perturbation")
    return obj


def _x12_variant(payload: dict[str, Any], row: dict[str, Any]) -> tuple[SuboffConfig, float]:
    base = SuboffConfig()
    tag = row["tag"]
    delta = float(row["dparam_rel"])
    u0 = float(payload["u_in"])
    if tag == "u_in_p1pct":
        return base, u0 * (1.0 + delta)
    if tag == "r_over_l_p1pct":
        return SuboffConfig(r_over_l=base.r_over_l * (1.0 + delta)), u0
    if tag == "l_over_d_p1pct":
        return SuboffConfig(l_over_d_mult=base.l_over_d_mult * (1.0 + delta)), u0
    if tag == "nose_len_p1pct":
        return SuboffConfig(nose_len_mult=base.nose_len_mult * (1.0 + delta)), u0
    if tag == "stern_len_p1pct":
        return SuboffConfig(stern_len_mult=base.stern_len_mult * (1.0 + delta)), u0
    # re and eps rows keep the mother geometry and inflow speed.
    if tag in {"re_p10pct", "eps_m20pct"}:
        return base, u0
    raise ValueError(f"unrecognized X12 row tag: {tag}")


def recompute_x12(extract_path: Path, *, panels: int = 8000) -> dict[str, Any]:
    """Recompute X12 C_T elasticities with variant-aware area denominators."""
    extract = load_x12_extract(extract_path)
    payload = extract["payload"]
    length = float(payload["L"])
    u0 = float(payload["u_in"])
    rho0 = float(extract["rho0"]["value"])
    s0 = variant_geometry(length, SuboffConfig(), panels=panels)["area_lu2"]
    rows: list[dict[str, Any]] = []
    for raw in payload["rows"]:
        cfg, u1 = _x12_variant(payload, raw)
        s1 = variant_geometry(length, cfg, panels=panels)["area_lu2"]
        ct0 = float(raw["fx0"]) / (0.5 * rho0 * u0 * u0 * s0)
        ct1 = float(raw["fx1"]) / (0.5 * rho0 * u1 * u1 * s1)
        elasticity = (ct1 / ct0 - 1.0) / float(raw["dparam_rel"])
        published = float(raw["elasticity"])
        rows.append(
            {
                "tag": raw["tag"],
                "dparam_rel": float(raw["dparam_rel"]),
                "fx0": float(raw["fx0"]),
                "fx1": float(raw["fx1"]),
                "S0_lu2": s0,
                "S1_lu2": s1,
                "S1_over_S0_minus_1": s1 / s0 - 1.0,
                "ct0": ct0,
                "ct1": ct1,
                "elasticity_published": published,
                "elasticity_variant": elasticity,
                "absolute_change": elasticity - published,
                "relative_change": (elasticity - published) / abs(published),
                "sign_flip": published * elasticity < 0.0,
                "stationary": "not_stationary",
            }
        )
    return {
        "source": extract["source"],
        "source_payload_sha256": extract["payload_sha256"],
        "rho0": rho0,
        "S0_lu2": s0,
        "S0_published_lu2": float(payload["S0"]),
        "S0_relative_difference": s0 / float(payload["S0"]) - 1.0,
        "rows": rows,
    }


def build_report(extract_path: Path) -> dict[str, Any]:
    """Build the stable evidence object used by JSON, Markdown and tests."""
    started = time.perf_counter()
    analytic = analytic_scan()
    x12 = recompute_x12(extract_path)
    hull_form_rows = [r for r in analytic["rows"] if r["axis"] in HULL_FORM_AXES]
    max_hull_form_area_elasticity = max(abs(r["area_elasticity_8000"]) for r in hull_form_rows)
    max_area_convergence = max(r["area_convergence_rel"] for r in analytic["rows"])
    max_volume_convergence = max(r["volume_convergence_rel"] for r in analytic["rows"])
    max_mother_parity = max(abs(r["relative_difference"]) for r in analytic["mother_parity"])
    max_x12_relative_change = max(abs(r["relative_change"]) for r in x12["rows"])
    sign_flips = [r["tag"] for r in x12["rows"] if r["sign_flip"]]
    verdicts = {
        "variant_area_response_nonzero": max_hull_form_area_elasticity > 1e-4,
        "area_quadrature_converged": max_area_convergence <= 1e-6,
        "volume_quadrature_converged": max_volume_convergence <= 1e-6,
        "mother_helper_parity": max_mother_parity <= 1e-6,
        "x12_ct_elasticity_changed": max_x12_relative_change >= 0.01,
    }
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X19",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "stationarity_claim": False,
            "experimental_accuracy_claim": False,
            "note": "Pure variant geometry and reanalysis of existing X12 raw force summaries.",
        },
        "analytic_scan": analytic,
        "x12_recompute": x12,
        "summary": {
            "max_hull_form_area_elasticity": max_hull_form_area_elasticity,
            "max_area_convergence_rel": max_area_convergence,
            "max_volume_convergence_rel": max_volume_convergence,
            "max_mother_parity_rel": max_mother_parity,
            "max_x12_relative_change": max_x12_relative_change,
            "sign_flip_tags": sign_flips,
        },
        "verdicts": verdicts,
        "all_pass": all(verdicts.values()),
    }
    report["stable_sha256"] = _canonical_sha256(report)
    report["wall_s"] = time.perf_counter() - started
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Render the evidence note without hand-copied numerical results."""
    a = report["analytic_scan"]
    x = report["x12_recompute"]
    s = report["summary"]
    sign_flip_text = ", ".join(f"`{tag}`" for tag in s["sign_flip_tags"]) or "none"
    lines = [
        "# X19 — variant-aware SUBOFF geometric sensitivity audit",
        "",
        "## Scope and method",
        "",
        "This note challenges the analytic leg of the earlier X12 sensitivity table. "
        "The mother-hull area helper reads only `r_over_l`; the production hull-form "
        "axes also apply an inverse-frame axial map.  X19 integrates those variants "
        "with graded conical frustums, checks 4000/8000-panel convergence and mother "
        "parity, then reuses X12 raw `fx0`/`fx1` summaries with the corrected area. "
        "No flow-solver step, stationarity test, or experimental-accuracy claim is made.",
        "",
        "## Analytic variant sensitivity",
        "",
        "Elasticities are central differences at `h_rel=0.001`; all other predeclared "
        "step sizes are retained in the JSON evidence.",
        "",
        "| L | axis | area elasticity | volume elasticity | area convergence |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in a["rows"]:
        if row["h_rel"] != 0.001 or row["length_lu"] != 60.0:
            continue
        lines.append(
            f"| {row['length_lu']:.0f} | {row['axis']} | "
            f"{row['area_elasticity_8000']:.9f} | {row['volume_elasticity_8000']:.9f} | "
            f"{row['area_convergence_rel']:.3e} |"
        )
    lines += [
        "",
        "The three hull-form axes are not area-invariant.  The largest absolute "
        f"hull-form area elasticity is {s['max_hull_form_area_elasticity']:.9f}; "
        f"the worst area quadrature convergence error is {s['max_area_convergence_rel']:.3e}; "
        f"the worst mother-helper parity error is {s['max_mother_parity_rel']:.3e}.",
        "",
        "## X12 raw-force recomputation",
        "",
        "Only the wetted-area denominator changes.  The force rows remain the "
        "previously recorded start-up-transient diagnostics and remain `not_stationary`.",
        "",
        "| row | S1/S0 - 1 (%) | published elasticity | variant elasticity | sign flip |",
        "|---|---:|---:|---:|---|",
    ]
    for row in x["rows"]:
        lines.append(
            f"| {row['tag']} | {100.0 * row['S1_over_S0_minus_1']:.6f} | "
            f"{row['elasticity_published']:.9f} | {row['elasticity_variant']:.9f} | "
            f"{'yes' if row['sign_flip'] else 'no'} |"
        )
    lines += [
        "",
        f"The largest relative change in an X12 C_T elasticity is "
        f"{100.0 * s['max_x12_relative_change']:.3f}%.  Sign flips: "
        + sign_flip_text
        + ".",
        "",
        "## Findings and disposition",
        "",
        "- **Major — unsupported zero-elasticity claim.**  The earlier analytic table "
        "reported exact zero for `l_over_d_mult`, `nose_len_mult`, and `stern_len_mult`. "
        "Those zeros follow from the mother-only helper's signature, not from the "
        "production variant geometry.  Request correction of that claim and any "
        "ranking that reused it.",
        "- **Major — normalization changes the diagnostic conclusion.**  With the "
        "variant area denominator, the three hull-form C_T elasticities change sign. "
        "The force data themselves are not rejected; the normalization interpretation is.",
        "- **Minor — physical accuracy remains unestablished.**  X12 force rows are "
        "short, non-stationary micro-smokes.  X19 does not promote them to valid C_T "
        "values or to an optimization recommendation.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x19_variant_sensitivity.py \\",
        "  --x12-extract docs/suboff_accuracy/X19_x12_raw_extract.json \\",
        "  --out docs/suboff_accuracy/X19_variant_sensitivity.json \\",
        "  --markdown docs/suboff_accuracy/X19_variant_sensitivity.md",
        "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x19_test_variant_sensitivity.py",
        "```",
        "",
        "Status: pending independent review.",
    ]
    return "\n".join(lines) + "\n"


def render_review(report: dict[str, Any]) -> str:
    """Render the adversarial-review disposition required for this audit."""
    s = report["summary"]
    x = report["x12_recompute"]
    by_tag = {row["tag"]: row for row in x["rows"]}
    return f"""# X19 adversarial review — X12 analytic normalization

## Reviewed artifacts

- Earlier X12 implementation and evidence at commit `02998076c`, repository path
  `tools/suboff_accuracy/x12_sensitivity.py` and
  `docs/suboff_accuracy/X12_sensitivity.json`.
- X19 corrected integrator, raw-force extract, evidence JSON and tests in this change.

## Independence and limits

The review reconstructs the analytic and normalization path from source and raw
force summaries.  It does not rerun the X12 solver, inspect an external primary
source, or independently reproduce the earlier force histories.  It shares the
repository's production profile and inverse-frame constants, but uses a separate
derivative-free frustum integrator.  No remote computation was used.

## Checks performed

- Read the X12 call path and the mother-area helper implementation.
- Integrated mother and variant geometry at L=40/60/120 and three perturbation steps.
- Checked 4000/8000-panel convergence and mother-helper parity.
- Reauthenticated the extracted X12 payload by canonical SHA-256.
- Recomputed every X12 C_T elasticity from raw `fx0`, `fx1`, speed and variant area.
- Added positive, negative, invalid-input and tamper tests.

## Severity-ranked findings

### F1 — major, confirmed: mother-only zeros were generalized to variants

`suboff_analytic_wetted_area` reads `config.r_over_l` but neither the hull-form
inverse-frame map nor the other three multipliers.  X12 therefore obtains exact
zeros by construction.  The variant-aware integral gives, at L=60 and
`h_rel=0.001`:

| axis | area elasticity | volume elasticity |
|---|---:|---:|
| l_over_d_mult | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='l_over_d_mult' and r['h_rel']==0.001)['area_elasticity_8000']:.9f} | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='l_over_d_mult' and r['h_rel']==0.001)['volume_elasticity_8000']:.9f} |
| nose_len_mult | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='nose_len_mult' and r['h_rel']==0.001)['area_elasticity_8000']:.9f} | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='nose_len_mult' and r['h_rel']==0.001)['volume_elasticity_8000']:.9f} |
| stern_len_mult | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='stern_len_mult' and r['h_rel']==0.001)['area_elasticity_8000']:.9f} | {next(r for r in report['analytic_scan']['rows'] if r['length_lu']==60.0 and r['axis']=='stern_len_mult' and r['h_rel']==0.001)['volume_elasticity_8000']:.9f} |

Reproduction: run the X19 CLI and inspect `analytic_scan.rows`.

### F2 — major, confirmed: corrected normalization flips three diagnostic elasticities

| row | published | variant-aware | sign flip |
|---|---:|---:|---|
| l_over_d_p1pct | {by_tag['l_over_d_p1pct']['elasticity_published']:.9f} | {by_tag['l_over_d_p1pct']['elasticity_variant']:.9f} | yes |
| nose_len_p1pct | {by_tag['nose_len_p1pct']['elasticity_published']:.9f} | {by_tag['nose_len_p1pct']['elasticity_variant']:.9f} | yes |
| stern_len_p1pct | {by_tag['stern_len_p1pct']['elasticity_published']:.9f} | {by_tag['stern_len_p1pct']['elasticity_variant']:.9f} | yes |

The largest relative elasticity change is {100.0 * s['max_x12_relative_change']:.3f}%.
Reproduction: run the X19 CLI and inspect `x12_recompute.rows`.

### F3 — minor, confirmed: physical optimization ranking is not supported

The underlying force rows are explicitly non-stationary start-up transients.  A
normalization correction does not turn them into steady C_T values.  Any claim
that the corrected table identifies the physically best parameter to optimize
remains unsupported.

## Checks not run

- New CFD runs, long-window stationarity, grid convergence and experimental comparison.
- Independent reproduction of the earlier X12 force histories.
- Soft-weight phase aliasing and AD gradients.
- External primary-source verification of the experimental anchor.

## Overstated claims

- "The three hull-form multipliers have exactly zero analytic wetted-area elasticity."
- Any optimization priority derived from those zeros without a variant-aware denominator.
- Any implication that the short force rows are valid steady C_T values.

## Disposition

**Request changes** to the earlier X12 analytic claim and derived ranking.  The
raw force diagnostics may be retained if relabeled non-stationary and recomputed
with variant-aware area.  X19's correction is **pending independent review**.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--x12-extract",
        type=Path,
        default=_HERE.parent.parent / "docs/suboff_accuracy/X19_x12_raw_extract.json",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    report = build_report(args.x12_extract)
    if args.check:
        if not args.out or not args.out.exists():
            print("CHECK FAIL: --check requires an existing --out evidence file")
            return 1
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        ok = saved.get("stable_sha256") == report["stable_sha256"] and report["all_pass"]
        print("CHECK " + ("PASS" if ok else "FAIL"))
        print(f"stable_sha256={report['stable_sha256']}")
        print(f"all_pass={report['all_pass']}")
        return 0 if ok else 1

    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    if args.review:
        args.review.write_text(render_review(report), encoding="utf-8")
    if not (args.out or args.markdown or args.review):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["all_pass"] else 1
    print(f"WROTE all_pass={report['all_pass']} stable_sha256={report['stable_sha256']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
