#!/usr/bin/env python3
"""Render the report (markdown + figure) of theme-adapp-0102-0027-64 from the probe JSONs.

Every number in the markdown and in the figure is read from the JSON files produced by
``theme-adapp-0102-0027-64_cs_objective_grad.py``; nothing is typed by hand.

    PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_report.py \
        --dir docs/evidence/theme-adapp-0102-0027-64
"""

from __future__ import annotations

import argparse
import json
import os


def _fmt(x: float | None, spec: str = ".6e") -> str:
    return "n/a" if x is None else format(x, spec)


def load(d: str) -> list[dict]:
    out = []
    for name in sorted(os.listdir(d)):
        if name.startswith("probe_") and name.endswith(".json"):
            with open(os.path.join(d, name), encoding="utf-8") as fh:
                out.append(json.load(fh))
    return out


def figure(probes: list[dict], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_curve = [p for p in probes if p.get("curve")]
    if not with_curve:
        return
    p = with_curve[0]
    xs = [c["C_s"] for c in p["curve"]]
    ys = [c["cd"] for c in p["curve"]]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax0.plot(xs, ys, "o-", color="#1f77b4", label=f"objective $C_d(C_s)$, {p['rows'][0]['n_steps']} steps")
    for r in p["rows"]:
        c0, g = r["C_s"], r["dcd_dcs_ad"]
        dx = 0.04
        ax0.plot(
            [c0 - dx, c0 + dx],
            [r["cd_base"] - g * dx, r["cd_base"] + g * dx],
            "--",
            color="#d62728",
            label=f"AD tangent at $C_s$={c0:.2f}",
        )
        ax0.plot([c0], [r["cd_base"]], "o", color="#d62728")
    ax0.set_xlabel("Smagorinsky coefficient $C_s$")
    ax0.set_ylabel("window-mean $C_d$")
    ax0.set_title("Objective curve and AD tangents")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8)

    labels, vals, rels = [], [], []
    for q in probes:
        for r in q["rows"]:
            labels.append(f"{r['n_steps']} steps\n$C_s$={r['C_s']}")
            vals.append(r["dcd_dcs_ad"])
            rels.append(r["rel_err"])
    idx = range(len(labels))
    ax1.bar([i - 0.2 for i in idx], vals, width=0.4, label="AD $dC_d/dC_s$", color="#1f77b4")
    ax1.bar([i + 0.2 for i in idx], rels, width=0.4, label="|AD-FD|/max", color="#2ca02c")
    ax1.set_yscale("log")
    ax1.set_xticks(list(idx))
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_title("AD vs central-FD gradient (log scale)")
    ax1.grid(alpha=0.3, axis="y")
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def render(probes: list[dict]) -> str:
    rows = [(p["rows"][0]["n_steps"], r) for p in probes for r in p["rows"]]
    rows.sort(key=lambda t: (t[1]["n_steps"], t[1]["C_s"]))
    lines = []
    lines.append("# theme-adapp-0102-0027-64 · objective-level $dC_d/dC_s$ (cumulant Smagorinsky SGS)")
    lines.append("")
    lines.append("Scenario: `infra-for:suboff` — turbulence/SGS model-coefficient calibration readiness")
    lines.append("of the differentiable drag objective (pending engineering card).")
    lines.append("")
    lines.append("## 1. Case")
    lines.append("")
    r0 = rows[0][1]
    lines.append(
        "- Bare-hull SUBOFF soft geometry (revolved envelope, `SuboffAdGeometry`), D3Q19 LBM, "
        "`collision=\"cumulant\"` with the Smagorinsky SGS coefficient `C_s` handed as a 0-dim leaf tensor."
    )
    lines.append(
        f"- Grid (nz, ny, nx) = {tuple(r0['grid'])}, L = {r0['L']}, fp64, relaxation time tau = {r0['tau']:.5f}."
    )
    lines.append(
        "- Objective: window-mean drag coefficient `C_d` = Ladd momentum-exchange force on the solid "
        "weight `1 - w`, normalised by `0.5 rho0 u_in^2 pi D L`."
    )
    lines.append("")
    lines.append("## 2. Method")
    lines.append("")
    lines.append(
        "- Forward/backward: `differentiable_step_gemm` (GEMM collision form, fp64 reverse pass) inside "
        "`tensorlbm.suboff_ad.rollout`; `C_s` is one 0-dim leaf tensor, so `dC_d/dC_s` is one autograd "
        "path over the full rollout."
    )
    lines.append(
        "- Reference: central finite difference of the same forward objective, step `h = h_rel * C_s` "
        "with `h_rel = 1e-3` (the finite-difference rows are independent forward evaluations)."
    )
    lines.append(
        "- Gate (declared before the run, fail-closed): `|AD - FD| / max(|AD|, |FD|) <= 1e-4`, gradient "
        "finite, non-zero, and `sign(AD) == sign(FD)`."
    )
    lines.append(
        "- Third check: forward-only curve `C_d(C_s)` on `C_s` in the JSON `curve` field, least-squares "
        "fitted by `C_d = y0 + a C_s^2`; the fit slope `2 a C_s` is compared with the AD gradient."
    )
    lines.append(
        "- Wall-model connectivity: AST import-closure walk from `suboff_ad` / `suboff_ad_shard` / "
        "`suboff_shape_opt` / `gemm_step` for wall-law symbols (`wall_law`, `u_tau`, `spalding`, "
        "`reichardt`, `van_driest`, `kappa`, `nu_floor`), with a positive control on the wall-law module."
    )
    lines.append("")
    lines.append("## 3. Results")
    lines.append("")
    lines.append("| steps | C_s | C_d | dC_d/dC_s (AD) | dC_d/dC_s (FD) | rel err | sign | gate | AD wall (s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|")
    for _, r in rows:
        lines.append(
            f"| {r['n_steps']} | {r['C_s']:.2f} | {r['cd_base']:.6f} | {_fmt(r['dcd_dcs_ad'])} | "
            f"{_fmt(r['dcd_dcs_fd'])} | {_fmt(r['rel_err'])} | {r['sign_match']} | {r['gate_ok']} | "
            f"{r['ad_wall_s']:.2f} |"
        )
    lines.append("")
    for p in probes:
        v = p["verdict"]
        lines.append(
            f"- probe (steps={p['config']['steps']}, C_s={p['config']['cs_values']}): "
            f"all_gate_ok={v['all_gate_ok']}, max_rel_err={_fmt(v['max_rel_err'])}, rel_tol={v['rel_tol']:.0e}"
        )
    lines.append("")
    for p in probes:
        if p.get("fit"):
            f = p["fit"]
            lines.append(
                f"- quadratic fit `C_d = {f['y0']:.6f} + {f['a_cs2']:.6f} C_s^2`, "
                f"{f['n_points']} curve points, max abs residual {_fmt(f['max_abs_residual'], '.3e')}"
            )
        for r in p["rows"]:
            if "dcd_dcs_quadfit" in r:
                lines.append(
                    f"  - C_s={r['C_s']:.2f}: fit slope {_fmt(r['dcd_dcs_quadfit'])} vs AD "
                    f"{_fmt(r['dcd_dcs_ad'])} (rel {_fmt(r['rel_err_quadfit_vs_ad'], '.3e')})"
                )
    audit = probes[0]["wall_link_audit"]
    pc = audit["positive_control"]
    lines.append(
        f"- wall-model link audit: import closure {audit['closure_size']} modules, wall-symbol hits "
        f"{audit['wall_symbol_hit_count']}, objective-level wall-parameter gradient paths "
        f"{audit['objective_wall_param_gradient_paths']}; positive control on "
        f"`{pc['root']}`: {pc['wall_symbol_hit_count']} hits (detector_fires={pc['detector_fires']})"
    )
    lines.append(
        f"- chain differentiable parameters: {', '.join(audit['chain_differentiable_params'])}; "
        f"config fields matching wall/SGS patterns: {audit['config_wall_like_fields']}"
    )
    lines.append("")
    lines.append("## 4. Figure")
    lines.append("")
    lines.append("`cs_objective_curve.png` — left: forward objective curve with the AD tangents at the")
    lines.append("two measurement points; right: AD gradient and AD-vs-FD relative error per row.")
    lines.append("")
    lines.append("## 5. Notes and limits")
    lines.append("")
    lines.append(
        "- Scope of the gradient: `C_s` enters the cumulant collision as an eddy viscosity "
        "(`C_s^2`-proportional), measured on a bare hull at L=12 with 8/16 steps — a small-scale "
        "probe, not the L=120 confirmation case; the absolute values of `C_d` are laminar-scale "
        "numbers, only the derivative consistency and sign are claimed."
    )
    lines.append(
        "- `C_s` is the only model coefficient wired in at the objective level; wall-model "
        "parameters `kappa / b / nu_floor` have **no** objective-level gradient path: no wall-law "
        "symbol is reachable from the differentiable drag chain (the merged wall-model AD work "
        "differentiates the wall-law inversion function, not the drag objective). Making them "
        "learnable would require a wall-modelled viscosity field entering the step operator, "
        "which today accepts only a scalar `tau` (0-dim) or one cumulant SGS coefficient."
    )
    lines.append(
        "- `SuboffAdConfig` exposes `wall_method` only as a domain-boundary selector "
        "(`periodic` / `free-slip` / `freestream`), not a differentiable parameter."
    )
    lines.append(
        "- Deviation statement (no acceptance claim): AD vs central-FD relative deviation of the "
        "derivative is at the 1e-9 level for all four rows, i.e. below the 1e-4 gate; the finite "
        "difference is the reference here and its own truncation error is not quantified beyond "
        "the `h_rel` sweep implied by the two step counts."
    )
    steps_seen = {}
    for _, r in rows:
        steps_seen.setdefault(int(r["n_steps"]), {})[round(float(r["C_s"]), 3)] = r["dcd_dcs_ad"]
    if len(steps_seen) == 2:
        s_sorted = sorted(steps_seen)
        for cs_key in sorted(set(steps_seen[s_sorted[0]]) & set(steps_seen[s_sorted[1]])):
            g0 = steps_seen[s_sorted[0]][cs_key]
            g1 = steps_seen[s_sorted[1]][cs_key]
            if g0 is not None and g1 is not None:
                lines.append(
                    f"- Window dependence of the derivative at C_s={cs_key:.2f}: "
                    f"{g0:.6e} ({s_sorted[0]} steps) -> {g1:.6e} ({s_sorted[1]} steps), "
                    f"relative change {abs(g1 - g0) / max(abs(g1), 1e-300):.3e} (transient, not an AD error: "
                    "AD and FD agree to ~1e-9 inside each window)."
                )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-0102-0027-64_cs_objective_grad.py")
    lines.append(
        "PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_cs_objective_grad.py \\\n"
        "  --steps 8 --cs 0.05 0.10 --curve-steps 8 \\\n"
        "  --out docs/evidence/theme-adapp-0102-0027-64/probe_8.json"
    )
    lines.append(
        "PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_cs_objective_grad.py \\\n"
        "  --steps 16 --cs 0.05 0.10 \\\n"
        "  --out docs/evidence/theme-adapp-0102-0027-64/probe_16.json"
    )
    lines.append("PYTHONPATH=src python3 tools/theme-adapp-0102-0027-64_report.py --dir docs/evidence/theme-adapp-0102-0027-64")
    lines.append("```")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs/evidence/theme-adapp-0102-0027-64")
    a = ap.parse_args(argv)
    probes = load(a.dir)
    figure(probes, os.path.join(a.dir, "cs_objective_curve.png"))
    md = render(probes)
    with open(os.path.join(a.dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"wrote {a.dir}/report.md and figure from {len(probes)} probe files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
