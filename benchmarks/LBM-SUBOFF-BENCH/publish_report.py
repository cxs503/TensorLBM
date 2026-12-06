#!/usr/bin/env python3
"""Publish the LBM-SUBOFF-BENCH report to the TensorPlatform report API.

The markdown body and every figure are taken from the machine artifacts
(docs/m30437/REPORT.md + benchmarks/LBM-SUBOFF-BENCH/figures/*.png) - no hand copy.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]
CASE = REPO / "benchmarks/LBM-SUBOFF-BENCH"
FIG = CASE / "figures"

CAPTIONS = {
    "fig1_ct_vs_speed.png": "SUBOFF bare hull (S0/AFF-1): measured total-resistance coefficient vs the TensorLBM LES result and the ITTC-1957 friction line",
    "fig2_error_bars.png": "per-anchor M1 error against the pre-declared 5 % / 15 % / 3 % gates (symlog axis)",
    "fig3_field_midplane.png": "streamwise velocity on the hull mid-plane at the last step (machine-dumped macroscopic field)",
    "fig4_geometry_and_reference.png": "left: geometry gate G1 deviations vs their bands; right: four independent recomputation paths of the bare-hull C_T",
}


def login(base: str, user: str, password: str) -> str:
    req = urllib.request.Request(
        f"{base}/auth/login",
        data=json.dumps({"username": user, "password": password}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        blob = json.loads(r.read().decode())
    return blob.get("access_token") or blob.get("token") or json.dumps(blob)[:200]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-md", default="docs/m30437/REPORT.md")
    ap.add_argument(
        "--base", default=os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
    )
    ap.add_argument("--mission-id", type=int, default=30437)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    markdown = (REPO / args.report_md).read_text()
    # the platform renders the figures from the `figures` array; repo-relative image
    # links would not resolve there, so they are replaced by their captions
    import re as _re

    markdown = _re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", markdown)
    verdict = json.loads((CASE / "verdict.json").read_text())
    results = json.loads((CASE / "results.json").read_text())

    figures = []
    for png in sorted(FIG.glob("*.png")):
        figures.append(
            {
                "name": png.name,
                "caption": CAPTIONS.get(png.name, png.name),
                "png_base64": base64.b64encode(png.read_bytes()).decode(),
            }
        )

    summary = (
        f"LBM-SUBOFF-BENCH: SUBOFF bare hull (S0/AFF-1) total-resistance benchmark on TensorLBM. "
        f"Verdict {verdict['overall']}. Geometry gate G1 PASS (Cb dev "
        f"{results['geometry_gate']['rows']['Cb']['dev_pct']:.3f} %, L/D dev "
        f"{results['geometry_gate']['rows']['L_over_D']['dev_pct']:.3f} %, WSA dev "
        f"{results['geometry_gate']['rows']['WSA_m2']['dev_pct']:.3f} %); four-path reference recomputation spread "
        f"{results['reference_recomputation']['G2_max_spread_pct']:.4f} %; per-anchor C_T errors "
        + ", ".join(
            f"{a['run_id']}: {a['err_pct']:+.2f} %"
            for a in verdict["criteria"]["M1_primary_anchor_error"]["per_anchor"]
        )
        + ". All numbers are injected from benchmarks/LBM-SUBOFF-BENCH/results.json (zero hand-copy)."
    )

    payload = {
        "title": "LBM-SUBOFF-BENCH: SUBOFF bare-hull (S0) resistance benchmark on TensorLBM - PASS/FAIL adjudication",
        "summary": summary,
        "scenario_key": "LBM-SUBOFF-BENCH",
        "mission_id": args.mission_id,
        "tags": [
            "TensorLBM",
            "benchmark",
            "SUBOFF",
            "resistance",
            "benchmark专项",
            "对标吸收",
            "honest-FAIL",
        ],
        "markdown": markdown,
        "figures": figures,
    }
    blob = json.dumps(payload, ensure_ascii=False).encode()
    print(
        json.dumps(
            {
                "payload_bytes": len(blob),
                "n_figures": len(figures),
                "figure_bytes": {f["name"]: len(f["png_base64"]) for f in figures},
            },
            ensure_ascii=False,
        )
    )
    if args.dry_run:
        (pathlib.Path("/tmp/report_payload.json")).write_bytes(blob)
        return 0
    token = login(args.base, os.environ["TENSOR_AGENT_USER"], os.environ["TENSOR_AGENT_PASS"])
    req = urllib.request.Request(
        f"{args.base}/tensor/reports",
        data=blob,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = r.read().decode()
            print(out[:2000])
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:2000])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
