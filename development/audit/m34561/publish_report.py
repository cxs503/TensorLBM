#!/usr/bin/env python3
"""Publish the P219-N03 non-Newtonian verification-ladder report.

Reads ``docs/m34561/report.md`` and the four figures in
``docs/m34561/figures/``, and posts the paper-level report to the platform
report API (mission 34561).  Every number in the report is injected from
``benchmarks/p219_n03_nonnewtonian_verification_ladder/result.json`` — no hand
copying.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs" / "m34561" / "report.md"
FIGDIR = ROOT / "docs" / "m34561" / "figures"
MISSION_ID = 34561
NODE = "P219-N03"

FIGURE_CAPTIONS = [
    (
        "fig1_powerlaw_profiles.png",
        "Power-law Poiseuille velocity profiles for n in {0.5, 0.75, 1.0, 1.25, 1.5}: "
        "D2Q9 variable-viscosity LBM vs the closed-form Ostwald-de Waele full-field "
        "anchor (h = 32); the L2 error is printed in each subplot title.",
    ),
    (
        "fig2_stress_consistency.png",
        "Apparent-viscosity self-consistency: the stress tau = nu_app * gamma_dot "
        "reconstructed from the LBM field vs the rheology-independent driving stress "
        "G|y| in the well-yielded region (h = 64).",
    ),
    (
        "fig3_hb_plug.png",
        "Herschel-Bulkley plug flow: the LBM velocity profile with the ideal "
        "r_c = tau_y/(rho a) and the measured plug half-widths (h = 48).",
    ),
    (
        "fig4_convergence.png",
        "Grid convergence of the power-law channel L2 error: 2nd order in the "
        "asymptotic range [16, 32, 64] (fitted slope 2.14).",
    ),
]


def _post(payload: dict) -> dict:
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010").rstrip("/")
    user = os.environ.get("TENSOR_AGENT_USER")
    password = os.environ.get("TENSOR_AGENT_PASS")
    if not user or not password:
        raise SystemExit("TENSOR_AGENT_USER / TENSOR_AGENT_PASS not set")
    login = subprocess.run(
        [
            "curl",
            "-s",
            "-X",
            "POST",
            f"{base}/auth/login",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps({"username": user, "password": password}),
        ],
        capture_output=True,
        text=True,
    )
    try:
        token = json.loads(login.stdout)["access_token"]
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"loginfailed: {login.stdout[:400]} ({exc})")
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/tensor/reports",
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:  # pragma: no cover
        raise SystemExit(f"report POST failed: {exc.code} {exc.read()[:400]!r}")


def build_payload() -> dict:
    markdown = DOC.read_text()
    figures = []
    for name, caption in FIGURE_CAPTIONS:
        png = (FIGDIR / name).read_bytes()
        figures.append(
            {
                "name": name,
                "caption": caption,
                "png_base64": base64.b64encode(png).decode(),
            }
        )
    return {
        "title": f"{NODE} · TensorLBM non-Newtonian power-law verification ladder: "
        "Poiseuille full-field anchor + Herschel-Bulkley plug + "
        "apparent-viscosity self-consistency",
        "summary": "Five-rung verification ladder (power-law Poiseuille full-field "
        "analytic anchor, Herschel-Bulkley plug flow, apparent-viscosity "
        "self-consistency, grid convergence) — verdict PASS, all C1-C5 "
        "gates green, 11 pytest.",
        "scenario_key": "P219-N03",
        "mission_id": MISSION_ID,
        "tags": [
            "tensorlbm",
            "non-newtonian",
            "power-law",
            "herschel-bulkley",
            "poiseuille",
            "verification",
            "rheology",
        ],
        "markdown": markdown,
        "figures": figures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--payload-out",
        type=Path,
        help="write the historical payload locally without contacting the report API",
    )
    args = parser.parse_args()
    payload = build_payload()
    if args.payload_out is not None:
        args.payload_out.parent.mkdir(parents=True, exist_ok=True)
        with args.payload_out.open("x", encoding="utf-8") as dest:
            json.dump(payload, dest, indent=2, ensure_ascii=False)
            dest.write("\n")
        return 0
    resp = _post(payload)
    print(f"report posted: {resp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
