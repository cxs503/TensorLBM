#!/usr/bin/env python3
"""Publish the H2 paper-level progress report to the platform report API."""

from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

TITLE = "[锚点=LBM-SUBOFF-BENCH] suboff-acc H2: wall treatment and viscosity-floor sensitivity at Re=1.2e7 - resolve the 19x Ct swing (nu_floor x resolution x wall-model ladder with stationarity tests) and identify the mechanism"
API_TITLE = "[锚点=LBM-SUBOFF-BENCH] suboff-acc H2: wall treatment and viscosity-floor sensitivity at Re=1.2e7 - resolve the 19x Ct swing"


def _post(base: str, path: str, payload: dict, token: str | None = None) -> dict:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--markdown", required=True)
    ap.add_argument("--fig-dir", required=True)
    args = ap.parse_args(argv)

    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    login = _post(base, "/auth/login", {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]})
    token = login.get("access_token") or login.get("token") or ""
    if not token:
        raise SystemExit("login failed")

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    markdown = Path(args.markdown).read_text(encoding="utf-8")
    if TITLE not in markdown:
        markdown = f"# {TITLE}\n\n" + markdown
    figures = []
    for fig in summary.get("figures", []):
        path = Path(args.fig_dir) / fig["name"]
        if not path.exists():
            continue
        figures.append(
            {
                "name": fig["name"],
                "caption": fig["caption"],
                "png_base64": base64.b64encode(path.read_bytes()).decode(),
            }
        )

    disposition = summary.get("mechanism", {}).get("disposition", "inconclusive")
    comparisons = summary.get("comparisons", {})
    if not summary.get("rows"):
        headline = "BLOCKED — H2 production runs did not return result bundles; archived evidence and preregistration are retained."
    elif disposition == "inconclusive":
        headline = "HONEST-FAIL — H2 returned production evidence but no predeclared mechanism rule was cleanly satisfied."
    else:
        headline = f"DONE — H2 mechanism disposition: {disposition}; wall-model endpoint ratio={comparisons.get('wall_model_ratio_nf05_over_nf2')}, pure-bounce-back ratio={comparisons.get('pure_bounceback_ratio_nf05_over_nf1')}."

    report = {
        "title": API_TITLE,
        "summary": TITLE + "\n" + headline,
        "scenario_key": "LBM-SUBOFF-BENCH",
        "mission_id": "35947",
        "tags": ["SUBOFF", "H2", "wall-model", "viscosity-floor", "stationarity", "LBM-SUBOFF-BENCH"],
        "markdown": markdown,
        "figures": figures,
    }
    payload_bytes = len(json.dumps(report).encode())
    if payload_bytes > 240 * 1024:
        markdown += "\n\nFigure payload note: one or more auxiliary curves were omitted from the API payload to respect the report size limit; the complete report and figure files remain in the worktree evidence bundle.\n"
        while figures and len(json.dumps(report).encode()) > 240 * 1024:
            figures.pop()
        report["markdown"] = markdown
        report["figures"] = figures
    result = _post(base, "/tensor/reports", report, token)
    print(json.dumps({"published": True, "response": result, "payload_bytes": len(json.dumps(report).encode()), "figures": len(figures)}, ensure_ascii=False)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
