#!/usr/bin/env python3
"""Publish the LBM-COUPETTE-LINEAR R2 (mission 33728) report to the platform.

Reads the report payload built by ``docs/m33728/make_report.py`` (zero hand-copy
numbers; figures base64-embedded) and posts it to ``/tensor/reports``.

    TENSOR_API_BASE=... TENSOR_AGENT_USER=... TENSOR_AGENT_PASS=... \\
        python3 scripts/publish_couette_linear_report.py [--payload /tmp/report.json] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request


def _post(url: str, payload: dict, token: str | None = None) -> tuple[int, str]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as fh:
            return fh.status, fh.read().decode()
    except Exception as exc:  # noqa: BLE001 - surface the server body
        body = ""
        if hasattr(exc, "read"):
            try:
                body = exc.read().decode()[:600]
            except Exception:  # noqa: BLE001
                body = ""
        return getattr(exc, "code", 0) or 0, f"{exc} {body}"[:600]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default="/tmp/report.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    payload = json.loads(open(args.payload).read())
    size_kb = len(json.dumps(payload)) / 1024.0
    print(
        f"payload {args.payload}: {size_kb:.1f} KB, mission_id={payload.get('mission_id')}, "
        f"figures={[f['name'] for f in payload.get('figures', [])]}"
    )
    if size_kb > 250:
        print("REFUSING: payload > 250 KB (platform report store silently rejects large payloads)")
        return 2
    if args.dry_run:
        return 0

    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    status, body = _post(
        f"{base}/auth/login",
        {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]},
    )
    if status != 200:
        print("login failed", status, body)
        return 1
    token = json.loads(body)["access_token"]
    status, body = _post(f"{base}/tensor/reports", payload, token)
    print("report", status, body[:400])
    return 0 if status in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
