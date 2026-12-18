#!/usr/bin/env python3
"""Submit the m32052 LBM-SPHERE-DRAG-SN-REFINED report to the tensor API.

Reads the report JSON (with base64-embedded figures) and POSTs it to
$TENSOR_API_BASE/tensor/reports.  Zero hand-copy: the report body is built
by build_report.py from the result JSONs.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")


def login() -> str:
    req = urllib.request.Request(
        f"{API}/auth/login",
        data=json.dumps({"username": USER, "password": PASS}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())["access_token"]


def main() -> None:
    report_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/report_32119.json"
    with open(report_path) as fh:
        report = json.load(fh)
    token = login()
    req = urllib.request.Request(
        f"{API}/tensor/reports",
        data=json.dumps(report).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        body = r.read()
        print(f"report POST {r.status}: {body[:200]}")


if __name__ == "__main__":
    main()
