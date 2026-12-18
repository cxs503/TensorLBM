#!/usr/bin/env python3
"""Login to the platform and post the R2 report (mission 31639)."""

import json
import os
import sys
import urllib.request
from pathlib import Path

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")

# 1) login
req = urllib.request.Request(
    BASE + "/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        tok = json.loads(r.read().decode())["access_token"]
except Exception as e:
    # fall back to the cached token
    cached = Path("/root/tp-agent/_tok.txt").read_text().strip()
    print("login failed, using cached token:", e, file=sys.stderr)
    tok = cached

# 2) post report
report = json.loads(Path("/tmp/report_m31639.json").read_text())
req = urllib.request.Request(
    BASE + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read().decode()
        print("POST /tensor/reports ->", r.status, body[:300])
except Exception as e:
    print("report post failed:", e, file=sys.stderr)
    try:
        print(e.read().decode()[:500])
    except Exception:
        pass
    sys.exit(1)
