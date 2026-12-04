#!/usr/bin/env python3
"""Publish the m29947 progress report (figures embedded from report_payload.json)."""
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
body = json.loads((ROOT / "docs" / "m29947" / "report_payload.json").read_text())

login = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/auth/login",
    data=json.dumps({"username": "eco_admin", "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
)
tok = json.loads(urllib.request.urlopen(login, timeout=60).read())["access_token"]
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/tensor/reports",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
    method="POST",
)
try:
    out = json.loads(urllib.request.urlopen(req, timeout=180).read())
    print(json.dumps({k: out.get(k) for k in ("id", "title", "status", "scenario_key")}, ensure_ascii=False))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode()[:800])
