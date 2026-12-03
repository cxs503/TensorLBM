#!/usr/bin/env python3
"""Login + POST the mission report (avoids shell-quoting of credentials)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    d = json.load(r)
tok = d.get("access_token") or d.get("token")
if not tok:
    raise SystemExit(f"login failed: {d}")

rep = json.load(open("/tmp/report.json"))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(rep).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    out = r.read().decode()
print("HTTP", r.status)
print(out[:800])
