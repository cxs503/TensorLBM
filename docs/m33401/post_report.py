#!/usr/bin/env python3
"""Login + POST the m33401 re-audit report to the Tensor API (no secrets in file)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

req = urllib.request.Request(
    base + "/login",
    data=json.dumps({"username": user, "password": pw}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.load(r).get("access_token", "") or get("token", "")
print("token_len:", len(token))

report = json.load(open("/tmp/report_m33401.json"))
req2 = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + token,
    },
    method="POST",
)
with urllib.request.urlopen(req2, timeout=60) as r:
    body = r.read().decode()
print("POST status:", r.status)
print(body[:400])
