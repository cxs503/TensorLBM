#!/usr/bin/env python3
"""m29552: login + POST audit report (payload at /tmp/report_m29552.json)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"]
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
token = d.get("access_token") or d.get("token")
print("login ok, token_len:", len(token or ""))

payload = json.load(open("/tmp/report_m29552.json"))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload, ensure_ascii=False).encode(),
    headers={
        "Authorization": "Bearer " + token,
        "Content-Type": "application/json",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    out = json.load(r)
print("report POST status:", r.status)
print(json.dumps(out, ensure_ascii=False)[:400])
