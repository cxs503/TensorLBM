#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}

tok = open("/tmp/m29530_token").read().strip()

# full report record
st, d = req("GET", "/tensor/reports/20772", token=tok)
print("report 20772 status", st)
print(json.dumps(d, ensure_ascii=False, indent=1)[:3000])

# find benchmark endpoints
st, d = req("GET", "/openapi.json", token=tok)
print("openapi", st)
if st == 200:
    paths = sorted(d.get("paths", {}).keys())
    for p in paths:
        if any(k in p for k in ("benchmark", "verdict", "maturity", "ledger", "case")):
            print(" ", p)
