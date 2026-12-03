#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

def req(method, url, body=None, token=None):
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
st, d = req("GET", "http://127.0.0.1:8010/openapi.json", token=tok)
print("openapi", st)
if st == 200:
    paths = sorted(d.get("paths", {}).keys())
    for p in paths:
        if any(k in p for k in ("benchmark", "verdict", "maturity", "ledger", "case", "report", "mission")):
            print(" ", p)
