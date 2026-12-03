#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}

st, d = req("POST", "/auth/login", {"username": USER, "password": PASS})
print("login", st, str(d)[:300])
tok = d.get("access_token", "")
if tok:
    with open("/tmp/m29530_token", "w") as f:
        f.write(tok)
    print("token saved, len", len(tok))
