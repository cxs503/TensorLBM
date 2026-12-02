#!/usr/bin/env python3
import json, urllib.request, urllib.error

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
B = "http://127.0.0.1:8010/api/v1"

for path in [
    "/tensor/bench/evaluations?anchor_slug=LBM-P0-COLLISION",
    "/tensor/bench/evaluations?mission_id=23039",
    "/tensor/bench/results?anchor_slug=LBM-P0-COLLISION",
    "/tensor/bench/results?mission_id=23039",
    "/tensor/bench/l4-verdict/23039",
]:
    st, d = req("GET", B + path, token=tok)
    print("==", path, "->", st)
    print(json.dumps(d, ensure_ascii=False)[:1500])
    print()
