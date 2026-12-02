#!/usr/bin/env python3
"""m29199: 交差审计 m23004 (XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION)"""
import json, os, sys, urllib.request

BASE = os.environ["TENSOR_API_BASE"]
tok = json.load(open("/tmp/m29199_login.json"))["access_token"]

def api(path, method="GET", body=None):
    req = urllib.request.Request(BASE + path, method=method,
        headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

out = {}
st, d = api("/tensor/missions/23004")
out["mission_23004"] = {"status": st, "data": d}
json.dump(out, open("/tmp/m29199_m23004.json", "w"), ensure_ascii=False, indent=1)
print("mission fetch:", st)
print(json.dumps(d, ensure_ascii=False)[:3000])
