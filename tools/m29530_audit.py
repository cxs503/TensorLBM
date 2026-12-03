#!/usr/bin/env python3
"""m29530 交差审计 m23039 (LBM-P0-COLLISION) 取证"""
import json, os, sys, urllib.request, urllib.error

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

def main():
    action = sys.argv[1]
    tok = open("/tmp/m29530_token").read().strip()
    if action == "mission":
        st, d = req("GET", "/tensor/missions/23039", token=tok)
        print("status", st)
        with open("/tmp/m23039_mission.json", "w") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        print(json.dumps(d, ensure_ascii=False, indent=1)[:9000])
    elif action == "reports":
        st, d = req("GET", "/tensor/reports?mission_id=23039", token=tok)
        print("status", st)
        items = d.get("items") if isinstance(d, dict) and "items" in d else (d if isinstance(d, list) else [d])
        for it in items:
            print("REPORT id=%s title=%s" % (it.get("id"), it.get("title")))
            print("  scenario=%s mission=%s tags=%s" % (it.get("scenario_key"), it.get("mission_id"), it.get("tags")))
            md = it.get("markdown") or ""
            print("  md_len=%d" % len(md))
            with open("/tmp/m23039_report_%s.md" % it.get("id"), "w") as f:
                f.write(md)
    elif action == "bench":
        st, d = req("GET", "/tensor/benchmark_cases?anchor_slug=LBM-P0-COLLISION", token=tok)
        print("status", st)
        print(json.dumps(d, ensure_ascii=False, indent=1)[:5000])

if __name__ == "__main__":
    main()
