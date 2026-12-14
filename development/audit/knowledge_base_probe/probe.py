"""Archived TensorPlatform knowledge-base probe using environment credentials."""

import json
import os
import urllib.request

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")


def req(path, method="GET", body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            return f.status, json.loads(f.read().decode())
    except (OSError, ValueError) as exc:
        return "ERR", {"error": type(exc).__name__}


def main() -> int:
    user = os.environ.get("TENSOR_AGENT_USER")
    password = os.environ.get("TENSOR_AGENT_PASS")
    if not user or not password:
        print("Set TENSOR_AGENT_USER and TENSOR_AGENT_PASS.")
        return 2

    st, d = req("/auth/login", "POST", {"username": user, "password": password})
    print("login", st)
    tok = None
    if isinstance(d, dict):
        tok = d.get("access_token") or d.get("token") or (d.get("data") or {}).get("access_token")
    if tok:
        for p in [
            "/knowledge_base/capabilities?q=free_surface",
            "/knowledge_base/search?q=fill%20level%20reconstruct",
            "/oss_solutions?q=walberla",
        ]:
            s, dd = req(p, token=tok)
            print("==", p, s)
            print(json.dumps(dd, ensure_ascii=False)[:2000])
    return 0 if tok else 1


if __name__ == "__main__":
    raise SystemExit(main())
