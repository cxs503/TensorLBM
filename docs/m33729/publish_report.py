#!/usr/bin/env python3
"""Publish mission-33729 review report payload to the platform /tensor/reports.

    python3 docs/m33729/publish_report.py --payload /tmp/report_33729.json
"""
import argparse
import json
import os
import urllib.request


def _post(url, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as fh:
            return fh.status, fh.read().decode()
    except Exception as exc:  # noqa: BLE001
        body = ""
        if hasattr(exc, "read"):
            try:
                body = exc.read().decode()[:600]
            except Exception:  # noqa: BLE001
                body = ""
        return getattr(exc, "code", 0) or 0, f"{exc} {body}"[:600]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default="/tmp/report_33729.json")
    args = ap.parse_args()
    payload = json.loads(open(args.payload).read())
    kb = len(json.dumps(payload)) / 1024.0
    print(f"payload {kb:.1f} KB mission_id={payload.get('mission_id')}")
    if kb > 250:
        print("REFUSING: payload > 250 KB")
        return 2
    base = os.environ["TENSOR_API_BASE"].rstrip("/")
    st, body = _post(f"{base}/auth/login",
                     {"username": os.environ["TENSOR_AGENT_USER"],
                      "password": os.environ["TENSOR_AGENT_PASS"]})
    if st != 200:
        print("login failed", st, body)
        return 1
    token = json.loads(body)["access_token"]
    st, body = _post(f"{base}/tensor/reports", payload, token)
    print("report", st, body[:600])
    return 0 if st in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
