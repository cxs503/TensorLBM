#!/usr/bin/env python3
"""Simulate the maturity-gate judge() on verdict id=1189 (m29988 audit of m29970)."""
import json, subprocess, sys, importlib.util

spec = importlib.util.spec_from_file_location("mg", "/root/tp-agent/maturity_gate.py")
mg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg)

r = subprocess.run(["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
                    "-tA", "-c", "SELECT evidence FROM tensor_maturity_verdicts WHERE id=1189"],
                   capture_output=True, text=True)
ev = json.loads(r.stdout.strip())
gl, why = mg.judge(4, ev, "TensorLBM", 29988)
print("gate_level:", gl)
print("why:", why)
