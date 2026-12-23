#!/usr/bin/env python
"""Run Color-Gradient validation suite."""
import sys
sys.path.insert(0, "src")

from tensorlbm.verification.color_gradient_validation import run_all_validations
import json

results = run_all_validations()
print(json.dumps(results, indent=2, default=str))
