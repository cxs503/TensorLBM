"""X340 — CI-friendly gates for the zero-shared audit of the X335 fast-path C_T repair (m37821).

Reuses the verification tool's functions (no re-implementation) and asserts the predeclared
gates. Run:  PYTHONPATH=$PWD/src python -m pytest tools/suboff_accuracy/x340_test_verify_x335.py -v

Predeclared gates (from the claim):
  G1  normalisation identity rel <= 1e-12 and old-basis bias == -13.862 % (to 1e-6).
  G2  semantic repair vs independent analytic reference rel <= 1e-12 (all 8 rows).
  G3  AD path: dC_T/dfx rel <= 1e-12 and normalisation dC_T/dr_over_l == 0.
  G4  >= 5 of the new mutation/boundary probes captured.
  G5  (documented limitation, asserted as a fact) the two embedded X335 diffs are NOT
      machine-applicable (git apply --check rc != 0) — finding X340-F1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x340_verify_x335 import (  # noqa: E402
    v1_identity,
    v2_diff_applicability,
    v3_semantic_repair,
    v5_ad_path,
    v6_new_probes,
)


def test_g1_identity():
    v = v1_identity()
    assert v["gate_rel_1e-12"] is True
    assert v["gate_old_bias_matches_minus_13_862"] is True
    assert v["new_over_old_rel_diff"] <= 1e-12


def test_g2_semantic_repair():
    v = v3_semantic_repair()
    assert v["gate_rel_1e-12"] is True
    assert v["max_repaired_vs_reference_rel_diff"] <= 1e-12
    assert v["L_scaling_invariant"] is True
    assert len(v["rows"]) == 8


def test_g3_ad_path():
    v = v5_ad_path()
    assert v["torch_available"] is True
    assert v["gate_dC_T_dfx_rel_1e-12"] is True
    assert v["gate_dr_zero"] is True
    assert v["force_path_graph_connected"] is True


def test_g4_new_probes():
    v = v6_new_probes()
    assert v["n_captured"] >= 5
    assert v["gate_ge5_captured"] is True


def test_g5_embedded_diffs_not_machine_applicable():
    # Finding X340-F1: the embedded "minimal diffs" are illustrative, not valid unified diffs.
    v = v2_diff_applicability()
    for name in ("DIFF_SUBOFF_FAST_CPU", "DIFF_SUBOFF_AD"):
        assert v[name]["present"] is True
        assert v[name]["git_apply_check_ok"] is False, (
            f"{name} unexpectedly applied cleanly; X340-F1 may be stale"
        )
