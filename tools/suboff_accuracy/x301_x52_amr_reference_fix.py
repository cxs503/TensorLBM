"""X301 — Q6-X52 residual fix proposal: BARE_HULL fail-closed guard for
SuboffAMRWallModelConfig.ct_reference.

Defect (pinned by X52, residual registered by X291 audit 2026-12-31T11:22:06Z):
the dataclass ``SuboffAMRWallModelConfig`` in
``src/tensorlbm/suboff_amr_wallmodel_runner.py`` defaults to
``ct_reference = 0.003667`` — the AFF-8 (fully appended hull) anchor — and
``validate()`` has no BARE_HULL fail-closed guard.  A bare-hull (AFF-1) run
that forgets to set ``ct_reference`` silently inherits the AFF-8 anchor
(0.003667 vs the AFF-1 anchor 0.003142, a +16.7% systematic offset in the
reported deviation).

Deliverable (new files only, no existing file modified):
  * ``FIX_DIFF`` — minimal unified diff (8 inserted lines, 0 deletions) adding
    the fail-closed guard to ``validate()``.
  * ``apply_fix(source)`` — deterministic applier (unique-anchor insertion).
  * ``validate_fixed(config)`` — standalone reimplementation of the fixed
    ``validate()`` (all original checks + the guard) for counterexample replay.
  * ``selfcheck()`` — binds FIX_DIFF to the current file state, dry-applies,
    compiles, and replays the 7 pre-declared counterexamples.

Usage:
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x301_x52_amr_reference_fix.py --selfcheck
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sys

SRC_PATH = "src/tensorlbm/suboff_amr_wallmodel_runner.py"
# Binding: SHA-256 of the current-main file this FIX_DIFF was built against.
SRC_SHA256 = "2e1125e7b77793aca48635db2d45d3c2eae999961b10b0e66dca0abd74b26daf"

AFF8_CT_REFERENCE = 0.003667  # fully appended hull (AFF-8) anchor
AFF1_CT_REFERENCE = 0.003142  # bare hull (AFF-1) anchor, Table 14 configuration 1

ANCHOR_LINE = '            raise ValueError("unsupported hull_type")\n'

GUARD_LINES = [
    "        if (\n",
    '            self.hull_type.upper() == "BARE_HULL"\n',
    "            and self.ct_reference == 0.003667\n",
    "        ):\n",
    "            raise ValueError(\n",
    '                "BARE_HULL run must set an explicit AFF-1 ct_reference; "\n',
    '                "the dataclass default 0.003667 is the AFF-8 (full hull) anchor"\n',
    "            )\n",
]

FIX_DIFF = """--- a/src/tensorlbm/suboff_amr_wallmodel_runner.py
+++ b/src/tensorlbm/suboff_amr_wallmodel_runner.py
@@ -243,6 +243,14 @@
     def validate(self) -> None:
         if self.hull_type.upper() not in {"BARE_HULL", "WITH_SAIL", "FULL"}:
             raise ValueError("unsupported hull_type")
+        if (
+            self.hull_type.upper() == "BARE_HULL"
+            and self.ct_reference == 0.003667
+        ):
+            raise ValueError(
+                "BARE_HULL run must set an explicit AFF-1 ct_reference; "
+                "the dataclass default 0.003667 is the AFF-8 (full hull) anchor"
+            )
         if self.mesh_source not in {"suboff", "gradient", "hybrid"}:
             raise ValueError("unsupported mesh_source")
         if self.wall_law not in {"log", "reichardt", "musker"}:
"""


def apply_fix(source: str) -> str:
    """Insert the guard after the unique anchor line; fail closed otherwise."""
    lines = source.splitlines(keepends=True)
    idxs = [i for i, l in enumerate(lines) if l == ANCHOR_LINE]
    if len(idxs) != 1:
        raise ValueError(
            f"anchor line found {len(idxs)} times; refusing to apply (fail-closed)"
        )
    i = idxs[0]
    return "".join(lines[: i + 1] + GUARD_LINES + lines[i + 1 :])


def fix_diff(source: str) -> str:
    """Unified diff between the current source and the fixed source."""
    lines = source.splitlines(keepends=True)
    fixed = apply_fix(source).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            lines,
            fixed,
            fromfile="a/" + SRC_PATH,
            tofile="b/" + SRC_PATH,
            lineterm="\n",
        )
    )


def validate_fixed(config) -> None:
    """Standalone reimplementation of the FIXED validate().

    Body is the original validate() of SuboffAMRWallModelConfig with the
    BARE_HULL fail-closed guard inserted after the hull_type check.  Takes any
    object exposing the config attributes (duck-typed on purpose so the replay
    does not depend on the unfixed module).
    """
    if config.hull_type.upper() not in {"BARE_HULL", "WITH_SAIL", "FULL"}:
        raise ValueError("unsupported hull_type")
    if (
        config.hull_type.upper() == "BARE_HULL"
        and config.ct_reference == AFF8_CT_REFERENCE
    ):
        raise ValueError(
            "BARE_HULL run must set an explicit AFF-1 ct_reference; "
            "the dataclass default 0.003667 is the AFF-8 (full hull) anchor"
        )
    if config.mesh_source not in {"suboff", "gradient", "hybrid"}:
        raise ValueError("unsupported mesh_source")
    if config.wall_law not in {"log", "reichardt", "musker"}:
        raise ValueError("unsupported wall law")
    if config.wall_mode not in {"stationary", "wall_model_slip", "spalding_exchange"}:
        raise ValueError("unsupported wall mode")
    if config.levels not in (1, 2):
        raise ValueError("levels must be 1 (L1-only) or 2 (nested L2)")
    if config.solid_handling not in {"marine_bounce", "flatplate_where"}:
        raise ValueError("unsupported solid_handling")
    if config.seal_solid_mode not in {"full", "eroded_core"}:
        raise ValueError("seal_solid_mode must be 'full' or 'eroded_core'")
    if config.seal_erode_passes < 1:
        raise ValueError("seal_erode_passes must be >= 1")
    if config.observer_mode not in {"legacy", "full_step"}:
        raise ValueError("observer_mode must be 'legacy' or 'full_step'")
    if not 0 <= config.warmup_steps < config.steps:
        raise ValueError("invalid averaging window")
    if config.l1_wall_margin < 2 or config.l1_wake_cells < 0:
        raise ValueError("l1 margins out of range")
    if config.l2_wall_margin_l1_cells < 2:
        raise ValueError("l2 margin must be >= 2 L1 cells")
    if not 0.0 <= config.smagorinsky_cs < 0.5:
        raise ValueError("smagorinsky_cs must lie in [0,0.5)")
    if not 0.0 < config.lattice_speed < 0.15:
        raise ValueError("lattice_speed must lie in (0,0.15)")
    if config.reynolds <= 0.0 or config.resolved_reynolds <= 0.0:
        raise ValueError("Reynolds numbers must be positive")
    if config.resume and not config.checkpoint_path:
        raise ValueError("resume requires checkpoint_path")
    devices = config.device_per_level if config.device_per_level else (config.device,)
    if len(set(devices)) != 1:
        raise ValueError(
            "Phase 0 single-card rule: device_per_level must name one "
            "device for every level (multi-GPU level split is design-only)"
        )


def _replay(configs: dict) -> dict:
    """Replay pre-declared configs through old (module) and fixed gates."""
    from tensorlbm.suboff_amr_wallmodel_runner import SuboffAMRWallModelConfig

    out = {}
    for name, kwargs in configs.items():
        cfg = SuboffAMRWallModelConfig(**kwargs)
        old_raised = fixed_raised = False
        try:
            cfg.validate()
        except ValueError:
            old_raised = True
        try:
            validate_fixed(cfg)
        except ValueError:
            fixed_raised = True
        out[name] = {
            "kwargs": kwargs,
            "ct_reference": cfg.ct_reference,
            "old_validate_raises": old_raised,
            "fixed_validate_raises": fixed_raised,
        }
    return out


COUNTEREXAMPLES = {
    # pre-declared in prereg/X301.json (falsification set)
    "bare_hull_default_reference": {"hull_type": "BARE_HULL"},
    "bare_hull_explicit_aff8": {"hull_type": "BARE_HULL", "ct_reference": AFF8_CT_REFERENCE},
    "bare_hull_case_insensitive": {"hull_type": "bare_hull"},
    "bare_hull_aff1_reference": {"hull_type": "BARE_HULL", "ct_reference": AFF1_CT_REFERENCE},
    "full_default_reference": {},
    "with_sail_default_reference": {"hull_type": "WITH_SAIL"},
    "invalid_hull_type": {"hull_type": "BARE"},
    # original-check preservation controls
    "invalid_mesh_source": {"mesh_source": "other"},
    "invalid_levels": {"levels": 3},
    "invalid_averaging_window": {"warmup_steps": 20000, "steps": 12000},
}

EXPECTED = {
    "bare_hull_default_reference": (False, True),
    "bare_hull_explicit_aff8": (False, True),
    "bare_hull_case_insensitive": (False, True),
    "bare_hull_aff1_reference": (False, False),
    "full_default_reference": (False, False),
    "with_sail_default_reference": (False, False),
    "invalid_hull_type": (True, True),
    "invalid_mesh_source": (True, True),
    "invalid_levels": (True, True),
    "invalid_averaging_window": (True, True),
}


def selfcheck() -> dict:
    src = open(SRC_PATH, encoding="utf-8").read()
    sha = hashlib.sha256(src.encode()).hexdigest()
    fixed = apply_fix(src)
    compile(fixed, "fixed_suboff_amr_wallmodel_runner", "exec")
    replay = _replay(COUNTEREXAMPLES)
    mismatches = {
        name: {
            "expected_old_raises": exp[0],
            "expected_fixed_raises": exp[1],
            "actual": replay[name],
        }
        for name, exp in EXPECTED.items()
        if (replay[name]["old_validate_raises"], replay[name]["fixed_validate_raises"]) != exp
    }
    bare = [
        n
        for n in (
            "bare_hull_default_reference",
            "bare_hull_explicit_aff8",
            "bare_hull_case_insensitive",
        )
    ]
    return {
        "src_sha256": sha,
        "src_sha256_bound": sha == SRC_SHA256,
        "fix_diff_matches_stored": fix_diff(src) == FIX_DIFF,
        "fixed_source_compiles": True,
        "guard_lines_inserted": len(GUARD_LINES),
        "bare_hull_counterexamples_rejected_by_fixed": sum(
            1 for n in bare if replay[n]["fixed_validate_raises"]
        ),
        "bare_hull_counterexamples_rejected_by_old": sum(
            1 for n in bare if replay[n]["old_validate_raises"]
        ),
        "expected_mismatches": mismatches,
        "selfcheck_pass": sha == SRC_SHA256
        and fix_diff(src) == FIX_DIFF
        and not mismatches,
        "replay": replay,
    }


def main(argv: list[str]) -> int:
    if "--selfcheck" in argv:
        print(json.dumps(selfcheck(), ensure_ascii=False, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
