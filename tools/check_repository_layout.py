#!/usr/bin/env python3
"""Check repository hygiene without importing the solver or changing files.

Checks tracked files and untracked, non-ignored files. Historical exceptions
are exact paths, not directory-wide exemptions. Ignored, untracked run outputs
are deliberately outside the check; force-added outputs are checked in CI.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

POLICY_PATH = "docs/architecture/repository_layout_policy.json"
MAX_FILE_BYTES = 5 * 1024 * 1024
GENERATED_ROOTS = {"runs", "runs_prop", "outputs"}
GENERATED_PARTS = {"__pycache__", "node_modules", ".venv", ".pytest_cache", ".ruff_cache"}
MODEL_SUFFIXES = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors"}
SOURCE_BACKUP_SUFFIXES = (".bak", ".orig", ".rej", "~")
MISSION_SOURCE_BACKUP_SUFFIX = re.compile(r"\.bak-m[0-9]+$")
PATH_LISTS = ("root_files", "legacy_root_files", "legacy_generated_files", "legacy_model_files")
REQUIRED_TEXT_PREFIXES = {
    "docs/architecture/target_repository_layout.md": "# TensorLBM target repository layout",
}
RETIRED_ROOT_DIRECTORIES = {
    ".audit",
    "BB",
    "TensorLBM",
    "_scratch",
    "artifacts",
    "audit",
    "audits",
    "cases",
    "configs",
    "demos",
    "drop_entry",
    "evidence",
    "experiments",
    "figures",
    "frontend-vue",
    "notebooks",
    "papers",
    "phase-field-entry",
    "raw",
    "references",
    "regression_rules",
    "runs",
    "teaching",
    "tmp",
    "work",
}
RETIRED_FILES = {
    "scripts/run_sixdof_rotation_validation.py",
    "scripts/run_lbm_weakly_compressible_campaign.py",
    "scripts/run_dg_verification.py",
    "scripts/plot_dg_verification.py",
    "scripts/verdict_dg_verification.py",
    "scripts/run_lbm_von_neumann_stability_campaign.py",
    "scripts/summarize_lbm_von_neumann_campaign.py",
    "scripts/run_gap_diff_boundary_grad.py",
    "scripts/plot_ci_gate_evidence.py",
    "scripts/verify_lbm_analytic_convergence.py",
    "scripts/recompute_mm_errors.py",
    "scripts/generate_acoustic_wave_figures.py",
    "scripts/generate_pore_scale_figures.py",
    "scripts/generate_cavity_artifacts.py",
    "scripts/assess_pressure_gradient_wall_channel.py",
    "scripts/assess_pressure_gradient_wall_mkm_dns.py",
    "scripts/verify_gap_pp2_ghia_anchor_inversion.py",
    "scripts/run_gap_pp2_lid_wall_diff.py",
    "scripts/verify_koerner2d_cpu.py",
    "scripts/measure_coexistence.py",
    "scripts/verify_spalding_wall_moments.py",
    "scripts/xval_figures.py",
    "scripts/run_two_layer_poiseuille_check.py",
    "scripts/gen_autograd_inverse_baseline.py",
    "scripts/pulse_metrics_probe.py",
    "scripts/diag_rb_spinup.py",
    "scripts/diag_dhc_spinup.py",
    "scripts/patch_thermal_dT.py",
    "scripts/patch_thermal_tests.py",
    "scripts/diag_stale_tensor.py",
    "scripts/diag_propeller_mask.py",
    "scripts/verify_vortex_identification.py",
    "scripts/diag_bfl_tau_chain.py",
    "scripts/diag_costheta_steady.py",
    "scripts/diag_cv_components.py",
    "scripts/diag_geo_r6_r8.py",
    "scripts/diag_ghost_outer_feed.py",
    "scripts/diag_ghost_sign.py",
    "scripts/diag_mem_links.py",
    "scripts/diag_momentum_audit.py",
    "scripts/diag_octree_freeze.py",
    "scripts/diag_octree_step.py",
    "scripts/diag_qfield_r6_r8.py",
    "scripts/diag_r6_r8_geometry.py",
    "scripts/diag_r6_r8_geometry2.py",
    "scripts/diag_r8_r6_deep.py",
    "scripts/diag_reflux_probe.py",
    "scripts/diag_shell_rings.py",
    "xval/DIFF_OSS_VS_TENSORLBM.md",
    "xval/xval_nebb_bodyforce_driver.py",
    "xval/xval_nebb_bodyforce_driver.json",
    "xval/oss_vivsim_d2q9_reference_m17963.json",
    "xval/REPORT_XVAL_NEBB_BODYFORCE.md",
    "scripts/build_h_theorem_report.py",
    "scripts/build_mhd_node_report.py",
    "scripts/build_p315w1_n04_report.py",
    "scripts/post_p83w2_n01_report.py",
    "scripts/post_report_p82w5_n04.py",
    "scripts/publish_in61_report.py",
    "xval/make_xval_figure.py",
    "scripts/post_poiseuille_order_report.py",
    "scripts/post_invariance_report.py",
    "scripts/p49n01_publish_report.py",
    "scripts/n10_publish_report.py",
    "scripts/fcm_report_payload.py",
    "scripts/_build_report_payload_p493.py",
    "scripts/post_curved_wall_report.py",
    "xval/xval_figure_b64.json",
    "scripts/audit_cavity_metric_geometry.py",
    "scripts/array_drag_reference_audit.py",
    "xval/xval_phasefield_mcmp_poiseuille.py",
    "xval/xval_fingering_dynamics.py",
    "scripts/publish_couette_2d_r2_report.py",
    "scripts/publish_thermal_report.py",
    "scripts/cht_publish_report.py",
    "scripts/de_a4_publish_report.py",
    "scripts/build_mission_report.py",
    "xval/xval_lbmconfig_single_point_config.py",
    "xval/DIFF_OSS_VS_TENSORLBM_PHASEFIELD_MCMP_POISEUILLE.md",
    "scripts/xval_cudaphasefield_not_pseudopot.py",
    "scripts/audit_m17668_figure.py",
    "scripts/audit_m17668_report.py",
    "scripts/digitize_martin_moyce.py",
    "scripts/make_demo_gif.py",
    "scripts/p482_n05_publish_report.py",
    "scripts/p482_n05_write_docs.py",
    "src/tensorlbm/dg_verification.py",
    "scripts/audit_m15891_mcmp_laplace.py",
    "scripts/audit_m14689.py",
    "scripts/post_report_m15044.py",
    "scripts/verdict_db_m15044.py",
    "scripts/de_nxt_diag_w1_report.py",
    "scripts/run_suboff_nested_compiled_reynolds_pilot.sh",
    "scripts/run_suboff_nested_l90_gradient_sgs_pilot.sh",
    "scripts/run_suboff_nested_v10_scaled_level.sh",
    "scripts/run_suboff_nested_v11_scaled_wall_level.sh",
    "scripts/run_suboff_nested_v13_mass_conservative_l90.sh",
    "scripts/run_suboff_nested_v16_aff8_allocation_probe.sh",
    "scripts/run_suboff_nested_v17_chunked_allocation_probe.sh",
    "scripts/run_suboff_nested_v20_l120_multigpu_allocation_probe.sh",
    "scripts/run_suboff_nested_v21_aff8_bounded_allocation_probe.sh",
    "scripts/run_suboff_nested_v22_compiled_allocation_probe.sh",
    "scripts/run_suboff_nested_v23_re200k_compiled_l90.sh",
    "scripts/run_suboff_nested_v24_compiled_long_l90.sh",
    "scripts/run_suboff_nested_v28_scaled_wall_allocation_probe.sh",
    "scripts/run_suboff_nested_v29_re200k_scaled_wall_l90.sh",
    "scripts/run_suboff_v6_equivalent_level.sh",
    "scripts/run_suboff_v7_equivalent_level.sh",
    "scripts/run_suboff_v8_equivalent_level.sh",
    "scripts/run_suboff_v9_equivalent_level.sh",
    "scripts/run_suboff_exact_weight_viscosity_certificates.sh",
    "scripts/run_suboff_high_re_viscosity_frontier.sh",
    "scripts/run_channel_r3_then_sphere_v9_r15.sh",
    "scripts/run_channel_then_mixed_pilot_then_sphere_r15.sh",
    "scripts/run_cylinder_v7_then_sphere_v9_r9.sh",
    "scripts/run_suboff_v30_then_sphere_v9_r12.sh",
    "scripts/run_nested_amr_multidevice_probe.sh",
    "scripts/run_suboff_v37_then_re2m.sh",
    "scripts/run_lbm_fluctuating_campaign.py",
    "scripts/p174_n07_verification.py",
    "scripts/p151w1_n04_cavitation_chain.py",
    "scripts/run_seakeeping_campaign.py",
    "scripts/p387w2_n05_two_level_gates.py",
    "scripts/m4_dd_validation.py",
    "scripts/p367seed_n08_propeller_ice_milling.py",
    "scripts/p41_w3_n03_campaign.py",
    "scripts/run_air_lubrication_frontier.py",
    "scripts/run_p381w1_n06_refreeze.py",
    "scripts/_launch_pipe.sh",
    "scripts/launch_sweep.sh",
    "scripts/theme-siteadapt-1231-2214-43_render_guide_table.py",
}
RETIRED_SECOND_LEVEL_DIRECTORIES = {
    ("docs", "claims"),
    ("docs", "audit_m18748"),
    ("docs", "audit_m17677"),
    ("xval", "XVAL-LBM-PESKIN-TENSOR-PRODUCT-STENCIL-MDF"),
    ("docs", "audit_m17835"),
    ("docs", "audit_m17592"),
    ("docs", "audit_m17636"),
    ("docs", "audit_m17888"),
    ("docs", "audit_m18096"),
    ("xval", "XVAL-LBM-SPARSE-LIST-BASED-AOS-LBM"),
    ("xval", "XVAL-LBM-RASTER-OBSTACLE-CORNER-CLASS-BOUNCE-BACK"),
    ("xval", "XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOT"),
    ("xval", "XVAL-LBM-NOT-APPLICABLE-PHASE-FIELD-NOT-PSEUDOPOTENTIAL"),
    ("xval", "XVAL-LBM-TRT-LAMBDA-MAGIC-TABLE-DRIVEN"),
    ("xval", "corotational_beam_newmark"),
    ("xval", "XVAL-LBM-PHASE-FIELD-ALLEN-CAHN-D3Q15-D3Q19"),
    ("src", "artifacts"),
    ("xval", "XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION"),
    ("xval", "XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION-BUDGET"),
    ("xval", "XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION-HOLDOUT"),
    ("xval", "XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTI"),
    ("xval", "XVAL-LBM-MASK-INDEXED-BOUNCEBACK"),
    ("xval", "XVAL-LBM-MOVING-WALL-HALFWAY-BB-D2Q9-BGK"),
    ("xval", "XVAL-LBM-MOVING-WALL-WALL-SHEAR-ME-D2Q9-BGK"),
    ("xval", "XVAL-LBM-REG-BC-NEQ-STRESS"),
    ("xval", "XVAL-LBM-REGULARISED-BC-NONEQUILIBRIUM-STRESS-REC"),
    ("xval", "xval_lbm_periodic_dpdx"),
    ("xval", "XVAL-LBM-SINGLE-PHASE-POISEUILLE-BASELINE-SKELETON"),
    ("xval", "XVAL-LBM-MOVING-WALL-HALFWAY-BB-FLOAT64"),
    ("xval", "XVAL-LBM-ADDEDMASS-KC-RESPONSE-ENVELOPE"),
    ("docs", "audit_m18222"),
    ("docs", "board_audit_m17590"),
    ("docs", "board_audit_m17642"),
    ("docs", "board-audit-m17965"),
    ("scripts", "verification"),
    ("scripts", "audit_m18430"),
    ("scripts", "w26_ghia"),
    ("benchmarks", "blasius_flat_plate_dev"),
    ("development", "idx"),
    ("scripts", "audit"),
    ("docs", "council"),
    ("scripts", "audit_runtest_r6"),
    ("scripts", "xval_yml_xml_pipeline"),
    ("docs", "history"),
    ("docs", "audit_m17877"),
    ("docs", "m23012"),
    ("docs", "m23039"),
    ("docs", "m23153"),
    ("benchmarks", "collision_operator_matrix"),
    ("docs", "m23170"),
    ("scripts", "data"),
    ("docs", "m23777"),
    ("docs", "m23124"),
    ("xval", "XVAL-LBM-YOUNG-LAPLACE-ANALYTIC-PLUS-DROPLET-CALI"),
    ("xval", "XVAL-LBM-TWO-PDF-PARTIAL-DENSITY-COLORGRADIENT"),
    ("docs", "m23233"),
    ("docs", "m24569"),
    ("xval", "XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION"),
    ("xval", "dam_break_slot_muscl2_local_hll_ssprk2"),
    ("scripts", "physics_ai"),
    ("docs", "smoke"),
    ("scripts", "maintenance"),
    ("scripts", "plotting"),
    ("models", "lbm"),
    ("models", "units"),
    ("xval", "XVAL-LBM-MCMP-CROSS-FORCE-OPERATOR-XVAL-SYMBOL-SP"),
    ("xval", "XVAL-LBM-MCMP-TWO-COMPONENT-CROSS-FORCE"),
    ("xval", "XVAL-LBM-SHAN-CHEN-MCMP-VELOCITY-MIXING"),
    ("xval", "model_matrix_ci_plus_coverage"),
    ("xval", "XVAL-LBM-R4-COEXISTENCE"),
    ("xval", "horizontal_survey_empty"),
    ("xval", "XVAL-LBM-SHAN-CHEN-MCMP-BARYCENTRIC-GUO"),
    ("xval", "XVAL-LBM-PENG-ROBINSON-PSEUDOPOTENTIAL"),
    ("xval", "XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT"),
    ("xval", "model_matrix_wall_axis"),
    ("xval", "mcmp_cross_force"),
    ("xval", "XVAL-LBM-SHAN-CHEN-MCMP-TAU-MIXED-VELOCITY"),
    ("scripts", "sdaa"),
    ("xval", "XVAL-LBM-MODEL-DIR-AS-BUILD-AND-CI-UNIT"),
    ("scripts", "in25_t6"),
    ("xval", "fill_gradient_normal"),
    ("xval", "edt_two_segment_geometry_tag_compression"),
    ("xval", "XVAL-LBM-SPARSE-SUBLIST-NEIGHBOR-LIST"),
    ("xval", "XVAL-LBM-PURE-FUNCTION-FSI-FIXED-POINT"),
    ("xval", "XVAL-LBM-CAVITY"),
    ("xval", "fluctuating_lbm_ghost_modes"),
    ("scripts", "p387w2_n04_sphere_force"),
    ("xval", "XVAL-LBM-TWO-CONSERVATION-ZOUHE-WITH-CHEMICAL-POT"),
    ("scripts", "p399w2_n04_curved_force"),
    ("xval", "XVAL-LBM-PF-EOS-MAXWELL-HIGH-DENSITY-RATIO"),
    ("xval", "aitken_underrelaxation_life"),
    ("xval", "ludwig_fe_stress"),
    ("xval", "lbmconfig_single_point"),
    ("xval", "XVAL-LBM-STATIC-IMMERSED-MARKER-OBSTACLES"),
    ("xval", "no_mcmp_two_phase_only"),
    ("xval", "component_protocol_codegen"),
    ("xval", "XVAL-LBM-MPI-1D-SLAB-UNPACKED-HALO-TESTALL-OVERLA"),
    ("xval", "XVAL-LBM-LAX-PPERMUTE-PERIODIC-HALO"),
    ("xval", "cupy_dropin_no_kernel_fusion"),
    ("xval", "XVAL-LBM-MAXREGCOUNT-PINNED-BEFORE-TUNING"),
    ("xval", "XVAL-LBM-AKAI2018-GEOMETRICAL-WETTING-ROTATION-R6"),
    ("xval", "fused_kernel_type_selector"),
    ("xval", "XVAL-LBM-PORTER-EXPLICIT-FORCING-4TH-ORDER"),
    ("xval", "XVAL-LBM-SHAN-CHEN-MCMP-PSI-FIELD"),
    ("xval", "XVAL-LBM-LAYERED-POISEUILLE-ANALYTIC-INLET"),
    ("xval", "XVAL-LBM-IBM-EPSILON-GRAM-IMPLICIT-CORRECTION"),
    ("xval", "life_geometry_config"),
    ("xval", "XVAL-LBM-TERNARY-DOUBLE-WELL-WITH-HARMONIC-LAMBDA"),
    ("xval", "XVAL-LBM-MCMP-TWO-LATTICE-SHAN-CHEN"),
    ("xval", "XVAL-LBM-FREE-ENERGY-LBM-ANALYTIC-YOUNG-LAPLACE-D"),
    ("xval", "XVAL-LBM-SHAN-CHEN-EDM-LYCETT-LUO"),
    ("xval", "XVAL-LBM-SHAN-CHEN-EDM-LYCETT-LUO-R2"),
    ("xval", "XVAL-LBM-LINEAR-INTERPOLATED-BB"),
    ("xval", "XVAL-LBM-COMPRESSED-FLUID-NODE-NEIGHBOUR-TABLE"),
    ("docs", "audit_m17013"),
    ("docs", "audit_m17514"),
    ("docs", "audit_m18098"),
    ("xval", "XVAL-LBM-SPECTRAL-SAFFMAN-TAYLOR-INTEGRATING-FACT"),
    ("xval", "XVAL-LBM-SPECTRAL-SAFFMAN-TAYLOR-INTEGRATING-FACTOR"),
    ("xval", "XVAL-LBM-FREE-ENERGY-BINARY-EQUILIBRIUM-PRESSURE"),
    ("benchmarks", "xval_free_energy_binary_equilibrium"),
    ("xval", "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS-R4"),
    ("xval", "round2_method_selection_3d"),
    ("xval", "oracle_minimal_d2q9_fs"),
    ("xval", "mass_exchange_selector"),
    ("docs", "audit_m18218"),
    ("docs", "audit_m20976"),
    ("docs", "board_audit_m16351"),
    ("xval", "XVAL-LBM-THUEREY-VOF-MASS-EXCHANGE"),
    ("xval", "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS-R5"),
    ("xval", "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS-R3"),
    ("xval", "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS"),
    ("xval", "XVAL-LBM-PYTEST-BASELINE-REFERENCE"),
    ("xval", "XVAL-LBM-WALL-ORIENTATION-CONTACT-ANGLE"),
    ("xval", "XVAL-LBM-EXAMPLE-PER-MAIN-ANTIPATTERN"),
    ("xval", "XVAL-LBM-NO-BEM-CP-REPO-IN-OSS-INVENTORY"),
    ("xval", "XVAL-LBM-NO-DEM-REPO-IN-OSS-INVENTORY"),
    ("xval", "fused_push_pull_aa_pattern"),
    ("xval", "XVAL-LBM-SHARED-MEMORY-STREAMING-WARP-SHIFT"),
    ("xval", "XVAL-LBM-VOXEL-IMGPROC-POROSITY-REPORT"),
    ("xval", "gitlab_ci_staged_gates"),
    ("docs", "tk-e2e"),
    ("docs", "audit-m20183"),
    ("docs", "audit_m18753"),
    ("docs", "audit_m21631"),
    ("xval", "XVAL-LBM-INSTRUCTION-DSL-TESTS-SH"),
    ("docs", "board-audit-m15884"),
    ("docs", "de_intel"),
    ("docs", "audit_m16237"),
    ("docs", "audit_m17596"),
    ("docs", "m23014"),
    ("docs", "m28104"),
    ("docs", "audit_m17851"),
    ("docs", "audit_m17741"),
}


def validate_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid policy path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value or value == ".":
        raise ValueError(f"Policy paths must be normalized repository-relative paths: {value!r}")
    return value


def load_policy(path: Path) -> dict:
    policy = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(policy, dict) or policy.get("schema_version") not in (1, 2):
        raise ValueError("Expected repository layout policy schema_version 1 or 2")
    path_lists = PATH_LISTS
    if policy["schema_version"] == 2:
        path_lists += ("root_directories",)
        if "historical_checkouts" in policy:
            path_lists += ("historical_checkouts",)
        if "legacy_audit_files" in policy:
            path_lists += ("legacy_audit_files",)
    expected = {"schema_version", "baseline_revision", "large_files", *path_lists}
    if set(policy) != expected:
        raise ValueError(f"Expected policy keys: {sorted(expected)}")
    for key in path_lists:
        values = policy[key]
        if not isinstance(values, list):
            raise ValueError(f"{key} must be a list")
        paths = [validate_path(value) for value in values]
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate paths in {key}")
        if key == "legacy_audit_files" and any(not p.startswith("audits/") for p in paths):
            raise ValueError("Legacy audit paths must be under audits/")
        if key in {"root_files", "legacy_root_files", "root_directories"} and any(
            "/" in p for p in paths
        ):
            raise ValueError(f"{key} may only contain top-level names")
    if set(policy["root_files"]) & set(policy["legacy_root_files"]):
        raise ValueError("Canonical and legacy root files must not overlap")
    if policy["schema_version"] == 2:
        restored = set(policy["root_directories"]) & RETIRED_ROOT_DIRECTORIES
        if restored:
            raise ValueError(
                "Retired root directories may not be restored through policy edits: "
                + ", ".join(sorted(restored))
            )
    if not isinstance(policy["large_files"], dict):
        raise ValueError("large_files must map exact paths to reviewed byte ceilings")
    for name, limit in policy["large_files"].items():
        validate_path(name)
        if type(limit) is not int or limit <= MAX_FILE_BYTES:
            raise ValueError(f"Invalid large-file byte ceiling for {name}")
    if not isinstance(policy["baseline_revision"], str) or not policy["baseline_revision"]:
        raise ValueError("baseline_revision must identify the original inventory")
    return policy


def candidate_files(repo: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return sorted(set(result.stdout.decode("utf-8", errors="surrogateescape").split("\0")) - {""})


def is_generated(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return (
        parts[0] in GENERATED_ROOTS
        or bool(set(parts[:-1]) & GENERATED_PARTS)
        or parts[:2] == ("artifacts", "runs")
        or parts[:3] == ("development", "archived", "historical_runs")
        or parts[:3] == ("app", "frontend-vue", "dist")
        or parts[0] in {"build", "dist"}
    )


def is_source_backup(name: str) -> bool:
    path = PurePosixPath(name)
    return path.parts[:1] == ("src",) and (
        path.name.endswith(SOURCE_BACKUP_SUFFIXES)
        or MISSION_SOURCE_BACKUP_SUFFIX.search(path.name) is not None
    )


def check_files(repo: Path, names: list[str], policy: dict) -> list[str]:
    failures = []
    roots = set(policy["root_files"]) | set(policy["legacy_root_files"])
    generated = set(policy["legacy_generated_files"])
    models = set(policy["legacy_model_files"])
    allowed_dirs = set(policy.get("root_directories", ()))
    legacy_audits = set(policy.get("legacy_audit_files", ()))
    if "historical_checkouts" in policy:
        known = set(policy["historical_checkouts"])
        tracked = set(names)
        checkout_roots = set()
        for name in names:
            if name.endswith("/.github/workflows/ci.yml"):
                checkout = name.removesuffix("/.github/workflows/ci.yml")
                if f"{checkout}/CITATION.cff" in tracked:
                    checkout_roots.add(checkout)
            elif name.endswith("/pyproject.toml"):
                checkout = name.removesuffix("/pyproject.toml")
                if f"{checkout}/src/tensorlbm/__init__.py" in tracked:
                    checkout_roots.add(checkout)
        for checkout in sorted(checkout_roots - known):
            failures.append(f"nested-checkout: {checkout}/ — review the source and archive mapping")
    unexpected_dirs = set()
    for name in names:
        path = repo / name
        try:
            # lstat avoids following symlinks outside the checkout.
            size = path.lstat().st_size
        except FileNotFoundError:
            # A tracked deletion in the working tree is not a new violation.
            continue
        required_prefix = REQUIRED_TEXT_PREFIXES.get(name)
        if required_prefix is not None:
            try:
                text = path.read_text(encoding="utf-8", errors="strict")
            except UnicodeDecodeError:
                failures.append(
                    f"text-encoding: {name} — expected strict UTF-8 architecture documentation"
                )
            else:
                if not text.startswith(required_prefix):
                    failures.append(
                        f"text-contract: {name} — expected heading {required_prefix!r}"
                    )
        if "/" not in name and name not in roots:
            failures.append(
                f"root-file: {name} — choose an owned directory or review the root policy"
            )
        directory, separator, _ = name.partition("/")
        if separator and policy["schema_version"] == 2 and directory not in allowed_dirs:
            unexpected_dirs.add(directory)
        if name in RETIRED_FILES:
            failures.append(f"retired-file: {name} — use the mapped path")
        parts = PurePosixPath(name).parts
        if parts[-1] == ".tok":
            failures.append(f"credential-cache: {name} — keep authentication material outside Git")
        if tuple(parts[:2]) in RETIRED_SECOND_LEVEL_DIRECTORIES:
            failures.append(
                f"retired-directory: {'/'.join(parts[:2])}/ — "
                "use the mapped development or canonical documentation path"
            )
        if directory == "audits" and "legacy_audit_files" in policy and name not in legacy_audits:
            failures.append(
                f"legacy-audit: {name} — place new mission records under development/audit/"
            )
        if is_generated(name) and name not in generated:
            failures.append(f"generated-file: {name} — keep raw outputs out of Git")
        if PurePosixPath(name).suffix.lower() in MODEL_SUFFIXES and name not in models:
            failures.append(
                f"model-file: {name} — use a versioned external artifact with a checksum"
            )
        if is_source_backup(name):
            failures.append(
                f"source-backup: {name} — keep one authoritative source file and archive snapshots under development/"
            )
        ceiling = policy["large_files"].get(name, MAX_FILE_BYTES)
        if size > ceiling:
            failures.append(f"large-file: {name} — {size} bytes exceeds reviewed ceiling {ceiling}")
    for directory in sorted(unexpected_dirs):
        failures.append(f"root-directory: {directory}/ — use an existing area or review the policy")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        policy = load_policy(repo / POLICY_PATH)
        names = candidate_files(repo)
        failures = check_files(repo, names, policy)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Repository layout check could not complete: {exc}")
        return 2
    if failures:
        print("Repository layout violations:")
        for failure in failures:
            print(f"  {failure}")
        print("Do not regenerate exceptions to hide new findings; request a policy review.")
        return 1
    print(f"Repository layout OK ({len(names)} candidate paths; historical exceptions retained).")
    print(
        "This check is not numerical validation, a full artifact inventory, or migration approval."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
