"""Exercise the public registry command against tracked repository assets."""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkRegistryTests(unittest.TestCase):
    def registry(self, *args):
        result = subprocess.check_output(
            [sys.executable, "tools/benchmark_registry.py", *args],
            cwd=ROOT,
        )
        return json.loads(result)["cases"]

    def before_xval_root_retirement(self, path):
        """Return bytes as recorded by ledgers that predate root retirement."""
        data = (ROOT / path).read_bytes()
        compatibility = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/mpi-ghost-r2-post-xval-compatibility-2026-12-19.json"
            ).read_text()
        )
        for entry in compatibility["entries"]:
            if entry["path"] != str(path):
                continue
            for edit in reversed(entry["edits"]):
                data = data.replace(edit["new_text"].encode(), edit["old_text"].encode())
        receipt = json.loads(
            (ROOT / "docs/architecture/migrations/xval-root-retirement-2026-12-19.json").read_text()
        )
        for edit in receipt["file_specific_path_rewrites"]:
            if edit["path"] == str(path):
                data = data.replace(edit["new_path"].encode(), edit["old_path"].encode())
        edits = receipt["path_edits"] + receipt["content_path_rewrites"]
        for edit in reversed(edits):
            data = data.replace(edit["new_path"].encode(), edit["old_path"].encode())
        return data

    def test_mpi_r2_post_xval_compatibility_chain(self):
        ledger_path = (
            "docs/architecture/migrations/mpi-ghost-r2-post-xval-compatibility-2026-12-19.json"
        )
        ledger = json.loads((ROOT / ledger_path).read_text())
        self.assertEqual(ledger["verification"]["scientific_acceptance"], "not_evaluated")
        self.assertFalse(ledger["verification"]["scientific_replay"])

        for entry in ledger["entries"]:
            current = (ROOT / entry["path"]).read_bytes()
            self.assertEqual(len(current), entry["after"]["size_bytes"])
            self.assertEqual(hashlib.sha256(current).hexdigest(), entry["after"]["sha256"])
            blob = f"blob {len(current)}\0".encode() + current
            self.assertEqual(hashlib.sha1(blob).hexdigest(), entry["after"]["git_blob"])

            previous = current
            for edit in reversed(entry["edits"]):
                self.assertEqual(previous.count(edit["new_text"].encode()), edit["count"])
                previous = previous.replace(edit["new_text"].encode(), edit["old_text"].encode())
            self.assertEqual(len(previous), entry["before"]["size_bytes"])
            self.assertEqual(hashlib.sha256(previous).hexdigest(), entry["before"]["sha256"])
            blob = f"blob {len(previous)}\0".encode() + previous
            self.assertEqual(hashlib.sha1(blob).hexdigest(), entry["before"]["git_blob"])

        case = self.registry("--case", "xval:mpi_ghost_exchange_reference")[0]
        self.assertIn(ledger_path, case["variants"][0]["evidence"])
        for entry in ledger["entries"]:
            path = entry["path"]
            completed = subprocess.run(
                [sys.executable, path, "--help"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("usage:", completed.stdout)

    def test_published_manuals_and_archive_verdicts(self):
        records = self.registry("--json")
        self.assertEqual(len({row["id"] for row in records}), len(records))
        self.assertEqual(sum(bool(row["tutorial"]) for row in records), 35)
        self.assertEqual(sum("pdf" in row["tutorial"] for row in records), 33)
        self.assertTrue(all(row["current_acceptance"] == "not_evaluated" for row in records))

    def test_offline_mm_recomputation_and_historical_figures_are_discoverable(self):
        (record,) = self.registry("--case", "benchmarks/pending/dam_break_recompute_mm.json")
        self.assertEqual(record["id"], "campaign:dam_break_mm_reference_recomputation")
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        self.assertEqual(len(record["variants"][0]["reference_files"]), 6)
        self.assertEqual(
            record["variants"][0]["results"], ["benchmarks/pending/dam_break_recompute_mm.json"]
        )
        (record,) = self.registry("--case", "docs/pore_scale_flow/verification_report.md")
        self.assertEqual(record["id"], "campaign:pore_scale_flow_history")
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        self.assertEqual(sum(p.endswith(".png") for p in record["variants"][0]["evidence"]), 6)
        (record,) = self.registry("--case", "campaign:cavity_lattice_comparison_history")
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        self.assertEqual(sum(p.endswith(".png") for p in record["variants"][0]["evidence"]), 3)
        (record,) = self.registry(
            "--case",
            "benchmarks/verified/acoustics/evidence/migration-replay-2026-12-02/acoustic_wave_1d_comparison.png",
        )
        self.assertEqual(record["id"], "acoustics")
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_reference_assessors_and_distinct_lid_wall_histories_are_discoverable(self):
        (record,) = self.registry("--case", "campaign:pressure_gradient_wall_reference_history")
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        variant = record["variants"][0]
        self.assertIn(
            "benchmarks/pressure_gradient_wall_reference_history/assess_pressure_gradient_wall_mkm_dns.py",
            variant["source"],
        )
        self.assertIn("src/tensorlbm/data/mkm1999/chan180.means", variant["reference_files"])
        self.assertEqual(len(variant["results"]), 3)
        for case, manual in (
            (
                "xval:ghia_external_anchor_inversion_history",
                "docs/GAP_PP_2_LID_WALL_DIFF_ANCHOR_INVERSION.md",
            ),
            ("xval:lid_wall_diff_same_chain_history", "docs/GAP_PP_2_LID_WALL_DIFF.md"),
        ):
            (record,) = self.registry("--case", manual)
            self.assertEqual(record["id"], case)
            self.assertEqual(record["current_acceptance"], "not_evaluated")
            self.assertEqual(record["cross_validation"]["evidence_state"], "historical_incomplete")
            self.assertEqual(record["variants"][0]["results"], [])
            self.assertEqual(
                sum(
                    "/migration-replay-2026-12-01/" in p for p in record["variants"][0]["evidence"]
                ),
                2,
            )

    def test_historical_wall_moment_and_converter_figures_are_discoverable(self):
        for case, manual in (
            (
                "campaign:spalding_wall_moment_audit_history",
                "docs/spalding_wall_moment_balance_2026-11-03.md",
            ),
            ("xval:lbt_converter_history", "docs/xval_lbt_converter_report.md"),
        ):
            (record,) = self.registry("--case", manual)
            self.assertEqual(record["id"], case)
            self.assertEqual(record["current_acceptance"], "not_evaluated")
            variant = record["variants"][0]
            self.assertIn(manual, variant["documentation"])
            if case.startswith("xval:"):
                self.assertEqual(variant["results"], [])
                self.assertEqual(
                    record["cross_validation"]["evidence_state"], "historical_incomplete"
                )
                self.assertEqual(
                    record["cross_validation"]["historical_evidence_gap"][
                        "missing_original_results"
                    ],
                    ["artifacts/xval_lbt_converter/xval_report.json"],
                )
                self.assertEqual(sum(x.endswith(".png") for x in variant["evidence"]), 3)
            else:
                (result,) = variant["results"]
                self.assertIn("/migration-replay-2026-12-01/moments.json", result)
                self.assertEqual(sum(x.endswith(".png") for x in variant["evidence"]), 1)

    def test_vortex_analytic_runner_and_actual_migration_outputs_are_searchable(self):
        (record,) = self.registry("--case", "campaign:vortex_identification_analytic")
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        variant = record["variants"][0]
        prefix = "benchmarks/vortex_identification_analytic"
        self.assertIn(prefix + "/verify_vortex_identification.py", variant["source"])
        self.assertNotIn("scripts/verify_vortex_identification.py", variant["source"])
        self.assertIn("docs/vortex_identification_verification.md", variant["documentation"])
        (table,) = variant["results"]
        payload = json.loads((ROOT / table).read_text())
        self.assertTrue(payload["acceptance"]["pass"])
        self.assertEqual(payload["acceptance"]["threshold"], 0.03)
        self.assertLess(payload["acceptance"]["q_linf_rel_at_n128"], 0.03)
        for filename in ("fig1_q_field_profiles.png", "fig2_convergence.png"):
            self.assertIn(
                prefix + "/evidence/migration-replay-2026-12-01/" + filename, variant["evidence"]
            )
        (record,) = self.registry("--case", "campaign:octree_sphere_drag_history")
        self.assertIn(
            "development/verification/octree-sphere-diagnostics/diag_stale_tensor.py",
            record["variants"][0]["source"],
        )
        self.assertNotIn("scripts/diag_stale_tensor.py", record["variants"][0]["source"])

    def test_sphere_r3_cuda_record_and_cpu_audit_have_distinct_roles(self):
        directory = "benchmarks/LBM-SPHERE-DRAG-SN-R3"
        ledger = "docs/architecture/migrations/sphere-r3-evidence-reconciliation-2026-12-28.json"
        (case,) = self.registry("--case", "campaign:LBM-SPHERE-DRAG-SN-R3")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        metadata = case["standalone_campaign"]["criteria"]
        self.assertEqual(metadata["specified_cpu_rerun"], "not_completed")
        (assets,) = case["variants"]
        self.assertIn(f"{directory}/results.json", assets["results"])
        self.assertIn(f"{directory}/cd_history.json", assets["results"])
        self.assertIn(f"{directory}/audit.json", assets["evidence"])
        self.assertIn(f"{directory}/verdict.json", assets["evidence"])
        self.assertIn(ledger, assets["evidence"])
        receipt = json.loads((ROOT / ledger).read_bytes())
        for original in receipt["preserved_originals"]:
            self.assertEqual(
                hashlib.sha256((ROOT / original["path"]).read_bytes()).hexdigest(),
                original["sha256"],
            )
        results = json.loads((ROOT / directory / "results.json").read_bytes())
        history = json.loads((ROOT / directory / "cd_history.json").read_bytes())["history"]
        config = json.loads((ROOT / directory / "case.json").read_bytes())
        specification = f"{directory}/spec.json"
        self.assertIn(specification, assets["config"])
        spec = json.loads((ROOT / specification).read_bytes())
        self.assertEqual(spec, {key: config[key] for key in spec})
        window = max(1, int(len(history) * config["params"]["sample_window_frac"]))
        tail = history[-window:]
        self.assertEqual(results["device"], "cuda")
        self.assertEqual((len(history), window), (results["n_samples"], results["n_window"]))
        self.assertAlmostEqual(statistics.mean(row["cd"] for row in tail), results["Cd"])
        self.assertAlmostEqual(statistics.mean(row["fx"] for row in tail), results["Fx_avg"])
        self.assertEqual(receipt["current_scientific_acceptance"], "not_evaluated")
        self.assertEqual(receipt["specified_cpu_rerun"], "not_completed")

    def test_historical_engineering_receipts_have_exact_owners_without_promotion(self):
        ledger = json.loads(
            (
                ROOT / "docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json"
            ).read_text()
        )
        records = {r["id"]: r for r in self.registry("--json")}
        index = json.loads(
            subprocess.check_output(
                [sys.executable, "tools/benchmark_registry.py", "--evidence-index"],
                cwd=ROOT,
            )
        )
        by_path = {asset["path"]: asset for asset in index["assets"]}
        self.assertEqual(len(ledger["entries"]), 141)
        self.assertEqual(len(ledger["new_case_ids"]), 11)
        for cid in ledger["new_case_ids"]:
            self.assertEqual(records[cid]["current_acceptance"], "not_evaluated")
        x119 = json.loads(
            (ROOT / "benchmarks/suboff_x119_confirmation_budget/static-replay.json").read_text()
        )
        runtime_path = "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"
        (runtime_input,) = (
            asset for asset in x119["checked_assets"] if asset["path"] == runtime_path
        )
        self.assertEqual(x119["disposition"]["scientific_acceptance"], "not_evaluated")
        assigned = non_benchmark = 0
        for row in ledger["entries"]:
            path = row["path"]
            with self.subTest(path=path):
                payload = (ROOT / path).read_bytes()
                self.assertEqual(len(payload), row["size_bytes"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), row["original_sha256"])
                if path.endswith(".json"):
                    raw = json.loads(payload)
                    self.assertEqual(raw.get("status"), row["recorded_status"])
                    self.assertEqual(
                        raw.get("physical_validation"), row["recorded_physical_validation"]
                    )
                asset = by_path[path]
                self.assertEqual(asset["git_oid"], row["original_git_blob"])
                self.assertEqual(asset["git_mode"], row["git_mode"])
                links = {link["case_id"]: link["roles"] for link in asset["case_links"]}
                expected_roles = dict(row["case_roles"])
                if path == runtime_path:
                    self.assertEqual(runtime_input["git_blob"], row["original_git_blob"])
                    self.assertEqual(runtime_input["sha256"], row["original_sha256"])
                    self.assertEqual(runtime_input["size_bytes"], row["size_bytes"])
                    self.assertEqual(
                        records[x119["case_id"]]["current_acceptance"], "not_evaluated"
                    )
                    expected_roles[x119["case_id"]] = "evidence"
                self.assertEqual(set(links), set(expected_roles))
                for cid, role in expected_roles.items():
                    self.assertIn(role, links[cid])
                    self.assertIn(path, records[cid]["variants"][0][role])
                if row["case_roles"]:
                    assigned += 1
                else:
                    non_benchmark += 1
                    self.assertIn("CI quarantine", row["non_benchmark_reason"])
        self.assertEqual((assigned, non_benchmark), (140, 1))
        unassigned = [
            asset["path"]
            for asset in index["assets"]
            if asset["path"].startswith("docs/evidence/")
            and not asset["directory_case_ids"]
            and not asset["case_links"]
        ]
        intake = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/benchmark-registry-unassigned-intake-2027-01-01.json"
            ).read_text()
        )
        self.assertEqual(intake["scientific_acceptance"], "not_evaluated")
        pending = {row["path"]: row for row in intake["entries"]}
        self.assertEqual(len(pending), len(intake["entries"]))
        self.assertEqual(
            set(unassigned), {"docs/evidence/ci-quarantine-burndown-r1.json"} | set(pending)
        )
        for path, row in pending.items():
            self.assertEqual(by_path[path]["git_oid"], row["git_blob"])
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), row["sha256"])
        replay = ledger["checkpoint_runtime_replay"]
        for row in replay["assets"]:
            payload = (ROOT / row["path"]).read_bytes()
            self.assertEqual(len(payload), row["size_bytes"])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), row["sha256"])
        receipt_path = next(
            row["path"] for row in replay["assets"] if row["path"].endswith(".json")
        )
        receipt = json.loads((ROOT / receipt_path).read_text())
        self.assertEqual(receipt["transitions"]["total_pairs"], 25)
        self.assertEqual(receipt["transitions"]["agreement_pct"], 100.0)
        self.assertTrue(receipt["resume_parity"]["final_population_bit_identical"])
        self.assertEqual(receipt["resume_parity"]["max_abs_population_diff"], 0.0)
        self.assertEqual(ledger["scientific_acceptance"], "not_evaluated")

    def test_octree_drag_history_has_searchable_candidate_and_rejected_receipts(self):
        case_id = "campaign:octree_sphere_drag_history"
        (record,) = self.registry("--case", case_id)
        self.assertEqual(record["current_acceptance"], "not_evaluated")
        variant = record["variants"][0]
        self.assertEqual(len(variant["results"]), 5)
        status_by_path = {
            path: json.loads((ROOT / path).read_text())["status"] for path in variant["results"]
        }
        self.assertEqual(status_by_path["docs/evidence/octree-p3-final-r2.json"], "admitted")
        self.assertEqual(
            status_by_path["docs/evidence/octree-r10-current-geometry-4k-rejected-r1.json"],
            "rejected",
        )
        self.assertEqual(
            status_by_path["docs/evidence/octree-dmax2-highre-development-r1.json"],
            "development_stable_not_physically_accepted",
        )
        for path in variant["results"]:
            (found,) = self.registry("--case", path)
            self.assertEqual(found["id"], case_id)
        self.assertIn(
            "docs/octree_integrated_cd_investigation_20260922.md", variant["documentation"]
        )
        self.assertIn(
            "development/verification/octree-sphere-diagnostics/diag_bfl_tau_chain.py",
            variant["source"],
        )
        self.assertIn("scripts/diag_ghost_hosts.py", variant["source"])

    def test_bitwise_and_capillary_cases_expose_archived_reports_without_promotion(self):
        (bitwise,) = self.registry("--case", "campaign:xval_bitwise_refdata")
        variant = bitwise["variants"][0]
        self.assertIn("development/audit/m17718/REPORT.md", variant["documentation"])
        self.assertIn("docs/audit_m17718.md", variant["documentation"])
        self.assertIn(
            "benchmarks/xval_bitwise_refdata/refdata/d2q9_bitwise_v1.json",
            variant["reference_files"],
        )
        self.assertIn("benchmarks/xval_bitwise_refdata/result.json", variant["results"])
        self.assertEqual(bitwise["current_acceptance"], "not_evaluated")
        (capillary,) = self.registry("--case", "benchmarks/case_pool/capillary_rise")
        variant = capillary["variants"][0]
        self.assertIn("development/audit/m15893/M15893_BOARD_AUDIT.md", variant["documentation"])
        self.assertIn(
            "development/audit/m15893/repro/artifacts/jurin_closed_box.json", variant["evidence"]
        )
        self.assertIn(
            "benchmarks/case_pool/capillary_rise/artifacts/jurin_closed_box.json",
            variant["results"],
        )
        self.assertEqual(capillary["current_acceptance"], "not_evaluated")

    def test_sparse_and_raster_archives_have_searchable_evidence(self):
        for name, result, figure in (
            ("sparse_list_aos", "round2_d3q19/results.json", "poiseuille_profile.png"),
            ("raster_corner_class", "results.json", "fig1_fields.png"),
        ):
            with self.subTest(case=name):
                (record,) = self.registry("--case", f"xval:{name}")
                variant = record["variants"][0]
                archive = f"development/verification/{name}"
                self.assertIn(f"{archive}/{result}", variant["results"])
                self.assertIn(f"{archive}/figures/{figure}", variant["evidence"])
                self.assertIn(f"{archive}/README.md", variant["documentation"])
                self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_historical_wetting_and_compressed_production_keep_original_gates(self):
        records = self.registry("--json")
        by_id = {row["id"]: row for row in records}
        akai = by_id["campaign:xval_akai2018_wetting_rotation"]
        self.assertNotIn("campaign:xval_akai2018_wetting", by_id)
        av = akai["variants"][0]
        prefix = "benchmarks/xval_akai2018_wetting"
        self.assertIn(f"{prefix}/analytic_verification.json", av["results"])
        for arm in ("ctl60", "gk30", "gk60", "gk60_R10", "gk60_b090", "gk90"):
            path = f"{prefix}/out_{arm}/results.json"
            self.assertIn(path, av["results"])
            archived = json.loads((ROOT / path).read_text())["results"][arm]
            self.assertFalse(archived["pass_15pct"])
        wetting = by_id["campaign:xval_openlbmpm_wetting"]
        wv = wetting["variants"][0]
        for arm in ("cot60", "ctl60"):
            path = f"benchmarks/xval_openlbmpm_wetting/results_{arm}.json"
            self.assertIn(path, wv["results"])
            archived = json.loads((ROOT / path).read_text())
            self.assertFalse(archived["gate_pass_capgeom"])
        self.assertIn("docs/figures/r3_bounceback_map_evidence.png", wv["evidence"])
        self.assertIn("benchmarks/xval_openlbmpm_wetting/figures.json", wv["evidence"])
        compressed = by_id["xval:compressed_fluid_node_table"]
        criteria = compressed["cross_validation"]["criteria"]
        self.assertEqual(criteria["primary_analytic_error_percent_strictly_below"], 15)
        self.assertEqual(
            criteria["historical_production_followup"][
                "physics_absolute_error_percent_strictly_below"
            ],
            3,
        )
        for row in (akai, wetting, compressed):
            self.assertEqual(row["current_acceptance"], "not_evaluated")
        path = "benchmarks/xval_compressed_node_table_prod/results.json"
        self.assertIn(path, compressed["variants"][0]["results"])
        owners = [
            row["id"]
            for row in records
            if any(path in v.get("results", []) for v in row["variants"])
        ]
        self.assertEqual(owners, ["xval:compressed_fluid_node_table"])

        ledger_path = (
            "docs/architecture/migrations/wetting-and-production-evidence-index-2026-11-28.json"
        )
        ledger = json.loads((ROOT / ledger_path).read_text())
        self.assertEqual(
            ledger["top_level_directories_before"], ledger["top_level_directories_after"]
        )
        self.assertEqual(ledger["scientific_acceptance"], "not_evaluated")
        for entry in ledger["entries"]:
            self.assertEqual(entry["old_path"], entry["new_path"])
            self.assertTrue(entry["byte_identical"])
            self.assertEqual(entry["original_sha256"], entry["current_sha256"])
            if entry["old_path"].endswith((".json", ".npy", ".png", ".txt")):
                data = (ROOT / entry["new_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["original_sha256"])

    def test_relocated_kovasznay_runners_and_norberg_reference_are_searchable(self):
        (kovasznay,) = self.registry("--case", "benchmarks/verified/kovasznay_2d")
        directory = "benchmarks/verified/kovasznay_2d"
        variant = next(item for item in kovasznay["variants"] if item["path"] == directory)
        self.assertIn(f"{directory}/run.py", variant["source"])
        self.assertIn(f"{directory}/reproduction/run.py", variant["source"])
        self.assertIn(f"{directory}/reproduction/RESULTS.md", variant["documentation"])

        (norberg,) = self.registry("--case", "benchmarks/pending/square_cylinder_norberg")
        self.assertIn(
            "benchmarks/pending/square_cylinder_norberg/refs/norberg1993.json",
            norberg["variants"][0]["reference_files"],
        )
        self.assertEqual(norberg["current_acceptance"], "not_evaluated")

    def test_mcmp_archives_keep_distinct_protocols_and_results(self):
        (force,) = self.registry("--case", "xval:mcmp_cross_force")
        self.assertEqual(force["current_acceptance"], "not_evaluated")
        evidence = force["variants"][0]
        for path in (
            "development/verification/mcmp_cross_force_operator/artifacts/xval_results.json",
            "development/verification/mcmp_two_component_cross_force/artifacts/summary.json",
        ):
            self.assertIn(path, evidence["results"])
        self.assertIn(
            "development/audit/xval_mcmp_cross_force_m18289/refs/operators.py",
            evidence["reference_files"],
        )
        (velocity,) = self.registry("--case", "xval:mcmp_velocity_mixing")
        self.assertEqual(velocity["current_acceptance"], "not_evaluated")
        self.assertIn(
            "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py",
            velocity["variants"][0]["reference_files"],
        )

    def test_fused_streaming_archive_retains_case_ownership(self):
        case_path = "benchmarks/verified/fused_push_pull_aa_pattern"
        (record,) = self.registry("--case", case_path)
        evidence = next(
            variant["evidence"] for variant in record["variants"] if variant["path"] == case_path
        )
        archive = f"{case_path}/evidence/m17839"
        for item in ("result.json", "ref/PROVENANCE.json", "run.py", "figures/index.json"):
            self.assertIn(f"{archive}/{item}", evidence)
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_zou_he_and_dam_slot_archives_have_searchable_evidence(self):
        for name, result, image in (
            ("zou_he_channel_2d", "artifacts/r3_steady_gate.json", "figures/fig5_drift_gate.png"),
            (
                "dam_break_slot_muscl2",
                "artifacts/result.json",
                "artifacts/figures/xval_dam_break_slot_profiles.png",
            ),
        ):
            with self.subTest(case=name):
                (record,) = self.registry("--case", f"xval:{name}")
                archive = f"development/verification/{name}"
                variant = record["variants"][0]
                self.assertIn(f"{archive}/{result}", variant["results"])
                self.assertIn(f"{archive}/{image}", variant["evidence"])
                self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_free_surface_case_links_replay_and_historical_campaigns(self):
        case_path = "benchmarks/xval_oracle_minimal_d2q9_fs"
        (record,) = self.registry("--case", case_path)
        variant = record["variants"][0]
        self.assertIn(f"{case_path}/reference_study/resolution_study.py", variant["source"])
        self.assertIn(f"{case_path}/replays/2026-11-26-ci-tier.json", variant["results"])
        self.assertIn(
            "development/verification/thuerey_vof_mass_exchange/artifacts/operator_audit.json",
            variant["evidence"],
        )
        self.assertIn(
            "development/verification/mass_exchange_selector/run_xval.py",
            variant["evidence"],
        )
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_standalone_historical_evidence_is_indexed_without_promotion(self):
        ledger = json.loads(
            (
                ROOT / "docs/architecture/migrations/"
                "standalone-benchmark-evidence-index-2026-11-28.json"
            ).read_text()
        )
        refresh = json.loads(
            (
                ROOT / "docs/architecture/migrations/"
                "concurrent-rayleigh-taylor-poiseuille-evidence-2026-12-03.json"
            ).read_text()
        )
        rayleigh_taylor = refresh["rayleigh_taylor"]
        preserved = {row["path"]: row["new_path"] for row in rayleigh_taylor["historical_paths"]}
        records = {row["id"]: row for row in self.registry("--json")}
        owners = {}
        for case in ledger["cases"]:
            record = records[case["case_id"]]
            self.assertEqual(record["current_acceptance"], "not_evaluated")
            results = record["variants"][0]["results"]
            expected = [preserved.get(path, path) for path in case["result_paths"]]
            if case["case_id"] == rayleigh_taylor["case_id"]:
                expected.extend(case["result_paths"])
                for path in expected:
                    measured = json.loads((ROOT / path).read_text())
                    self.assertEqual(measured["verdict"]["status"], "FAIL", path)
            self.assertEqual(results, expected)
            for path in results:
                self.assertNotIn(path, owners)
                owners[path] = case["case_id"]
        for row in ledger["entries"]:
            self.assertEqual(row["old_path"], row["new_path"])
            self.assertTrue(row["byte_identical"])
            data = (ROOT / preserved.get(row["new_path"], row["new_path"])).read_bytes()
            self.assertEqual(len(data), row["size_bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["original_sha256"])
            blob = b"blob %d\0" % len(data) + data
            self.assertEqual(hashlib.sha1(blob).hexdigest(), row["original_git_blob"])

    def test_periodic_channel_benchmark_retains_historical_replays(self):
        directory = "benchmarks/cross_validation/periodic_channel_dpdx"
        (record,) = self.registry("--case", "xval:periodic_channel_dpdx")
        variant = record["variants"][0]
        self.assertIn(f"{directory}/run_xval_r4.py", variant["source"])
        self.assertIn(f"{directory}/out/xval_life_periodic_dpdx_r2.json", variant["results"])
        self.assertIn(f"{directory}/out/xval_life_periodic_dpdx_r4.json", variant["results"])
        self.assertIn(
            "docs/reports/figures/xval_periodic_dpdx_r4_profiles.png", variant["evidence"]
        )
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_asset_index_covers_every_tracked_benchmark_path(self):
        data = subprocess.check_output(
            [sys.executable, "tools/benchmark_registry.py", "--asset-index"], cwd=ROOT
        )
        inventory = json.loads(data)
        expected = {}
        listings = subprocess.check_output(["git", "ls-files", "-s", "-z", "benchmarks"], cwd=ROOT)
        for entry in listings.split(b"\0"):
            if entry:
                metadata, path = entry.decode().split("\t", 1)
                expected[path] = metadata.split()[:2]
        assets = {row["path"]: row for row in inventory["assets"]}
        self.assertEqual(inventory["tracked_count"], len(expected))
        self.assertEqual({p: [a["git_mode"], a["git_oid"]] for p, a in assets.items()}, expected)
        unresolved = sum(
            not row["declared_case_ids"] and not row["directory_case_ids"]
            for row in assets.values()
        )
        self.assertEqual(inventory["unassigned_count"], unresolved)
        self.assertEqual(sum(inventory["unassigned_by_directory"].values()), unresolved)
        readme = assets["benchmarks/README.md"]
        self.assertFalse(readme["declared_case_ids"] or readme["directory_case_ids"])
        key = "benchmarks/p161w2_n05_oscillating_foil/artifacts/results.json"
        self.assertEqual(assets[key]["declared_case_ids"], ["campaign:p161w2_n05_oscillating_foil"])

    def test_exact_evidence_lookup_preserves_shared_and_unassigned_paths(self):
        def owner(path):
            data = subprocess.check_output(
                [sys.executable, "tools/benchmark_registry.py", "--owner-of", path],
                cwd=ROOT,
            )
            return json.loads(data)

        evidence = "development/audit/m15893/repro/artifacts/jurin_closed_box.json"
        item = owner(evidence)
        self.assertEqual(item["declared_case_ids"], ["benchmarks/case_pool/capillary_rise"])
        self.assertEqual(item["directory_case_ids"], [])
        self.assertEqual(
            item["case_links"],
            [
                {"case_id": "benchmarks/case_pool/capillary_rise", "roles": ["evidence"]},
            ],
        )
        self.assertEqual(
            self.registry("--case", evidence),
            self.registry("--case", "benchmarks/case_pool/capillary_rise"),
        )
        original_blob = subprocess.check_output(
            ["git", "ls-files", "-s", "--", evidence], cwd=ROOT, text=True
        ).split()[1]
        self.assertEqual(item["git_oid"], original_blob)

        shared = "benchmarks/verified/mcmp_stratified_poiseuille/analytic.py"
        row = owner(shared)
        self.assertEqual(
            row["declared_case_ids"],
            [
                "benchmarks/verified/mcmp_stratified_poiseuille",
                "campaign:LBM-MCMP-2LAYER-POISEUILLE",
                "campaign:LBM-MCMP-POISEUILLE",
                "campaign:LBM-MCMP-POISEUILLE-F05",
                "campaign:LBM-MCMP-POISEUILLE-M2",
                "campaign:LBM-MCMP-POISEUILLE-M5",
                "campaign:LBM-MCMP-POISEUILLE-QREF",
                "campaign:LBM-MCMP-POISEUILLE-SYM",
                "campaign:LBM-MCMP-STRATIFIED-POISEUILLE",
                "campaign:LBM-PORTER-B2-LAYERED-STOKES",
                "xval:mcmp_two_lattice_shan_chen",
                "xval:mcmp_velocity_mixing",
            ],
        )
        self.assertEqual(
            row["directory_case_ids"], ["benchmarks/verified/mcmp_stratified_poiseuille"]
        )
        self.assertEqual(
            {case["id"] for case in self.registry("--case", shared)}, set(row["declared_case_ids"])
        )
        self.assertEqual(
            {link["case_id"]: link["roles"] for link in row["case_links"]},
            {
                "benchmarks/verified/mcmp_stratified_poiseuille": ["source"],
                "campaign:LBM-MCMP-2LAYER-POISEUILLE": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE-F05": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE-M2": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE-M5": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE-QREF": ["reference_files"],
                "campaign:LBM-MCMP-POISEUILLE-SYM": ["reference_files"],
                "campaign:LBM-MCMP-STRATIFIED-POISEUILLE": ["reference_files"],
                "campaign:LBM-PORTER-B2-LAYERED-STOKES": ["reference_files"],
                "xval:mcmp_two_lattice_shan_chen": ["reference_files"],
                "xval:mcmp_velocity_mixing": ["reference_files"],
            },
        )

        frozen = "development/verification/mcmp_velocity_mixing/reference/analytic.py"
        self.assertEqual(
            owner(frozen)["case_links"],
            [{"case_id": "xval:mcmp_velocity_mixing", "roles": ["reference_files"]}],
        )

        manual = self.registry("--case", "couette_2d")[0]["tutorial"]["manual"]["path"]
        self.assertEqual(
            owner(manual)["case_links"], [{"case_id": "couette_2d", "roles": ["tutorial.manual"]}]
        )
        readme = owner("benchmarks/README.md")
        self.assertEqual(readme["declared_case_ids"], [])
        self.assertEqual(readme["directory_case_ids"], [])
        self.assertEqual(readme["case_links"], [])
        for flag, path in (
            ("--owner-of", "benchmarks/no_such_governance_file"),
            ("--owner-of", "benchmarks"),
            ("--owner-of", "../outside_checkout"),
            ("--case", "benchmarks/README.md"),
        ):
            result = subprocess.run(
                [sys.executable, "tools/benchmark_registry.py", flag, path],
                cwd=ROOT,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_evidence_inventory_matches_tracked_roots_and_exact_registry_links(self):
        records = self.registry("--json")
        data = subprocess.check_output(
            [sys.executable, "tools/benchmark_registry.py", "--evidence-index"],
            cwd=ROOT,
        )
        index = json.loads(data)
        assets = {row["path"]: row for row in index["assets"]}
        tracked = {}
        for item in subprocess.check_output(["git", "ls-files", "-s", "-z"], cwd=ROOT).split(b"\0"):
            if item:
                metadata, path = item.decode().split("\t", 1)
                tracked[path] = metadata.split()[:2]
        scope = ("benchmarks", "docs", "development", "xval", "src/tensorlbm/verification/refdata")
        self.assertEqual(index["scope_roots"], list(scope))
        explicit = {}

        def declare(path, case_id, role):
            if path:
                explicit.setdefault(path, {}).setdefault(case_id, set()).add(role)

        variants = {}
        fields = ("source", "config", "reference_files", "results", "documentation", "evidence")
        for record in records:
            case_id = record["id"]
            for variant in record["variants"]:
                variants.setdefault(variant["path"], set()).add(case_id)
                for field in fields:
                    for path in variant.get(field, []):
                        declare(path, case_id, field)
            for field, manual in record["tutorial"].items():
                declare(manual["path"], case_id, f"tutorial.{field}")
            for kind in ("cross_validation", "standalone_campaign"):
                if kind in record:
                    declare(record[kind].get("manifest"), case_id, "case_manifest")
            for entry in record["validation_matrix"]:
                declare(
                    entry["definition"].get("measure", {}).get("artifact"),
                    case_id,
                    "matrix.measure_artifact",
                )
                if comparison := entry.get("archived_comparison"):
                    declare(comparison.get("artifact"), case_id, "matrix.archived_artifact")
                    declare(comparison.get("path"), case_id, "matrix.comparison_report")
        expected = {
            p
            for p in tracked
            if p in explicit or any(p.startswith(r + "/") or p == r for r in scope)
        }
        self.assertEqual(index["tracked_count"], len(expected))
        self.assertEqual(set(assets), expected)
        for path, asset in assets.items():
            self.assertEqual([asset["git_mode"], asset["git_oid"]], tracked[path])
            associations = {item["case_id"]: set(item["roles"]) for item in asset["case_links"]}
            self.assertEqual(associations, explicit.get(path, {}))
            self.assertEqual(asset["declared_case_ids"], sorted(associations))
            parents = path.split("/")[:-1]
            nearest = next(
                (
                    "/".join(parents[:n])
                    for n in range(len(parents), 0, -1)
                    if "/".join(parents[:n]) in variants
                ),
                None,
            )
            self.assertEqual(asset["directory_case_ids"], sorted(variants.get(nearest, ())))
        self.assertEqual(
            {row["path"] for row in index["untracked_declarations"]}, set(explicit) - set(tracked)
        )
        self.assertEqual(
            index["unassigned_count"],
            sum(
                not row["declared_case_ids"] and not row["directory_case_ids"]
                for row in assets.values()
            ),
        )
        self.assertEqual(sum(index["unassigned_by_directory"].values()), index["unassigned_count"])

        old = json.loads(
            subprocess.check_output(
                [sys.executable, "tools/benchmark_registry.py", "--asset-index"],
                cwd=ROOT,
            )
        )
        for row in old["assets"]:
            self.assertEqual(
                row, {k: v for k, v in assets[row["path"]].items() if k != "case_links"}
            )
        evidence_only = "benchmarks/case_pool/backward_step_armaly/evidence/cli_re100_m16/field.npz"
        self.assertEqual(
            assets[evidence_only]["case_links"],
            [
                {"case_id": "benchmarks/case_pool/backward_step_armaly", "roles": ["evidence"]},
            ],
        )

    def test_trt_and_beam_archive_cases_preserve_reference_assets(self):
        for name, ref, result in (
            ("trt_lambda_magic", "fields.npz", "results_wall_lambda.json"),
            ("corotational_beam_newmark", "elastica_reference.py", "d3order_summary.json"),
        ):
            with self.subTest(case=name):
                (record,) = self.registry("--case", f"xval:{name}")
                variant = record["variants"][0]
                archive = f"development/verification/{name}"
                self.assertIn(f"{archive}/{ref}", variant["reference_files"])
                self.assertIn(f"{archive}/{result}", variant["results"])
                self.assertIn(f"{archive}/README.md", variant["documentation"])
                self.assertEqual(record["current_acceptance"], "not_evaluated")
                if name == "trt_lambda_magic":
                    reference_fields = [
                        item for item in variant["reference_files"] if item.endswith(".dat")
                    ]
                    self.assertEqual(len(reference_fields), 74)

    def test_yaml_xml_pipeline_links_its_analytic_replay(self):
        directory = "benchmarks/xval_yml_xml_pipeline"
        report = "docs/xval/XVAL-LBM-YML-DRIVEN-XML-TEMPLATE-PIPELINE.md"
        (case,) = self.registry("--case", "campaign:xval_yml_xml_pipeline")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        (variant,) = case["variants"]
        self.assertIn(f"{directory}/run_all.py", variant["source"])
        self.assertIn(report, variant["reference_files"])
        (replay_path,) = variant["results"]
        replay = json.loads((ROOT / replay_path).read_text(encoding="utf-8"))
        runner = replay["sources"]["relocated_runner"]
        self.assertEqual(runner["path"], f"{directory}/run_all.py")
        self.assertEqual(
            hashlib.sha256((ROOT / runner["path"]).read_bytes()).hexdigest(),
            runner["sha256"],
        )
        self.assertIn(f"](../../{directory}/README.md)", (ROOT / report).read_text())

    def test_cac_gravity_archives_keep_failed_result_distinct_from_report(self):
        (case,) = self.registry("--case", "xval:cac_gravity_historical")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        (variant,) = case["variants"]
        archive = "development/verification/cac_gravity"
        self.assertEqual(variant["results"], [f"{archive}/m23012/results.json"])
        self.assertIn(f"{archive}/m23012/PREREG.json", variant["config"])
        self.assertIn(f"{archive}/m23170/PHASE_A_REPORT.md", variant["documentation"])
        self.assertTrue(all(path.startswith("development/legacy/") for path in variant["source"]))
        result = json.loads((ROOT / variant["results"][0]).read_text())
        self.assertFalse(result["verdict"]["overall_pass"])

    def test_case_lookup_links_nested_evidence_to_the_owning_variant(self):
        path = "benchmarks/verified/cavity/re400"
        (case,) = self.registry("--case", path)
        variants = {variant["path"]: variant for variant in case["variants"]}
        evidence = f"{path}/evidence/sdaa/sdaa_cavity_evidence.json"
        plot = f"{path}/evidence/sdaa/sdaa_cavity_re400_verification.png"
        self.assertIn(evidence, variants[path]["evidence"])
        self.assertIn(plot, variants[path]["evidence"])
        self.assertNotIn(evidence, variants[path]["results"])
        for directory, variant in variants.items():
            self.assertTrue(
                all(asset.startswith(f"{directory}/evidence/") for asset in variant["evidence"])
            )
            if directory != path:
                self.assertNotIn(evidence, variant["evidence"])
        self.assertEqual(case["current_acceptance"], "not_evaluated")

    def test_eos_maxwell_retains_related_peng_robinson_archive(self):
        (record,) = self.registry("--case", "benchmarks/eos_maxwell")
        variant = record["variants"][0]
        archive = "development/verification/peng-robinson-pseudopotential"
        self.assertIn(f"{archive}/prereg.md", variant["reference_files"])
        self.assertIn(f"{archive}/artifacts/results.json", variant["evidence"])
        self.assertIn(f"{archive}/artifacts/snapshot.npz", variant["evidence"])
        self.assertIn("benchmarks/eos_maxwell/out/results.json", variant["results"])
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_standalone_ritter_keeps_its_gate_separate_from_matrix_case(self):
        (campaign,) = self.registry("--case", "campaign:dam_break_ritter")
        (matrix,) = self.registry("--case", "matrix:dam_break_ritter_ci")
        self.assertNotEqual(campaign["id"], matrix["id"])
        self.assertEqual(campaign["current_acceptance"], "not_evaluated")
        self.assertIn("src/tensorlbm/shallow_water.py", campaign["variants"][0]["source"])
        self.assertIn(
            "benchmarks/dam_break_ritter/replays/2026-11-21.json",
            campaign["variants"][0]["results"],
        )

    def test_laplace_evidence_rounds_remain_distinct_and_unpromoted(self):
        import re

        ledger_path = (
            ROOT / "docs/architecture/migrations/shan-chen-laplace-evidence-index-2026-11-28.json"
        )
        ledger = json.loads(ledger_path.read_text())
        records = {row["id"]: row for row in self.registry("--json")}
        registered = [records[case_id] for case_id in ledger["case_registry"]["new_ids"]]
        self.assertEqual(len(registered), 4)
        result_paths = []
        for case in registered:
            self.assertEqual(case["current_acceptance"], "not_evaluated")
            (variant,) = case["variants"]
            result_paths.extend(variant["results"])
            readme = ROOT / variant["path"] / "README.md"
            for target in re.findall(r"\]\(([^)]+)\)", readme.read_text()):
                self.assertTrue((readme.parent / target).is_file(), target)
        self.assertEqual(len(result_paths), len(set(result_paths)))
        relocation_path = (
            ROOT
            / "docs/architecture/migrations/restore-historical-import-contracts-2026-12-02.json"
        )
        relocation = json.loads(relocation_path.read_text())
        (port_move,) = (
            entry
            for entry in relocation["entries"]
            if entry["original"]["path"].endswith("/oss_port.py")
        )
        original_port = port_move["original"]["path"]
        for row in ledger["tracked_original_assets"]:
            asset_path = row["path"]
            if asset_path == original_port:
                self.assertEqual(port_move["original"]["sha256"], row["sha256"])
                self.assertEqual(port_move["destination_sha256"], row["sha256"])
                asset_path = port_move["destination"]
                self.assertIn(asset_path, registered[0]["variants"][0]["source"])
            data = self.before_xval_root_retirement(asset_path)
            self.assertEqual(len(data), row["size_bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            self.assertEqual(
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(), row["git_blob"]
            )
        self.assertEqual(len(ledger["tracked_original_assets"]), 37)
        self.assertEqual(len(ledger["original_mission_branch_receipts"]), 5)
        self.assertEqual(ledger["exact_size_search"]["original_hash_matches"], 0)
        missing = ledger["recovery"]["missing_original_figures"]
        self.assertEqual(len(missing), 4)
        self.assertTrue(all(not row["original_recovered"] for row in missing))
        self.assertFalse(ledger["recovery"]["full_scientific_replay_performed"])
        dim = records["xval:shan_chen_laplace_dimension_followup"]["variants"][0]
        summary = json.loads((ROOT / dim["results"][-1]).read_text())
        verdicts = summary["verdicts"]
        self.assertEqual(verdicts["P1_cross_dim"], "NOT_RUN")
        self.assertFalse(verdicts["P4_sigmaK_vs_lap_2d"])
        self.assertTrue(all(v == "NOT_RUN" for k, v in verdicts.items() if k.endswith("_3d")))
        self.assertEqual(ledger["scientific_acceptance"], "not_evaluated")

    def test_shan_chen_edm_rounds_keep_separate_historical_evidence(self):
        (case,) = self.registry("--case", "xval:shan_chen_edm_lycett_luo")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        variant = case["variants"][0]
        base = "development/verification/shan_chen_edm_lycett_luo"
        self.assertIn(f"{base}/round1/artifacts/results.json", variant["results"])
        self.assertIn(f"{base}/round2/artifacts/compact.json", variant["results"])
        self.assertEqual(sum(x.endswith(".png") for x in variant["evidence"]), 6)
        self.assertIn("development/audit/m21400/AUDIT_M21378.md", variant["documentation"])

    def test_single_drop_case_separates_formal_and_exploratory_histories(self):
        case_id = "benchmarks/pending/droplet_impact_3d_pool"
        (case,) = self.registry("--case", case_id)
        self.assertEqual(case["id"], case_id)
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        self.assertEqual(case["tutorial"], {})
        (variant,) = case["variants"]
        self.assertEqual(variant["archive_bucket"], "pending")
        directory = "benchmarks/water_entry/single_drop"
        self.assertIn(f"{directory}/protocol.json", variant["config"])
        self.assertIn(f"{directory}/fig5_experiment.csv", variant["reference_files"])
        self.assertEqual(
            variant["results"],
            [
                f"{case_id}/result.json",
                "docs/audits/spherical_entry_20261118/histories.zip",
            ],
        )
        archive = "development/audit/drop_entry/cmb5_hydrorr_stability"
        self.assertIn(f"{archive}/cmb5_verdict.json", variant["evidence"])
        self.assertIn(f"{archive}/arms/cmb5_parity/result.json.gz", variant["evidence"])

    def frozen_xval_path(self, original, case, replacements, *, registered_path=None):
        path = original["new_path"]
        snapshot = replacements.pop(path, None)
        if snapshot is None:
            return path
        self.assertEqual(snapshot["owner"], case["id"])
        self.assertEqual(snapshot["original_sha256"], original["original_sha256"])
        self.assertEqual(snapshot["original_git_blob"], original["original_git_blob"])
        self.assertIn(
            registered_path or path,
            {
                p
                for variant in case["variants"]
                for field in (
                    "source",
                    "config",
                    "documentation",
                    "reference_files",
                    "results",
                    "evidence",
                )
                for p in variant.get(field, [])
            },
        )
        path = snapshot["archive_path"]
        self.assertIn(path, case["variants"][0]["evidence"])
        raw = (ROOT / path).read_bytes()
        self.assertEqual(len(raw), snapshot["original_size_bytes"])
        self.assertEqual(
            hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
            original["original_git_blob"],
        )
        return path

    def xval_revision_receipt(self):
        return json.loads(
            (
                ROOT / "docs/architecture/migrations/concurrent-xval-evidence-2026-12-02.json"
            ).read_text()
        )

    def test_remaining_xval_rounds_preserve_protocols_and_shared_bundle(self):
        mass_handoff = json.loads(
            (
                ROOT / "docs/architecture/migrations/mass-analogue-xval-archive-2026-12-05.json"
            ).read_text()
        )
        self.assertEqual(mass_handoff["scientific_acceptance"], "not_evaluated")
        mass_paths = {entry["old_path"]: entry for entry in mass_handoff["entries"]}
        self.assertEqual(len(mass_paths), 41)
        self.assertEqual(sum(entry["byte_identical"] for entry in mass_paths.values()), 38)
        records = {row["id"]: row for row in self.registry("--json")}
        ledger = json.loads(
            (
                ROOT / "docs/architecture/migrations/remaining-xval-rounds-index-2026-11-28.json"
            ).read_text()
        )
        fields = ("source", "config", "documentation", "reference_files", "results", "evidence")
        shared = ledger["intentionally_shared_asset"]["path"]
        graph_handoff = json.loads(
            (
                ROOT / "docs/architecture/migrations/graph-unroll-m18115-handoff-2026-12-03.json"
            ).read_text()
        )
        graph_paths = {entry["old_path"]: entry for entry in graph_handoff["entries"]}
        self.assertEqual(len(graph_paths), 12)
        mpi_round2_path = (
            "docs/architecture/migrations/mpi-ghost-r2-evidence-placement-2026-12-04.json"
        )
        mpi_round2 = json.loads((ROOT / mpi_round2_path).read_text())
        mpi_round2_paths = {entry["old_path"]: entry for entry in mpi_round2["entries"]}
        mpi_round2_tools = {
            entry["path"]: entry for entry in mpi_round2["compatibility"]["entry_points"]
        }
        self.assertEqual(len(mpi_round2_paths), 5)
        self.assertEqual(mpi_round2["scientific_acceptance"], "not_evaluated")
        variant = records[mpi_round2["case_id"]]["variants"][0]
        mpi_tools_path = "docs/architecture/migrations/mpi-ghost-r2-case-tools-2026-12-12.json"
        mpi_tools = json.loads((ROOT / mpi_tools_path).read_text())
        self.assertEqual(mpi_tools["scientific_acceptance"], "not_evaluated")
        self.assertIn(mpi_tools_path, variant["evidence"])
        mpi_tools_by_path = {row["original"]["path"]: row for row in mpi_tools["entries"]}
        self.assertEqual(mpi_tools_by_path.keys(), mpi_round2_tools.keys())
        for path, row in mpi_tools_by_path.items():
            original = mpi_round2_tools[path]["candidate"]
            for key in ("git_blob", "sha256", "size_bytes"):
                self.assertEqual(row["original"][key], original[key])
            for artifact in (
                {**original, "path": row["preserved_original"]},
                row["canonical"],
                row["compatibility_cli"],
            ):
                raw = self.before_xval_root_retirement(artifact["path"])
                self.assertEqual(len(raw), artifact["size_bytes"], artifact["path"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), artifact["sha256"])
                blob = f"blob {len(raw)}\0".encode() + raw
                self.assertEqual(hashlib.sha1(blob).hexdigest(), artifact["git_blob"])
            self.assertIn(row["preserved_original"], variant["evidence"])
            self.assertIn(row["canonical"]["path"], variant["source"])
            self.assertIn(row["compatibility_cli"]["path"], variant["source"])
        self.assertIn(mpi_round2_path, variant["evidence"])
        mpi_audit_path = (
            "docs/architecture/migrations/mpi-tgv-reference-audit-placement-2026-12-13.json"
        )
        mpi_audit = json.loads((ROOT / mpi_audit_path).read_text())
        self.assertEqual(mpi_audit["scientific_acceptance"], "not_evaluated")
        self.assertIn(mpi_audit_path, variant["evidence"])
        (audit_entry,) = mpi_audit["entries"]
        old_audit_path = audit_entry["old_path"]
        new_audit_path = audit_entry["new_path"]
        self.assertFalse((ROOT / old_audit_path).exists())
        self.assertIn(new_audit_path, variant["source"])
        self.assertEqual(
            hashlib.sha256(self.before_xval_root_retirement(new_audit_path)).hexdigest(),
            audit_entry["current_sha256"],
        )
        mpi_audit_updates = {row["path"]: row for row in mpi_audit["historical_path_updates"]}
        self.assertEqual(len(mpi_audit_updates), 2)
        for report in mpi_round2["stable_reports"]:
            self.assertIn(report["path"], variant["documentation"])
            self.assertEqual(
                hashlib.sha256(self.before_xval_root_retirement(report["path"])).hexdigest(),
                report["sha256"],
            )
        self.assertFalse((ROOT / graph_handoff["retired_legacy_directory"]).exists())
        self.assertEqual(graph_handoff["scientific_acceptance"], "not_evaluated")
        nebb_handoff_path = "docs/architecture/migrations/nebb-round2-loose-assets-2026-12-07.json"
        nebb_handoff = json.loads((ROOT / nebb_handoff_path).read_text())
        nebb_paths = {entry["old_path"]: entry for entry in nebb_handoff["entries"]}
        self.assertEqual(len(nebb_paths), 6)
        self.assertEqual(nebb_handoff["scientific_acceptance"], "not_evaluated")
        pte_placement = json.loads(
            (
                ROOT / "docs/architecture/migrations/pressure-tensor-xval-placement-2026-12-07.json"
            ).read_text()
        )
        pte_paths = {entry["old_path"]: entry for entry in pte_placement["entries"]}
        method_handoff_path = (
            "docs/architecture/migrations/method-selection-xval-bundle-2026-12-10.json"
        )
        method_handoff = json.loads((ROOT / method_handoff_path).read_text())
        method_paths = {entry["old_path"]: entry for entry in method_handoff["entries"]}
        self.assertEqual(len(method_paths), 38)
        method_updates = {
            entry["path"]: entry
            for entry in method_handoff["compatibility"]["updated_paths_in_prior_ledger"]
        }
        self.assertEqual(len(method_updates), 5)
        self.assertEqual(method_handoff["scientific_acceptance"], "not_evaluated")
        self.assertFalse((ROOT / method_handoff["retired_legacy_subdirectory"]).exists())
        handoffs = graph_paths | mpi_round2_paths | nebb_paths | method_paths
        for group in ledger["groups"]:
            directory = group["case_directory"]
            owner = directory if "/case_pool/" in directory else f"xval:{Path(directory).name}"
            case = records[owner]
            self.assertEqual(case["current_acceptance"], "not_evaluated")
            variant = case["variants"][0]
            self.assertEqual(variant["path"], directory)
            registered = {p for field in fields for p in variant.get(field, [])}
            paths = [
                handoffs[path]["new_path"] if path in handoffs else path
                for path in group["legacy_files"]
            ]
            self.assertEqual(len(paths), group["legacy_count"])
            paths = [mass_paths[path]["new_path"] if path in mass_paths else path for path in paths]
            self.assertTrue(set(paths) <= registered)
            for path in paths:
                owners = {
                    case_id
                    for case_id, record in records.items()
                    if any(path in v.get(field, []) for v in record["variants"] for field in fields)
                }
                expected = {owner}
                if path == shared:
                    expected.add(ledger["intentionally_shared_asset"]["previous_owner"])
                self.assertEqual(owners, expected, path)

        nebb = records["xval:nebb_steady_followup_rounds"]["variants"][0]
        self.assertIn(shared, nebb["evidence"])
        self.assertNotIn(shared, nebb["results"])
        self.assertIn(nebb_handoff_path, nebb["evidence"])
        for entry in nebb_paths.values():
            new_path = entry["new_path"]
            self.assertFalse((ROOT / entry["old_path"]).exists())
            if new_path.endswith(".json"):
                self.assertTrue(entry["byte_identical"])
                self.assertIn(new_path, nebb["results"])
        early = records["xval:nebb_steady_early_rounds"]["variants"][0]
        self.assertEqual(
            early["results"], ["docs/board_audit/m17963/rerun/xval_nebb_bodyforce_driver.json"]
        )
        method = records["benchmarks/case_pool/xval_method_selection"]
        self.assertIn(method_handoff_path, method["variants"][0]["evidence"])
        self.assertIn(
            "benchmarks/case_pool/xval_method_selection/run_case.py",
            method["variants"][0]["source"],
        )
        self.assertFalse(
            method["standalone_campaign"]["criteria"]["historical_round1_all_oss_arms_within_15pct"]
        )
        self.assertNotIn("xval:pressure_tensor_equilibrium_transplant", records)
        self.assertNotIn("xval:scmp_two_component_planar_interface", records)
        self.assertEqual(
            ledger["top_level_directories_before"], ledger["top_level_directories_after"]
        )
        self.assertEqual(ledger["scientific_acceptance"], "not_evaluated")
        replacements = {
            row["active_path"]: row
            for row in self.xval_revision_receipt()["archive_entries"]
            if row["prior_ledger"] == "remaining-xval-rounds-index-2026-11-28.json"
        }
        transfer = json.loads(
            (
                ROOT / "docs/architecture/migrations/scmp-planar-interface-archive-2026-12-02.json"
            ).read_text()
        )
        moved = {entry["old_path"]: entry for entry in transfer["entries"]}
        self.assertFalse(replacements.keys() & moved.keys())
        for original in ledger["entries"]:
            self.assertEqual(original["old_path"], original["new_path"])
            self.assertTrue(original["byte_identical"])
            path = self.frozen_xval_path(
                original, records["xval:nebb_steady_followup_rounds"], replacements
            )
            expected_sha = original["original_sha256"]
            if path in mass_paths:
                entry = mass_paths.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_git_blob"], original["original_git_blob"])
                path = entry["new_path"]
                expected_sha = entry["candidate_sha256"]
            if path in method_paths:
                entry = method_paths.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_blob"], original["original_git_blob"])
                self.assertFalse((ROOT / path).exists(), path)
                path = entry["new_path"]
                expected_sha = entry["candidate_sha256"]
                self.assertEqual(entry["byte_identical"], expected_sha == entry["original_sha256"])
            if path in method_updates:
                entry = method_updates.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_blob"], original["original_git_blob"])
                expected_sha = entry["candidate_sha256"]
            if path in moved:
                entry = moved[path]
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_git_blob"], original["original_git_blob"])
                path = entry["new_path"]
                expected_sha = entry["candidate_sha256"]
            if path in mpi_round2_paths:
                entry = mpi_round2_paths.pop(path)
                self.assertFalse((ROOT / path).exists(), path)
                self.assertEqual(entry["git_blob"], original["original_git_blob"])
                self.assertEqual(entry["sha256"], expected_sha)
                path = entry["new_path"]
            if path in nebb_paths:
                entry = nebb_paths.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_git_blob"], original["original_git_blob"])
                raw = self.before_xval_root_retirement(entry["new_path"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["candidate_sha256"])
                for edit in reversed(entry["path_edits"]):
                    self.assertEqual(raw.count(edit["relocated"].encode()), 1)
                    raw = raw.replace(edit["relocated"].encode(), edit["original"].encode())
            elif path == nebb_handoff["published_report"]["path"]:
                report = nebb_handoff["published_report"]
                published = self.before_xval_root_retirement(path)
                self.assertEqual(hashlib.sha256(published).hexdigest(), report["candidate_sha256"])
                raw = published[: report["original_size_bytes"]]
                self.assertEqual(hashlib.sha256(raw).hexdigest(), report["original_sha256"])
            elif path in mpi_round2_tools:
                entry = mpi_round2_tools.pop(path)
                raw = self.before_xval_root_retirement(
                    mpi_tools_by_path[path]["preserved_original"]
                )
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["candidate"]["sha256"])
                for edit in reversed(entry["path_edits"]):
                    after = edit["after"].encode()
                    self.assertEqual(raw.count(after), 1, path)
                    raw = raw.replace(after, edit["before"].encode())
            elif path in mpi_audit_updates:
                entry = mpi_audit_updates.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_git_blob"], original["original_git_blob"])
                active = self.before_xval_root_retirement(path)
                self.assertEqual(hashlib.sha256(active).hexdigest(), entry["current_sha256"])
                self.assertEqual(active.count(new_audit_path.encode()), entry["replacement_count"])
                raw = active.replace(new_audit_path.encode(), old_audit_path.encode())
            elif path in pte_paths:
                entry = pte_paths.pop(path)
                self.assertEqual(entry["original_sha256"], expected_sha)
                self.assertEqual(entry["original_git_blob"], original["original_git_blob"])
                current = entry["new_path"]
                self.assertEqual(
                    hashlib.sha256(self.before_xval_root_retirement(current)).hexdigest(),
                    entry["current_sha256"],
                    current,
                )
                continue
            elif path in graph_paths:
                entry = graph_paths.pop(path)
                path = entry["new_path"]
                raw = self.before_xval_root_retirement(path)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["candidate_sha256"], path)
                self.assertEqual(len(raw), entry["candidate_size_bytes"], path)
                for edit in reversed(entry["path_edits"]):
                    after = edit["after"].encode()
                    self.assertEqual(raw.count(after), 1, path)
                    raw = raw.replace(after, edit["before"].encode())
                self.assertEqual(len(raw), entry["original_size_bytes"], path)
                self.assertEqual(
                    hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
                    original["original_git_blob"],
                    path,
                )
            else:
                raw = self.before_xval_root_retirement(path)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected_sha, path)
        self.assertFalse(mass_paths)
        self.assertFalse(method_paths)
        self.assertFalse(method_updates)
        self.assertFalse(graph_paths)
        self.assertFalse(pte_paths)
        self.assertFalse(nebb_paths)
        self.assertFalse(mpi_round2_paths)
        self.assertFalse(mpi_round2_tools)
        self.assertFalse(mpi_audit_updates)
        self.assertFalse(replacements)

    def test_mpi_round3_evidence_retains_exact_assets_and_report_links(self):
        ledger_path = "docs/architecture/migrations/mpi-ghost-r3-evidence-placement-2026-12-02.json"
        ledger = json.loads((ROOT / ledger_path).read_text())
        (case,) = self.registry("--case", ledger["case_id"])
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        (variant,) = case["variants"]
        declared = set(variant["results"] + variant["evidence"])
        self.assertIn(ledger_path, declared)
        report = ledger["stable_report"]
        self.assertIn(report["path"], variant["documentation"])
        report_path = ROOT / report["path"]
        current_report_bytes = report_path.read_bytes()
        report_bytes = self.before_xval_root_retirement(report["path"])
        original = report_bytes[: report["original"]["size_bytes"]]
        self.assertEqual(hashlib.sha256(original).hexdigest(), report["original"]["sha256"])
        self.assertEqual(len(ledger["entries"]), 4)
        for row in ledger["entries"]:
            self.assertFalse((ROOT / row["old_path"]).exists(), row["old_path"])
            self.assertIn(row["new_path"], declared)
            raw = (ROOT / row["new_path"]).read_bytes()
            self.assertEqual(len(raw), row["size_bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
            self.assertEqual(
                hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(), row["git_blob"]
            )
            if row["new_path"].endswith("figures.json"):
                self.assertEqual(json.loads(raw), [])
            else:
                target = os.path.relpath(ROOT / row["new_path"], report_path.parent)
                self.assertIn(f"]({target})", current_report_bytes.decode())

    def test_contact_angle_case_retains_all_archived_round_dependencies(self):
        (record,) = self.registry("--case", "xval:contact_angle_geodesic")
        variant = record["variants"][0]
        root = "development/verification/contact-angle"
        self.assertIn(f"{root}/round-2/predeclared.json", variant["reference_files"])
        self.assertIn(f"{root}/round-3/summary_r3.json", variant["reference_files"])
        self.assertIn(
            f"{root}/round-3/runs_r3/geometric_ghost__th070.0__baseline__xi3.npz",
            variant["evidence"],
        )
        self.assertIn(f"{root}/wall-orientation/summary.json", variant["evidence"])
        self.assertIn(f"{root}/round-5/results_r5.json", variant["results"])
        self.assertEqual(record["current_acceptance"], "not_evaluated")

    def test_find_archived_assets_by_path(self):
        result = subprocess.run(
            [
                sys.executable,
                "tools/benchmark_registry.py",
                "--find-asset",
                "M17444/AKAI2018_REPRO",
            ],
            cwd=ROOT,
            capture_output=True,
            check=True,
        )
        paths = json.loads(result.stdout)["paths"]
        self.assertIn("development/audit/m17444/akai2018_repro/analytic_verification.json", paths)
        self.assertEqual(paths, sorted(set(paths)))
        self.assertTrue(all((ROOT / path).is_file() for path in paths))

    def test_ibm_epsilon_gram_archive_keeps_original_manifest_and_derivatives(self):
        (case,) = self.registry("--case", "xval:ibm_epsilon_gram")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        variant = case["variants"][0]
        archive = "development/verification/ibm_epsilon_gram"
        self.assertIn(f"{archive}/results.json", variant["results"])
        self.assertIn(f"{archive}/manifest.json", variant["reference_files"])
        for name in (
            "fig1_roundtrip.png",
            "fig2_epsilon_cost.png",
            "fig3_cd.png",
            "fig4_convergence.png",
        ):
            self.assertIn(f"{archive}/derived_figures/{name}", variant["evidence"])

    def test_legacy_xval_evidence_has_one_owner_without_current_acceptance(self):
        by_id = {record["id"]: record for record in self.registry("--json")}
        mapping = {
            "development/verification/wall_order_parameter_wetting/historical_campaign": "xval:wall_order_parameter_wetting",
            "benchmarks/cross_validation/single_component_poiseuille_force_anchor/xval_history/XVAL-LBM-SINGLE-COMPONENT-POISEUILLE-FORCE-ANCHOR": "xval:single_component_poiseuille_force_anchor",
            "benchmarks/cross_validation/pluggable_pseudopotential_guo_forcing/xval_history/XVAL-LBM-PLUGGABLE-PSEUDOPOTENTIAL-GUO-FORCING": "xval:pluggable_pseudopotential_guo_forcing",
            "development/verification/pointwise_reference_regression/historical_campaign": "xval:pointwise_reference_regression",
            "benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME": "xval:linear_interpolated_bounce_back",
        }
        fields = ("source", "config", "documentation", "reference_files", "results", "evidence")
        for path, owner in mapping.items():
            record = by_id[owner]
            self.assertEqual(record["current_acceptance"], "not_evaluated")
            registered = {
                asset
                for variant in record["variants"]
                for field in fields
                for asset in variant.get(field, [])
            }
            original_paths = subprocess.check_output(
                ["git", "ls-files", "--", path],
                cwd=ROOT,
                text=True,
            ).splitlines()
            self.assertTrue(original_paths)
            self.assertTrue(set(original_paths) <= registered)
            for candidate in by_id.values():
                if candidate["id"] == owner:
                    continue
                self.assertFalse(
                    any(
                        asset.startswith(path + "/")
                        for variant in candidate["variants"]
                        for field in fields
                        for asset in variant.get(field, [])
                    )
                )
        pointwise = by_id["xval:pointwise_reference_regression"]
        self.assertFalse(
            pointwise["cross_validation"]["criteria"]["historical_round1_all_arms_pass"]
        )
        self.assertFalse(any("/d3q27/" in p for p in pointwise["variants"][0]["results"]))
        self.assertTrue(
            any("/d3q27/predeclared.json" in p for p in pointwise["variants"][0]["config"])
        )
        wall = by_id["xval:wall_order_parameter_wetting"]
        self.assertFalse(
            wall["cross_validation"]["criteria"]["recorded_summary_gates"]["all_converged"]
        )
        forcing = by_id["xval:single_component_poiseuille_force_anchor"]["cross_validation"][
            "criteria"
        ]
        self.assertFalse(forcing["historical_recorded_gates"]["H4_stored_velocity_bias_lt_0.1pct"])
        alpha = by_id["xval:linear_interpolated_bounce_back"]["cross_validation"]["criteria"]
        self.assertEqual(alpha["primary_error_strictly_below"], 0.15)
        self.assertEqual(alpha["historical_alpha_followup"]["v1_reported_status"], "FAIL")

        ledger = json.loads(
            (
                ROOT / "docs/architecture/migrations/legacy-xval-evidence-index-2026-11-28.json"
            ).read_text()
        )
        self.assertEqual(
            ledger["top_level_directories_before"], ledger["top_level_directories_after"]
        )
        self.assertEqual(ledger["scientific_acceptance"], "not_evaluated")
        placement = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/poiseuille-force-anchor-placement-2026-12-02.json"
            ).read_text()
        )
        d3q27_receipt = (
            "docs/architecture/migrations/pointwise-d3q27-preregistration-2026-12-05.json"
        )
        d3q27_placement = json.loads((ROOT / d3q27_receipt).read_text())
        (pointwise_variant,) = pointwise["variants"]
        self.assertIn(d3q27_receipt, pointwise_variant["evidence"])
        self.assertEqual(d3q27_placement["scientific_acceptance"], "not_evaluated")
        self.assertEqual(
            subprocess.check_output(
                ["git", "ls-files", "--", d3q27_placement["retired_subdirectory"]],
                cwd=ROOT,
            ),
            b"",
        )
        stepwise_receipt = (
            "docs/architecture/migrations/pointwise-d2q9-stepwise-placement-2026-12-06.json"
        )
        stepwise_placement = json.loads((ROOT / stepwise_receipt).read_text())
        self.assertIn(stepwise_receipt, pointwise_variant["evidence"])
        self.assertEqual(stepwise_placement["scientific_acceptance"], "not_evaluated")
        self.assertEqual(
            subprocess.check_output(
                ["git", "ls-files", "--", stepwise_placement["retired_subdirectory"]],
                cwd=ROOT,
            ),
            b"",
        )
        wetting_receipt = (
            "docs/architecture/migrations/wall-order-parameter-wetting-placement-2026-12-07.json"
        )
        wetting_placement = json.loads((ROOT / wetting_receipt).read_text())
        self.assertIn(wetting_receipt, wall["variants"][0]["evidence"])
        self.assertEqual(wetting_placement["scientific_acceptance"], "not_evaluated")
        self.assertEqual(len(wetting_placement["entries"]), 9)
        self.assertEqual(
            subprocess.check_output(
                ["git", "ls-files", "--", wetting_placement["retired_subdirectory"]],
                cwd=ROOT,
            ),
            b"",
        )
        pointwise_receipt = (
            "docs/architecture/migrations/pointwise-remaining-rounds-placement-2026-12-07.json"
        )
        pointwise_placement = json.loads((ROOT / pointwise_receipt).read_text())
        self.assertIn(pointwise_receipt, pointwise_variant["evidence"])
        self.assertEqual(pointwise_placement["scientific_acceptance"], "not_evaluated")
        self.assertEqual(len(pointwise_placement["entries"]), 23)
        self.assertEqual(
            subprocess.check_output(
                ["git", "ls-files", "--", pointwise_placement["retired_subdirectory"]],
                cwd=ROOT,
            ),
            b"",
        )
        shared_import_updates = {
            row["path"]: row for row in pointwise_placement["updated_references"]
        }
        relocated = {}
        for receipt, owner in (
            (pointwise_placement, pointwise),
            (wetting_placement, wall),
            (placement, by_id["xval:single_component_poiseuille_force_anchor"]),
            (d3q27_placement, pointwise),
            (stepwise_placement, pointwise),
        ):
            (variant,) = owner["variants"]
            registered = {path for field in fields for path in variant.get(field, [])}
            for entry in receipt["entries"]:
                self.assertIn(entry["new_path"], registered)
                if entry["old_path"] != entry["new_path"]:
                    self.assertNotIn(entry["old_path"], registered)
                digest = hashlib.sha256(
                    self.before_xval_root_retirement(entry["new_path"])
                ).hexdigest()
                expected_digest = entry["sha256"]
                if update := shared_import_updates.get(entry["new_path"]):
                    self.assertEqual(update["original_sha256"], expected_digest)
                    expected_digest = update["sha256"]
                self.assertEqual(digest, expected_digest, entry["new_path"])
                relocated[entry["old_path"]] = entry
        replacements = {
            row["active_path"]: row
            for row in self.xval_revision_receipt()["archive_entries"]
            if row["prior_ledger"] == "legacy-xval-evidence-index-2026-11-28.json"
        }
        ibb_handoff = json.loads(
            (
                ROOT / "docs/architecture/migrations/m31561-papers-and-ibb-evidence-2026-12-12.json"
            ).read_text()
        )
        ibb_driver = ibb_handoff["ibb_frozen_driver"]
        active = ibb_driver["active_path"]
        self.assertNotIn(active, replacements)
        replacements[active] = ibb_driver
        self.assertEqual(
            hashlib.sha256((ROOT / active).read_bytes()).hexdigest(),
            ibb_handoff["ibb_output_isolation"]["candidate_sha256"],
        )
        for asset in ledger["entries"]:
            self.assertEqual(asset["old_path"], asset["new_path"])
            self.assertTrue(asset["byte_identical"])
            path = asset["new_path"]
            expected = asset["original_sha256"]
            entry = relocated.pop(path, None)
            if path in replacements:
                if entry is not None:
                    self.assertEqual(
                        entry["original_sha256"], replacements[path]["active_sha256_at_base"]
                    )
                path = self.frozen_xval_path(
                    asset,
                    by_id[replacements[path]["owner"]],
                    replacements,
                    registered_path=entry["new_path"] if entry is not None else None,
                )
            elif entry is not None:
                self.assertEqual(entry["original_sha256"], expected)
                self.assertEqual(entry["original_git_blob"], asset["original_git_blob"])
                path = entry["new_path"]
                expected = entry["sha256"]
            if update := shared_import_updates.get(path):
                self.assertEqual(update["original_sha256"], expected)
                expected = update["sha256"]
            self.assertEqual(
                hashlib.sha256(self.before_xval_root_retirement(path)).hexdigest(),
                expected,
                path,
            )
        self.assertFalse(relocated)
        self.assertFalse(replacements)

    def test_matrix_lookup_uses_exact_artifacts_and_preserves_verdict_scope(self):
        (ship,) = self.registry("--case", "matrix:ship_resistance_suboff")
        self.assertEqual(ship["id"], "suboff_re1000")
        (entry,) = ship["validation_matrix"]
        self.assertEqual(
            entry["definition"]["measure"]["artifact"], entry["archived_comparison"]["artifact"]
        )
        self.assertTrue(entry["references"])
        self.assertEqual(ship["current_acceptance"], "not_evaluated")

        records = self.registry("--json")
        entries = [e for row in records for e in row["validation_matrix"]]
        matrix = json.loads((ROOT / "benchmarks/validation_matrix/matrix.json").read_text())
        self.assertCountEqual([e["id"] for e in entries], [c["id"] for c in matrix["cases"]])
        report = json.loads(
            (ROOT / "benchmarks/validation_matrix/BENCHMARK_REF_VS_GOT.json").read_text()
        )
        reported = {row["case"]: row["status"] for row in report["cases"]}
        for entry in entries:
            comparison = entry["archived_comparison"]
            self.assertEqual(
                None if comparison is None else comparison["status"], reported.get(entry["id"])
            )

    def test_phasefield_poiseuille_uses_existing_case_and_decoded_figures(self):
        (case,) = self.registry("--case", "campaign:phasefield_mcmp_poiseuille")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        base = "benchmarks/phasefield_mcmp_poiseuille"
        variant = case["variants"][0]
        self.assertIn(f"{base}/reference/round1.py", variant["source"])
        self.assertIn(f"{base}/evidence/m18190/xval_poiseuille_results.json", variant["results"])
        self.assertEqual(sum(p.endswith(".png") for p in variant["evidence"]), 4)

    def test_round2_poiseuille_audit_indexes_original_partial_replays(self):
        (case,) = self.registry("--case", "xval:phasefield_mcmp_poiseuille_round2_audit")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        (variant,) = case["variants"]
        self.assertEqual(len(variant["results"]), 3)
        receipt = "docs/architecture/migrations/phasefield-poiseuille-m29206-probes-2026-12-03.json"
        self.assertIn(receipt, variant["evidence"])
        ledger = json.loads((ROOT / receipt).read_text())
        report = ledger["compatibility"]["report"]
        self.assertIn(report, variant["documentation"])
        report_path = ROOT / report
        declared = set(
            variant["documentation"]
            + variant["evidence"]
            + variant["results"]
            + variant["config"]
            + variant["source"]
        )
        for path, original in ledger["original_tracked_evidence"].items():
            self.assertIn(path, declared)
            data = (ROOT / path).read_bytes()
            if path == report:
                data = data[: original["size_bytes"]]
            self.assertEqual(hashlib.sha256(data).hexdigest(), original["sha256"], path)

        followup = ledger["concurrent_followup"]
        self.assertEqual(followup["acceptance"], "not_evaluated")
        migration = (
            "docs/architecture/migrations/phasefield-poiseuille-round2-entrypoints-2026-12-29.json"
        )
        self.assertIn(migration, variant["evidence"])
        moves = json.loads((ROOT / migration).read_text())["file_moves"]
        self.assertEqual(len(moves), 2)
        original_moves = {}
        for move in moves:
            self.assertIn(move["new_path"], variant["source"])
            self.assertFalse((ROOT / move["old_path"]).exists())
            data = (ROOT / move["new_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), move["candidate_sha256"])
            original_moves[move["old_path"]] = move
        for asset in followup["reference_and_report_files"]:
            path = asset["path"]
            if path in original_moves:
                source = original_moves[path]
                self.assertEqual(source["original_size_bytes"], asset["size_bytes"])
                self.assertEqual(source["original_git_blob"], asset["git_blob"])
                self.assertEqual(source["original_sha256"], asset["sha256"])
                continue
            self.assertIn(path, declared)
            data = (ROOT / path).read_bytes()
            self.assertEqual(len(data), asset["size_bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), asset["sha256"])
        self.assertNotIn(followup["reported_result_path"], variant["results"])

        self.assertEqual(len(ledger["entries"]), 2)
        for entry in ledger["entries"]:
            path = ROOT / entry["new_path"]
            self.assertIn(entry["new_path"], variant["source"])
            self.assertFalse((ROOT / entry["old_path"]).exists())
            self.assertIn(f"](../../{entry['new_path']})", report_path.read_text())
            data = path.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["new_sha256"])
            edit = entry["path_edit"]
            self.assertEqual(data.count(edit["new"].encode()), edit["count"])
            data = data.replace(edit["new"].encode(), edit["old"].encode())
            original = entry["original"]
            self.assertEqual(len(data), original["size_bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), original["sha256"])
            self.assertEqual(
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
                original["git_blob"],
            )

    def test_xval_registration_preserves_archived_and_replayed_results(self):
        (case,) = self.registry("--case", "xval:ludwig_fe_stress")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        (variant,) = case["variants"]
        canonical = "benchmarks/cross_validation/ludwig_fe_stress"
        self.assertEqual(variant["path"], canonical)
        self.assertEqual(self.registry("--case", canonical), [case])
        self.assertEqual(self.registry("--case", "xval/ludwig_fe_stress"), [case])
        self.assertEqual(case["cross_validation"]["criteria"]["threshold"], 0.15)
        original_path = "development/experiments/xval_ludwig_fe_stress/results.json"
        replay_path = f"{canonical}/replays/2026-11-21.json"
        ledger_path = "docs/architecture/migrations/ludwig-fe-stress-2026-11-21.json"
        native_path = f"{canonical}/replays/2026-12-31-native-cpu.json"
        self.assertEqual(
            set(variant["results"]), {original_path, replay_path, ledger_path, native_path}
        )
        original, replay, ledger = (
            ROOT / path for path in (original_path, replay_path, ledger_path)
        )
        evidence = json.loads(ledger.read_text())
        self.assertEqual(
            hashlib.sha256(original.read_bytes()).hexdigest(),
            evidence["compatibility"]["archive_sha256"],
        )
        self.assertEqual(
            hashlib.sha256(replay.read_bytes()).hexdigest(), evidence["run"]["result_sha256"]
        )
        replay_result = json.loads(replay.read_text())
        summary = replay_result["summary"]
        self.assertTrue(summary["pass_15pct"])
        self.assertGreater(summary["worst_force_diff_rel"], 1.0)
        native = json.loads((ROOT / native_path).read_text())
        self.assertEqual(native["case_id"], case["id"])
        self.assertEqual(native["historical_replay"]["path"], replay_path)
        self.assertEqual(
            native["historical_replay"]["raw_sha256"], evidence["run"]["result_sha256"]
        )
        self.assertEqual(native["native_output"], replay_result)

    def test_young_laplace_and_two_pdf_archives_are_searchable(self):
        for name, result in (
            ("young_laplace_analytic", "artifacts/summary.json"),
            ("two_pdf_colorgradient", "artifacts/laplace_log.json"),
        ):
            with self.subTest(case=name):
                (record,) = self.registry("--case", f"xval:{name}")
                variant = record["variants"][0]
                archive = f"development/verification/{name}"
                self.assertIn(f"{archive}/{result}", variant["results"])
                self.assertIn(f"{archive}/REPORT.md", variant["documentation"])
                self.assertEqual(record["current_acceptance"], "not_evaluated")
                if name == "young_laplace_analytic":
                    for image in ("fig_hero.png", "fig_laplace.png", "fig_sensitivity.png"):
                        self.assertIn(f"{archive}/artifacts/{image}", variant["evidence"])

    def test_case_specific_report_tools_and_negative_results_have_existing_owners(self):
        weak_path = "benchmarks/verified/lbm_weakly_compressible"
        dam_path = "benchmarks/pending/dam_break_2d_multimodel"
        for case, script, result in (
            (weak_path, "plot_lbm_weakly_compressible.py", "gates.json"),
            (dam_path, "dam_break_summary.py", "metrics_vs_MM.json"),
        ):
            (row,) = self.registry("--case", case)
            self.assertEqual(row["id"], case)
            self.assertEqual(row["current_acceptance"], "not_evaluated")
            variant = row["variants"][0]
            self.assertIn(f"{case}/{script}", variant["source"])
            self.assertIn(f"{case}/{result}", variant["results"])
        gates = json.loads((ROOT / weak_path / "gates.json").read_text())["gates"]
        self.assertEqual({g["status"] for g in gates.values()}, {"NOT_SUPPORTED", "FAIL", "PASS"})
        self.assertIn("4/4 FAIL", (ROOT / dam_path / "REPORT.md").read_text())

    def test_alias_retains_all_variants(self):
        path = "benchmarks/verified/poiseuille_3d_duct/duct_ar05"
        (record,) = self.registry("--case", path)
        self.assertEqual(record["id"], "poiseuille_3d_duct")
        self.assertEqual(
            {variant["path"] for variant in record["variants"]}, {path, path.rsplit("/", 1)[0]}
        )

    def test_cavity_three_way_archive_keeps_formal_case_separate(self):
        (case,) = self.registry("--case", "xval:cavity_three_way")
        self.assertEqual(case["current_acceptance"], "not_evaluated")
        archive = "development/verification/cavity_three_way"
        (variant,) = case["variants"]
        self.assertEqual(variant["results"], [f"{archive}/artifacts/comparison.json"])
        self.assertIn(f"{archive}/REPORT.md", variant["documentation"])
        self.assertIn(f"{archive}/mpi4py_shim/mpi4py/MPI.py", variant["evidence"])
        self.assertNotIn(f"{archive}/mpi4py_shim/mpi4py/MPI.py", variant["source"])
        original = json.loads((ROOT / variant["results"][0]).read_text())
        (completed,) = [spec for spec in original["specs"] if spec["W"] == 64 and spec["re"] == 100]
        self.assertFalse(completed["verdict"]["inter_tool_pass"])
        self.assertEqual(
            sum(spec["verdict"]["inter_tool_pass"] is None for spec in original["specs"]), 3
        )
        (formal,) = self.registry("--case", "benchmarks/verified/cavity/re100")
        self.assertNotEqual(formal["id"], case["id"])
        self.assertEqual(formal["current_acceptance"], "not_evaluated")

    def test_no_mcmp_partial_matrix_and_kernel_results_have_distinct_ownership(self):
        (layered,) = self.registry("--case", "xval:no_mcmp_layered_poiseuille")
        (kernel,) = self.registry("--case", "xval:no_mcmp_kernel_boundary")
        for case in (layered, kernel):
            self.assertEqual(case["current_acceptance"], "not_evaluated")
        layer_variant = layered["variants"][0]
        kernel_variant = kernel["variants"][0]
        self.assertEqual(
            layered["cross_validation"]["criteria"]["full_matrix_minimum_arms_existing_test"],
            15,
        )
        self.assertNotEqual(layer_variant["results"], kernel_variant["results"])
        partial = json.loads((ROOT / layer_variant["results"][0]).read_text())
        self.assertTrue(partial["quick"])
        self.assertEqual(len(partial["runs"]), 2)
        self.assertFalse(partial["verdict"]["all_declared_thresholds_pass"])
        ledger_path = (
            ROOT / "docs/architecture/migrations/round1-two-phase-package-authority-2026-11-28.json"
        )
        ledger = json.loads(ledger_path.read_text())["followup_evidence_registration"]
        self.assertFalse(ledger["full_matrix_recovered"])
        self.assertEqual(len(ledger["source_snapshots"]), 5)
        fresh_ledger_path = (
            ROOT / "docs/architecture/migrations/layered-poiseuille-full-replay-2026-11-28.json"
        )
        fresh = json.loads(fresh_ledger_path.read_text())
        self.assertFalse(fresh["historical_full_matrix_recovered"])
        self.assertEqual(fresh["fresh_run_count"], 21)
        self.assertFalse(fresh["all_declared_thresholds_pass"])
        for row in fresh["unchanged_original_assets"] + fresh["fresh_evidence"]:
            data = self.before_xval_root_retirement(row["path"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            self.assertEqual(len(data), row["size_bytes"])
        self.assertIn(str(fresh_ledger_path.relative_to(ROOT)), layer_variant["evidence"])
        self.assertTrue(
            all(row["actual_run_count"] == 2 and row["quick"] for row in ledger["source_snapshots"])
        )
        kernel_handoff_path = (
            ROOT / "docs/architecture/migrations/no-mcmp-kernel-boundary-handoff-2026-12-02.json"
        )
        handoff = json.loads(kernel_handoff_path.read_text())
        moved = {row["old_path"]: row["new_path"] for row in handoff["entries"]}
        aggregate = json.loads((ROOT / kernel_variant["results"][0]).read_text())
        chunks = {}
        for row in ledger["unchanged_gate_chunk_objects"]:
            path = moved[row["path"]]
            data = (ROOT / path).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            self.assertIn(path, kernel_variant["evidence"])
            chunks.update(json.loads(data))
        self.assertEqual(set(chunks), {f"G{i}" for i in range(1, 7)})
        self.assertEqual(chunks, aggregate["gates"])
        self.assertEqual(aggregate["gate_count"], 9)
        self.assertEqual(aggregate["gate_count_passed"], 9)
        offline = ledger["offline_aggregation"]
        self.assertTrue(offline["generated_bytes_match_original"])
        self.assertFalse(offline["solver_invoked"])
        self.assertEqual(offline["scientific_acceptance"], "not_evaluated")
        result = offline["result"]
        result_path = moved[result["path"]]
        self.assertIn(result_path, kernel_variant["results"])
        self.assertEqual(
            hashlib.sha256((ROOT / result_path).read_bytes()).hexdigest(), result["sha256"]
        )
        all_ids = {row["id"] for row in self.registry("--json")}
        self.assertTrue(
            set(ledger["new_case_ids"] + ledger["retained_distinct_case_ids"]) <= all_ids
        )

    def test_incomplete_xval_archives_are_discoverable_without_measured_results(self):
        ledger_path = (
            ROOT / "docs/architecture/migrations/xval-incomplete-archive-discovery-2026-12-01.json"
        )
        ledger = json.loads(ledger_path.read_text())
        records = {row["id"]: row for row in self.registry("--json")}
        for case_id in ledger["new_archive_only_case_ids"]:
            case = records[case_id]
            self.assertEqual(case["current_acceptance"], "not_evaluated")
            self.assertEqual(case["variants"][0]["results"], [])
            metadata = case["cross_validation"]
            self.assertEqual(metadata["evidence_state"], "historical_incomplete")
            self.assertTrue(metadata["historical_evidence_gap"]["missing_original_results"])
            self.assertIn(str(ledger_path.relative_to(ROOT)), case["variants"][0]["evidence"])
        inventory = json.loads(
            subprocess.check_output(
                [sys.executable, "tools/benchmark_registry.py", "--evidence-index"],
                cwd=ROOT,
            )
        )
        assets = {row["path"]: row for row in inventory["assets"]}
        self.assertEqual(inventory["untracked_declarations"], [])
        self.assertFalse(
            [
                row
                for row in assets.values()
                if row["path"].startswith("xval/") and not row["case_links"]
            ]
        )
        receipt = self.xval_revision_receipt()
        placement_ledgers = (
            "allen-cahn-pressure-evolution-placement-2026-12-02.json",
            "cavity-cpu-baseline-handoff-2026-12-03.json",
        )
        moves = {}
        for name in placement_ledgers:
            ledger_path = ROOT / "docs/architecture/migrations" / name
            for row in json.loads(ledger_path.read_text())["entries"]:
                moves[row["old_path"]] = row
        for case_id, paths in receipt["newly_associated_xval_paths"].items():
            self.assertEqual(records[case_id]["current_acceptance"], "not_evaluated")
            for original in paths:
                path = original
                if row := moves.pop(original, None):
                    self.assertNotIn(original, assets)
                    path = row["new_path"]
                    raw = (ROOT / path).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), row["current_sha256"])
                    if snapshot := row.get("prior_snapshot_path"):
                        self.assertEqual(
                            {link["case_id"] for link in assets[snapshot]["case_links"]},
                            {case_id},
                            snapshot,
                        )
                        raw = (ROOT / snapshot).read_bytes()
                    for edit in reversed(row["path_edits"]):
                        self.assertEqual(raw.count(edit["after"].encode()), 1)
                        raw = raw.replace(edit["after"].encode(), edit["before"].encode())
                    prior = receipt["associated_asset_fingerprints_at_base"][original]
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), prior["sha256"])
                    self.assertEqual(len(raw), prior["size_bytes"])
                self.assertEqual(
                    {link["case_id"] for link in assets[path]["case_links"]}, {case_id}, path
                )
        self.assertFalse(moves)
        transfer_path = (
            ROOT / "docs/architecture/migrations/scmp-planar-interface-archive-2026-12-02.json"
        )
        transfer = json.loads(transfer_path.read_text())
        moved = {row["old_path"]: row for row in transfer["entries"]}
        scmp = records[transfer["case_id"]]["variants"][0]
        related = {
            path for field in ("source", "config", "reference_files") for path in scmp[field]
        }
        for entry in transfer["entries"]:
            self.assertFalse((ROOT / entry["old_path"]).exists())
            self.assertIn(entry["new_path"], related)
            data = (ROOT / entry["new_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["candidate_sha256"])
        pte_receipt = "docs/architecture/migrations/pressure-tensor-xval-placement-2026-12-07.json"
        pte_placement = json.loads((ROOT / pte_receipt).read_text())
        pte_record = records[pte_placement["case_id"]]
        self.assertIn(pte_receipt, pte_record["variants"][0]["evidence"])
        self.assertEqual(pte_placement["scientific_acceptance"], "not_evaluated")
        self.assertEqual(len(pte_placement["entries"]), 12)
        self.assertEqual(
            subprocess.check_output(
                ["git", "ls-files", "--", pte_placement["retired_subdirectory"]],
                cwd=ROOT,
            ),
            b"",
        )
        for entry in pte_placement["entries"]:
            prior, current = entry["old_path"], entry["new_path"]
            self.assertNotIn(prior, assets)
            self.assertEqual(
                {link["case_id"] for link in assets[current]["case_links"]},
                {pte_placement["case_id"]},
                current,
            )
            raw = (ROOT / current).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["current_sha256"])
            moved[prior] = entry
        updated = {entry["path"]: entry for entry in pte_placement["updated_references"]}
        for path in ledger["new_associated_xval_paths"]:
            if path in moved:
                current = moved[path]["new_path"]
                if path.startswith(pte_placement["retired_subdirectory"] + "/"):
                    self.assertTrue(assets[current]["case_links"], current)
                else:
                    self.assertIn(current, related)
            else:
                self.assertTrue(assets[path]["case_links"], path)
        for row in ledger["unchanged_assets"]:
            if row["path"] in moved:
                entry = moved[row["path"]]
                self.assertEqual(entry["original_sha256"], row["original_sha256"])
                self.assertEqual(entry["original_size_bytes"], row["size_bytes"])
                continue
            path = row["path"]
            if path in updated:
                entry = updated[path]
                self.assertEqual(entry["original_sha256"], row["original_sha256"])
                self.assertEqual(entry["original_size_bytes"], row["size_bytes"])
                self.assertEqual(
                    hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), entry["current_sha256"]
                )
                continue
            if path == "src/tensorlbm/multiphase.py":
                self.assertIn(path, scmp["source"])
                self.assertTrue((ROOT / path).is_file())
                path = (
                    "development/verification/scmp-two-component-planar-interface/multiphase.py.txt"
                )
                self.assertIn(path, scmp["evidence"])
            data = (ROOT / path).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["original_sha256"], path)
            self.assertEqual(len(data), row["size_bytes"], row["path"])
        shim = "benchmarks/cross_validation/no_mcmp_layered_poiseuille/xval_history/XVAL-LBM-NO-MCMP-TWO-PHASE-ONLY/two_phase_only.py"
        self.assertEqual(
            assets[shim]["case_links"],
            [{"case_id": ledger["retained_existing_case_id"], "roles": ["evidence"]}],
        )

    def test_explicit_gap_cannot_replace_results_or_hide_recovered_assets(self):
        import copy
        from pathlib import PurePosixPath

        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from benchmark_registry import historical_evidence_gap_errors, tracked_files
        finally:
            sys.path.pop(0)
        path = (
            ROOT
            / "benchmarks/cross_validation/pressure_tensor_equilibrium_transplant_history/benchmark_case.json"
        )
        definition = json.loads(path.read_text())
        tracked = tracked_files(ROOT)
        self.assertEqual(
            historical_evidence_gap_errors(definition, tracked, is_canonical_xval=True), []
        )
        self.assertTrue(
            historical_evidence_gap_errors(definition, tracked, is_canonical_xval=False)
        )
        for update in (
            {"evidence": []},
            {"results": [definition["evidence"][0]]},
            {"historical_evidence_gap": {"reason": "", "missing_original_results": []}},
            {
                "historical_evidence_gap": {
                    "reason": "invalid path",
                    "missing_original_results": ["../outside"],
                }
            },
        ):
            invalid = copy.deepcopy(definition)
            invalid.update(update)
            self.assertTrue(
                historical_evidence_gap_errors(invalid, tracked, is_canonical_xval=True)
            )
        recovered = copy.deepcopy(definition)
        recovered["historical_evidence_gap"]["missing_original_results"] = [
            definition["evidence"][0]
        ]
        self.assertIn(PurePosixPath(definition["evidence"][0]), tracked)
        self.assertTrue(
            any(
                "now tracked" in error
                for error in historical_evidence_gap_errors(
                    recovered, tracked, is_canonical_xval=True
                )
            )
        )

    def test_retained_root_replay_distinguishes_measured_scopes_and_original_gap(self):
        import gzip

        ledger_path = "docs/architecture/migrations/retained-roots-real-replay-2026-12-01.json"
        ledger = json.loads((ROOT / ledger_path).read_text())
        pte, model = ledger["pressure_tensor"], ledger["suboff_checkpoint"]
        self.assertEqual(
            ledger["top_level_directories_before"], ledger["top_level_directories_after"]
        )
        self.assertEqual(ledger["retired_top_level_directories"], [])
        # Freeze the actual receipt artifacts, not the live numerical source.
        # The original source fingerprints refer to the immutable replay commit.
        placement = json.loads(
            (
                ROOT / "docs/architecture/migrations/pressure-tensor-xval-placement-2026-12-07.json"
            ).read_text()
        )
        link_change = next(
            row for row in placement["updated_references"] if "/replays/" in row["path"]
        )
        moved_runner = next(
            row for row in placement["entries"] if row["old_path"].endswith("/run_coupled_arm.py")
        )
        for row in pte["fresh_assets"] + model["fresh_assets"]:
            data = (ROOT / row["path"]).read_bytes()
            if row["path"] == link_change["path"]:
                self.assertEqual(hashlib.sha256(data).hexdigest(), link_change["current_sha256"])
                current = moved_runner["new_path"].encode()
                self.assertEqual(data.count(current), 1)
                data = data.replace(current, moved_runner["old_path"].encode())
            self.assertEqual(len(data), row["size_bytes"], row["path"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"], row["path"])
        for row in pte["raw_output_preservation"]:
            data = gzip.decompress((ROOT / row["raw_gzip_path"]).read_bytes())
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["uncompressed_original_sha256"])
            self.assertEqual(len(data), row["uncompressed_size_bytes"])
        records = self.registry("--case", pte["case_id"])
        self.assertEqual(len(records), 1)
        rec = records[0]
        variant = rec["variants"][0]
        self.assertEqual(rec["current_acceptance"], "not_evaluated")
        self.assertEqual(variant["results"], [])
        self.assertEqual(rec["cross_validation"]["evidence_state"], "historical_incomplete")
        self.assertFalse(
            subprocess.check_output(
                ["git", "ls-files", "--", pte["historical_original_result_missing"]], cwd=ROOT
            )
        )
        self.assertTrue({a["path"] for a in pte["fresh_assets"]} <= set(variant["evidence"]))
        frozen = json.loads(
            (
                ROOT
                / next(
                    a["path"]
                    for a in pte["fresh_assets"]
                    if a["path"].endswith("frozen-result.json")
                )
            ).read_text()
        )
        self.assertEqual(frozen["declared_frozen_scope"], pte["frozen_scope"])
        self.assertTrue(pte["frozen_scope"]["original_preregistered_G1_G2_G3_pass"])
        self.assertFalse(pte["frozen_scope"]["G2b_resolved_sigma_lt3pct_target"])
        self.assertNotIn("laplace_rel_error_max", frozen["predeclared"]["predeclared_thresholds"])
        self.assertEqual(pte["full_driver_exit_code"], 1)
        self.assertFalse(pte["full_driver_result_written"])
        self.assertEqual(pte["coupled_runner_exit_code"], 0)
        self.assertEqual(pte["coupled_scientific_verdict"], "FAIL")
        self.assertEqual(pte["coupled_nonfinite_radii"], [10.0, 12.0, 24.0])
        self.assertEqual(pte["coupled_completed_radii"], 1)
        self.assertEqual(pte["coupled_table_rows_passing"], 2)
        self.assertEqual(pte["archived_audit_comparison"]["matched_rows"], 13)
        self.assertFalse(pte["archived_audit_comparison"]["is_original_full_raw_result"])
        checkpoint = json.loads((ROOT / model["strict_load_receipt"]).read_text())
        original_checkpoint = next(
            row
            for row in model["unchanged_source_and_checkpoint_assets"]
            if row["path"] == "models/suboff_v0.3.pt"
        )
        self.assertEqual(checkpoint["sha256"], original_checkpoint["sha256"])
        self.assertEqual(checkpoint["size_bytes"], original_checkpoint["size_bytes"])
        self.assertEqual(checkpoint["base_commit"], ledger["base_main"])
        for side in ("encoder", "decoder"):
            self.assertTrue(checkpoint[side]["all_finite"])
            self.assertEqual(checkpoint[side]["missing_keys"], [])
            self.assertEqual(checkpoint[side]["unexpected_keys"], [])
        self.assertEqual(checkpoint["inference"], "not_run_no_original_input")
        self.assertEqual(model["external_versioned_download"], "not_verified")
        self.assertEqual(model["actual_inference"], "not_run_no_original_input")


if __name__ == "__main__":
    unittest.main()
