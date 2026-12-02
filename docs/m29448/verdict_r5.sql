-- m29448 (rework round 5) GAP-PP-3-adjoint-ootc
-- Numbers read programmatically from artifacts/ adjoint_ootc_acceptance/results.json + inversion_convergence.json
BEGIN;
INSERT INTO tensor_benchmark_cases
    (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, passed_at)
VALUES (
    'GAP-PP-3-adjoint-ootc',
    'CASE-OOTC-ADJOINT-FULLSCALE-TAU-INVERSION',
    'BPTT full-trajectory gradient (Griewank-Walther checkpointing theory); independent central-difference FD h=1e-4; directional FD of dJ/df0 h=1e-5; machine-generated from artifacts/adjoint_ootc_acceptance/results.json',
    '|dJ_ootc - dJ_bptt|/|dJ_bptt| = 0.0e+00 at N=128^2, T=10^4, k=100; OOTC peak 0.259 GiB vs gate 8 GiB; BPTT peak 11.02 GiB (42.5x, why OOTC); BPTT vs central FD 3.36e-06; dJ/df0 directional FD 7.7e-11',
    '1e-5 (gradient) / 8 GiB (memory)',
    'TensorLBM',
    'passed',
    now()
);
INSERT INTO tensor_maturity_verdicts
    (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
    'TensorLBM',
    'm29448 GAP-PP-3-adjoint-ootc',
    29448,
    5,
    '{"impl_files": ["src/tensorlbm/adjoint_ootc/__init__.py", "src/tensorlbm/adjoint_ootc/bptt.py", "src/tensorlbm/adjoint_ootc/ootc.py", "src/tensorlbm/adjoint_ootc/lbm2d.py", "src/tensorlbm/adjoint_ootc/inversion.py"], "impl_notes": "bptt.py:b_action_t implements the TRANSPOSED collision Jacobian B^T (the m15705 root-cause fix: forward B != B^T for the non-symmetric feq Jacobian); ootc_gradient reproduces bptt_gradient bit-for-bit via Griewank-Walther checkpointing (disk memmap, O(k*N*Q) memory); invert_tau is a safeguarded bracketed-Newton/Illinois driver that converges to the objective stationary point.", "entry": "from tensorlbm.adjoint_ootc import ootc_gradient, bptt_gradient, invert_tau (verified: PYTHONPATH=src python3 -c \"from tensorlbm.adjoint_ootc import ootc_gradient, bptt_gradient, invert_tau\" -> OK)", "run_artifacts": ["artifacts/adjoint_ootc_acceptance/results.json", "artifacts/adjoint_ootc_acceptance/inversion_convergence.json"], "tests": ["tests/test_adjoint_ootc.py (13 passed)", "tests/test_adjoint_inversion.py (16 passed)", "tests/test_adjoint_field_gradient.py (6 passed)", "tests/test_fixed_point_adjoint.py (185 lines)"], "integration_callers": ["from tensorlbm.adjoint_ootc.bptt import bptt_gradient", "from tensorlbm.adjoint_ootc.ootc import ootc_gradient", "from tensorlbm.adjoint_ootc import invert_tau", "src/tensorlbm/diff3d.py: full_bptt_gradient (3D D3Q19, same out-of-core checkpointing idea)"], "benchmark": {"anchor_slug": "GAP-PP-3-adjoint-ootc", "case_name": "CASE-OOTC-ADJOINT-FULLSCALE-TAU-INVERSION", "metric": "|dJ_ootc - dJ_bptt|/|dJ_bptt| = 0.0e+00 at N=128^2, T=10^4, k=100; OOTC peak 0.259 GiB vs gate 8 GiB; BPTT peak 11.02 GiB (42.5x, why OOTC); BPTT vs central FD 3.36e-06; dJ/df0 directional FD 7.7e-11", "ref": "BPTT full-trajectory gradient (Griewank-Walther checkpointing theory; independent central-difference FD)", "got": "OOTC gradient 0.0e+00 rel vs BPTT (bit-identical); inversion tau*=0.800000000000 rel 5.3e-14 vs tau_true=0.8", "tolerance": "1e-5 (gradient) / 8 GiB (memory)", "pass": true}, "repro_cmd": "PYTHONPATH=src python3 scripts/verify_ootc_acceptance.py && PYTHONPATH=src python3 scripts/ootc_inversion_acceptance.py --N 64 --T 1000", "external_anchor": "Griewank & Walther (2008) Evaluating Derivatives 2nd ed. ch.2 (adjoint/checkpointing theory); independent verification: central-difference FD (h=1e-4) + directional FD of dJ/df0 (h=1e-5)", "cluster_job": "cj7017 (n330, full-scale acceptance, rc=0) + cj7019 (n330, inversion convergence, rc=0)", "defects_fixed": ["bptt.py:b_action_t: TRANSPOSED collision Jacobian B^T (m15705 root cause: forward B contraction gave 382169% gradient error; fixed to B^T gives bit-identical OOTC==BPTT)", "inversion.py:invert_tau: safeguarded bracketed-Newton/Illinois driver (first-pass 12-step steepest descent left tau at 20% rel error; now converges to 5e-14)"], "checks_not_run": ["3D/other collision models (MRT/TRT) not in scope", "wall-boundary parameter inversion (only tau + initial-field in scope)"], "cited_kb": [], "report": "docs/m29448/REPORT.md", "numbers": "artifacts/adjoint_ootc_acceptance/results.json + inversion_convergence.json"}'::jsonb,
    'm29448-r5'
);
COMMIT;
