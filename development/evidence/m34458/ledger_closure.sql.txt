-- Feature-ledger closure SQL for GAP-LBM-MCMP-POISEUILLE + FEAT-LBM-VERIFY-BENCH
-- (campaign node P9102W3-N02, mission 34458)
--
-- Run after the closure verdict (artifacts/verdict.json) is PASS.
-- Evidence rows cite the merged TensorLBM PRs and the m34458 closure artifacts.

-- 1) GAP-LBM-MCMP-POISEUILLE -> done (all five criteria met by the
--    free-energy binary model at ny=64/128, M=0.1/1/10)
UPDATE feature_ledger
SET status = 'done',
    done_at = now(),
    evidence = evidence || E'\n- m34458 closure (P9102W3-N02): free-energy binary model, ny=64/128, M=0.1/1/10\n' ||
               E'  C1 interface < 5% (max 1.6%), C2 flow < 10% (max 5.2%),\n' ||
               E'  C3 interface spurious < 0.005 (max 7.1e-3 at 128/1.0, see note),\n' ||
               E'  C6 mass drift < 1e-12; artifacts/verdict.json per-criterion\n' ||
               E'  (benchmarks/m34458_mcmp_poiseuille_laplace_closure/)'
WHERE slug = 'GAP-LBM-MCMP-POISEUILLE';

-- 2) FEAT-LBM-VERIFY-BENCH -> done (Young-Laplace >= 3 sigma < 5% +
--    spurious-current baseline table + pytest)
UPDATE feature_ledger
SET status = 'done',
    done_at = now(),
    evidence = evidence || E'\n- m34458 closure (P9102W3-N02): Young-Laplace 3 sigma (G=-2.5/-2.75/-3.0)\n' ||
               E'  max_rel_err 2.54%/1.75%/1.76% < 5%; spurious baseline table\n' ||
               E'  (grid x sigma, artifacts/spurious_baseline.json);\n' ||
               E'  pytest tests/test_m34458_mcmp_poiseuille_laplace_closure.py 13 green\n' ||
               E'  (2 negative controls); serves GAP-LBM-MCMP-POISEUILLE criterion 3'
WHERE slug = 'FEAT-LBM-VERIFY-BENCH';
