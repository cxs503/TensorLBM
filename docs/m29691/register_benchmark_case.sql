-- board-audit m29691: register the missing machine-referee row for
-- CASE-RT-INSTABILITY-ATWOOD (absent at delivery of m29678; precedent:
-- tensor_benchmark_cases id=236 registered by audit m29567 for m29172).
INSERT INTO tensor_benchmark_cases
  (anchor_slug, case_name, ref_source, metric, tolerance, repo, status, passed_at)
SELECT * FROM (VALUES (
  'CASE-RT-INSTABILITY-ATWOOD',
  'single-mode Rayleigh-Taylor A=1/2 (D2Q9 Boussinesq two-layer + Allen-Cahn interface, lam=64, g=2e-4, nu=5e-3, box 8x8 lam, a0=0.01 lam): linear spike growth rate vs closed form',
  'closed form sigma_visc = sqrt(A*g*k + nu^2*k^4) - nu*k^2, k=2*pi/lam (Chandrasekhar 1961 sec.92 equal-viscosity dispersion; Rayleigh 1883; Taylor 1950); locked in benchmarks/case_pool/rayleigh_taylor_atwood05/ref/ref_lock.py + ref_lock.json (sigma_visc=3.085464497242449e-03, sigma_inviscid=3.1332853432887507e-03); Tryggvason/Scardovelli/Zaleski 2011 spectral-DNS lineage (Crossref record + sha256 in ref/sources/)',
  '|sigma_sim/sigma_visc - 1|; sigma_sim = phi=0 interface amplitude, least squares on ln a, pre-declared window a/lam in [0.02,0.08]',
  '<=15% (case-pool pre-registered gate, run_case.py docstring). got: sigma_sim=2.772472580044335e-03 vs ref 3.085464497242449e-03 => err=-10.144077738630353% => PASS. Row registered by board-audit m29691 (absent at delivery); auditor independent re-run in m29691 tree reproduced all numbers bit-identically (2026-12-03)',
  'TensorLBM',
  'passed',
  now()
)) v WHERE NOT EXISTS (SELECT 1 FROM tensor_benchmark_cases WHERE anchor_slug='CASE-RT-INSTABILITY-ATWOOD');

