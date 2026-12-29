# Streaming VJP table-cache evidence

Reproduce from the repository root:

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_2035_79_stream_vjp_cache.py \
  --out docs/theme_adapp_1229_2035_79/results.json \
  --markdown docs/theme_adapp_1229_2035_79/report.md \
  --iterations 20 --repeats 7
PYTHONPATH=src python3 tools/theme_adapp_1229_2035_79_stream_vjp_cache.py \
  --check docs/theme_adapp_1229_2035_79/results.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1229_2035_79_stream_vjp_cache.py \
  tests/test_stream_autograd.py tests/test_shared_vjp_collision.py \
  tests/test_gemm_step.py tests/test_differentiable_step_equivalence.py \
  --disable-warnings --maxfail=1
```

`results.json` contains raw per-repeat samples and is the source for every number
in `report.md`. `pytest.txt` is the captured regression output. `site_gate.txt`
records the strict site-information scan for every changed or added text file.
