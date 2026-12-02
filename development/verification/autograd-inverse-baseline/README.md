# Inverse-path baseline generator

Original historical tool: `scripts/gen_autograd_inverse_baseline.py` (bytes unchanged).
The current entry is [gen_autograd_inverse_baseline.py](gen_autograd_inverse_baseline.py).
From the checkout root, use a caller-owned output directory outside the checkout:

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python development/verification/autograd-inverse-baseline/gen_autograd_inverse_baseline.py --out /tmp/inverse-baseline
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src python development/verification/autograd-inverse-baseline/gen_autograd_inverse_baseline.py --check /tmp/inverse-baseline

The env-gated test in [test_autograd_inverse.py](../../../tests/test_autograd_inverse.py)
loads this generator. The migration used a freshly generated baseline at the
parent commit. It is not the missing pre-feature baseline from 02275f55;
no historical algorithm-invariance claim is made by this migration.
