# Predeclared plan

- Repair only the missing hard-mask validation in the roll-stream differentiable GEMM step.
- Require 8/8 invalid masks to raise the same ValueError contract as the reference.
- Require 3/3 valid masks to preserve bitwise forward, VJP, and HVP parity.
- Run the new regression suite plus existing roll-stream and GEMM-step suites.
- Do not change tolerances, existing assertions, or valid-path arithmetic.
