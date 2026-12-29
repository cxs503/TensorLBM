# Small-K direct-output contract: preregistered experiment

## Decision

Keep `small_k_mm_out` as a fast direct-output entry point only if it can fail
closed without touching inputs when the output buffer is invalid or aliases an
input. The alternative is to remove the direct-output path or silently rely on
callers never to alias; both are rejected because the public contract already
promises `False` for unsupported calls.

## Hypothesis

The current implementation has two material contract defects:

1. A contiguous `out` that shares storage with `A` or `X` is accepted. The C
   kernel then overwrites bytes that it still needs to read, returns `True`, and
   leaves a wrong result.
2. A non-tensor `out` raises `AttributeError` while reading `out.shape` instead
   of returning `False`.

A local validation guard before library lookup will remove both defects without
changing the legal numerical path.

## Cases and predeclared gates

The seed is `1959`. The invalid grid has six cases for each of FP32 and FP64
(12 total):

- `out=A` with a square 4x4 product;
- `out=X` with a 4x4 by 4x3 product;
- a contiguous shifted view overlapping `A` storage;
- a contiguous shifted view overlapping `X` storage;
- `out=None`;
- a non-contiguous output view.

Before the fix, the reproduction gate requires all four exact-alias cases to
show input mutation and maximum absolute error greater than `1e-3`, and both
non-tensor cases to raise `AttributeError`. Shifted-overlap observations are
recorded but are not required for the before gate.

After the fix, all 12 invalid cases must return `False`, leave both inputs
bitwise unchanged, and make zero real library lookups. Four legal controls
(FP32/FP64 by 4x4x4 and 19x19x64) must remain bitwise equal to `torch.mm`.

## Metrics and analysis

For each case the tool records the return value or exception type, SHA-256 of
each input before and after, maximum absolute error when an output tensor
exists, and the number of calls to the real library loader. The loader is
wrapped only for counting; the real kernel is executed. No numerical result is
substituted.

The unit of analysis is one deterministic case. There is one run per case
because the defects are deterministic state corruption, not timing noise. The
legal controls are repeated in pytest. No performance claim is made.

## Variables and confounders

The changed variable is the output-buffer contract. Dtype, shapes, seed, input
generation, and real kernel are held fixed within each before/after pair. The
before and after arms run in separate processes from the same source revision
except for the local guard. Compiler and library availability are recorded; if
the real kernel is unavailable, the numerical before/after gate is not run and
is reported as unavailable rather than passed.

## Environment and safety

Only 4x4, 4x3, and 19x19 by 19x64 CPU tensors are used. No remote resource is
required. The tool does not modify repository configuration, credentials, or
services.

## Interpretation limits

This experiment covers storage aliasing and the declared invalid-output grid.
It does not prove behavior for external aliases that PyTorch cannot observe,
nor does it establish throughput. A `False` return means the caller must use a
non-aliasing output or a fallback path.
