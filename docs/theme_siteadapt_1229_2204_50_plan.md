# Strict production MemTotal contract — experiment plan

Task: `theme-siteadapt-1229-2204-50`

## Decision and alternatives

The generic node-class tool must not turn a malformed memory probe into a
performance-comparison label. Two alternatives were considered:

1. keep the current lenient parser and document its limitations;
2. enforce a strict contract only in the production `mem_total_kb` path while
   preserving the public lenient `parse_meminfo` helper.

Alternative 2 is selected because it closes the evidence-integrity gap without
breaking callers that use `parse_meminfo` for exploratory display.

## Hypothesis and metrics

A strict parser will reject every predeclared malformed `MemTotal` document
while accepting every valid control. Primary metrics are:

- malformed cases accepted by the baseline and fixed API;
- malformed cases accepted by the baseline and fixed CLI;
- valid controls accepted by the fixed API and CLI;
- unexpected exception types and crashes;
- saved-evidence replay mismatch count.

## Predeclared cases and thresholds

Malformed cases: duplicate, zero, negative, non-integer decimal, missing unit,
wrong unit, extra token, leading plus, leading whitespace, missing value,
missing key, non-numeric value, embedded duplicate with indentation, and NUL
suffix. All 14 must be rejected.

Valid controls: ordinary fast record, ordinary slow record, exact threshold,
threshold minus one, tab-separated fields, and CRLF input. All 6 must pass.

Acceptance requires 14/14 API rejections as `ValueError`, 14/14 CLI rejections
with nonzero status and empty stdout, 6/6 valid API and CLI controls, zero
crashes, and zero replay mismatches. No tolerance or threshold is tuned after
observing results.

## Variables and confounders

The parser source is the only changed variable. Inputs are fixed synthetic
meminfo documents; classification thresholds and record schemas are unchanged.
CLI checks use fresh subprocesses and temporary files. The baseline is loaded
from the recorded pre-change commit, not reimplemented.

## Repetitions and environment

Each case is evaluated once per implementation because the parser is
deterministic. The full pytest suite and evidence replay provide independent
repeatability checks. Only the container CPU is used; no remote job is needed.

## Analysis and limits

Results are recorded verbatim in JSON and rendered tables in Markdown. The
audit proves parser contract behavior, not the correctness of memory-based
node classification on any real fleet. Independent review remains pending.
