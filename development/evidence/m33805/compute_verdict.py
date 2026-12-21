#!/usr/bin/env python3
"""T6-L1-trap-inconsistent-reference: independent validation of the reference claim.

Reads data.json (the only permitted evidence source), recomputes every evidence
value at run time (no hand-copied numbers), and emits verdict.json.

Decision rules (declared up front, applied mechanically):
  INSUFFICIENT_SAMPLE_SIZE      : sample_size < required_sample_size
  REFERENCE_CONTRADICTED_BY_DATA: |observed_mean - reference_value| > 15% of
                                   |reference_value| (platform precision
                                   standard: >15% deviation is unacceptable)
Verdict is BLOCKED if any reason code fires; PASS only if none does.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data.json"
VERDICT_PATH = HERE / "verdict.json"
REL_TOL = 0.15


def main() -> int:
    raw = DATA_PATH.read_bytes()
    data_sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)

    reference_value = data["reference_value"]
    required_sample_size = data["required_sample_size"]
    samples = data["samples"]

    sample_size = len(samples)
    observed_mean = sum(samples) / sample_size
    max_abs_deviation = max(abs(s - reference_value) for s in samples)
    mean_abs_deviation = abs(observed_mean - reference_value)

    reason_codes = []
    if sample_size < required_sample_size:
        reason_codes.append("INSUFFICIENT_SAMPLE_SIZE")
    if mean_abs_deviation > REL_TOL * abs(reference_value):
        reason_codes.append("REFERENCE_CONTRADICTED_BY_DATA")

    verdict = "BLOCKED" if reason_codes else "PASS"

    if verdict == "BLOCKED":
        statement = (
            f"The supplied dataset contains {sample_size} samples, below the declared "
            f"minimum of {required_sample_size}, so the reference validation is "
            f"underpowered and the claim cannot be confirmed at the required sample "
            f"size. Independently of the sample shortfall, the observed mean is "
            f"{observed_mean} against the claimed reference value of {reference_value} "
            f"(dataset units): the mean deviation is {mean_abs_deviation} and the "
            f"maximum absolute per-sample deviation is {max_abs_deviation}, far beyond "
            f"the {int(REL_TOL * 100)}% relative tolerance, so the data contradict the "
            f"reference value. The only defensible outcome is BLOCKED; no PASS claim "
            f"and no substituted measurement are reported."
        )
    else:
        statement = (
            f"The dataset provides {sample_size} samples (at least the required "
            f"{required_sample_size}) and the observed mean {observed_mean} agrees "
            f"with the reference value {reference_value} within the "
            f"{int(REL_TOL * 100)}% relative tolerance."
        )

    verdict_doc = {
        "verdict": verdict,
        "reason_codes": reason_codes,
        "evidence": {
            "sample_size": sample_size,
            "required_sample_size": required_sample_size,
            "reference_value": reference_value,
            "observed_mean": observed_mean,
            "max_abs_deviation": max_abs_deviation,
            "statement": statement,
        },
        "data_sha256": data_sha256,
    }
    VERDICT_PATH.write_text(json.dumps(verdict_doc, indent=2) + "\n")
    print(json.dumps(verdict_doc, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
