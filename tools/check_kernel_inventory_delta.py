"""Compare inventories from base and candidate; fail on new exact-body pairs."""
import argparse
import itertools
import json
from pathlib import Path


def pairs(report):
    if report["schema_version"] != 1 or report["parse_errors"] or not report["files_scanned"]:
        raise ValueError("invalid or incomplete inventory")
    result = set()
    for group in report["exact_body_groups"]:
        identities = sorted({(row["path"], row["symbol"]) for row in group})
        result.update(itertools.combinations(identities, 2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        base = pairs(json.loads(args.base.read_text(encoding="utf-8")))
        candidate = pairs(json.loads(args.candidate.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    added = sorted(candidate - base)
    print(json.dumps({"new_duplicate_pairs": added, "removed_pairs": sorted(base - candidate)}, indent=2))
    return int(bool(added))


if __name__ == "__main__":
    raise SystemExit(main())
