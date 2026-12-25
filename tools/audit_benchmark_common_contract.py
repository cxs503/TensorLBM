"""Static benchmark review leads; never certify numerical or runtime reuse."""
import ast
import argparse
import json
import sys
from pathlib import Path
from audit_kernel_inventory import PATTERN


def audit(root):
    rows, errors = [], []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_bytes(), filename=rel)
        except (SyntaxError, OSError, UnicodeError) as exc:
            errors.append({"path": rel, "error": str(exc)})
            continue
        bindings = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] == "tensorlbm":
                for a in n.names:
                    if a.name != "*":
                        bindings[a.asname or a.name] = n.module + "." + a.name
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] == "tensorlbm":
                        bindings[a.asname or "tensorlbm"] = a.name if a.asname else "tensorlbm"
        overrides = []
        def package_target(node):
            name = ast.unparse(node)
            first, _, tail = name.partition(".")
            return bindings[first] + ("." + tail if tail else "") if first in bindings else None

        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)):
                target = package_target(n)
                if target:
                    overrides.append({"line": n.lineno, "target": target, "kind": "attribute_mutation"})
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("setattr", "delattr") and len(n.args) >= 2:
                target = package_target(n.args[0])
                if target:
                    overrides.append({"line": n.lineno, "target": target + "." + ast.unparse(n.args[1]), "kind": n.func.id})
        calls = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func)
                first, _, tail = name.partition(".")
                if first in bindings:
                    calls.add(bindings[first] + ("." + tail if tail else ""))
        local = [{"name": n.name, "line": n.lineno} for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and PATTERN.search(n.name)]
        rows.append({"path": rel, "named_package_calls": sorted(calls), "local_kernel_candidates": local,
                     "package_override_candidates": overrides,
                     "review_required": bool(local or not calls or overrides)})
    return {"files_scanned": len(rows)+len(errors), "parse_errors": errors,
            "files_with_package_override_candidates": sum(bool(r["package_override_candidates"]) for r in rows),
            "files_with_local_candidates": sum(bool(r["local_kernel_candidates"]) for r in rows),
            "files_without_named_package_calls": sum(not r["named_package_calls"] for r in rows),
            "rows": rows, "limitations": "Static names may be shadowed; indirect calls and references need review. No automatic compliance certification."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("benchmarks"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.root)
    a.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for error in result["parse_errors"]:
        print(f'{error["path"]}: {error["error"]}', file=sys.stderr)
    if not result["files_scanned"]:
        print("No benchmark Python files were found.", file=sys.stderr)
    return int(not result["files_scanned"] or bool(result["parse_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
