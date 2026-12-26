"""Static entrypoint census; imports are leads, not proof of runtime reuse."""
import argparse
import ast
import json
import sys
from pathlib import Path


def census(root):
    rows, errors = [], []
    for directory in ("examples", "benchmarks", "scripts"):
        for path in sorted((root / directory).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            try:
                tree = ast.parse(path.read_bytes(), filename=rel)
            except (SyntaxError, OSError, UnicodeError) as exc:
                errors.append({"path": rel, "error": str(exc)})
                continue
            imports = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    imports.update(a.name for a in n.names if a.name.split(".")[0] == "tensorlbm")
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] == "tensorlbm":
                    imports.update(n.module + "." + a.name for a in n.names)
            guard = any(isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                        and ast.unparse(n.test) in ("__name__ == '__main__'", "'__main__' == __name__")
                        for n in tree.body)
            rows.append({"path": rel, "main_guard": guard, "package_imports": sorted(imports),
                         "review": "package_import_present" if imports else "no_static_package_import"})
    return {"schema_version": 1, "files_scanned": len(rows)+len(errors), "parse_errors": errors,
            "main_guard_count": sum(r["main_guard"] for r in rows),
            "no_static_package_import_count": sum(not r["package_imports"] for r in rows),
            "rows": rows, "limitations": "No static import is not proof of standalone solver; imports are not proof of reuse."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = census(a.root)
    a.output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    for error in result["parse_errors"]:
        print(f'{error["path"]}: {error["error"]}', file=sys.stderr)
    if not result["files_scanned"]:
        print("No case entrypoint files were found.", file=sys.stderr)
    return int(not result["files_scanned"] or bool(result["parse_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
