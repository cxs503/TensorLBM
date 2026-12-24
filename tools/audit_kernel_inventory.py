"""Static candidate inventory; identical AST bodies are leads, not proof of equivalence."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

PATTERN = re.compile(r"(^|_)(collid\w*|collision\w*|stream\w*|equilibrium\w*|macroscopic\w*|moments?\w*|bounce_back\w*|boundary\w*|step\w*)(_|$)", re.I)


def inventory(root):
    rows, errors, groups = [], [], {}
    files = sorted(root.rglob("*.py"))
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_bytes(), filename=rel)
        except (SyntaxError, UnicodeError, OSError) as exc:
            errors.append({"path": rel, "error": str(exc)})
            continue

        class Visitor(ast.NodeVisitor):
            def __init__(self):
                self.scope = []

            def visit_ClassDef(self, node):
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node):
                name = ".".join(self.scope + [node.name])
                if PATTERN.search(node.name):
                    body = node.body
                    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                        body = body[1:]
                    payload = ast.dump(ast.Module(body=body, type_ignores=[]), include_attributes=False)
                    digest = hashlib.sha256(payload.encode()).hexdigest()
                    row = {"path": rel, "symbol": name, "line": node.lineno,
                           "body_sha256": digest, "classification": "unreviewed",
                           "calls": sorted({ast.unparse(n.func) for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Call)})}
                    rows.append(row)
                    if len(body) > 1:
                        groups.setdefault(digest, []).append(row)
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

        Visitor().visit(tree)
    return {"schema_version": 1, "files_scanned": len(files), "candidates": rows,
            "parse_errors": errors, "exact_body_groups": [g for g in groups.values() if len(g) > 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("src/tensorlbm"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("root must be an existing directory")
    result = inventory(args.root)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return int(bool(result["parse_errors"]) or not result["files_scanned"])


if __name__ == "__main__":
    raise SystemExit(main())
