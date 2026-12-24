"""Static candidate inventory; identical AST bodies are leads, not proof of equivalence."""
import argparse
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

PATTERN = re.compile(r"(^|_)(collid\w*|collision\w*|stream\w*|equilibrium\w*|macroscopic\w*|moments?\w*|bounce_back\w*|boundary\w*|step\w*)(_|$)", re.I)


def normalized_body_digest(node, body):
    """Conservative alpha-renaming of parameters and assigned local names.

    Preserve attributes, global names, constants, operators and call keywords.
    Nested scopes are excluded; this is a review lead, not semantic proof.
    """
    tree = ast.Module(body=copy.deepcopy(body), type_ignores=[])
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                          ast.Lambda, ast.Global, ast.Nonlocal, ast.Import,
                          ast.ImportFrom, ast.comprehension)) for n in ast.walk(tree)):
        return None
    args = node.args
    params = args.posonlyargs + args.args + args.kwonlyargs
    if args.vararg:
        params.append(args.vararg)
    if args.kwarg:
        params.append(args.kwarg)
    names = {a.arg for a in params}
    names.update(n.id for n in ast.walk(tree)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    mapping = {}
    class Normalize(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in names:
                n.id = mapping.setdefault(n.id, "__local_" + str(len(mapping)))
            return n
    tree = Normalize().visit(tree)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def inventory(root):
    rows, errors, groups, normalized = [], [], {}, {}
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
                    row["normalized_body_sha256"] = normalized_body_digest(node, body)
                    rows.append(row)
                    if len(body) > 1 and row["normalized_body_sha256"]:
                        normalized.setdefault(row["normalized_body_sha256"], []).append(row)
                    if len(body) > 1:
                        groups.setdefault(digest, []).append(row)
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

        Visitor().visit(tree)
    return {"schema_version": 1, "files_scanned": len(files), "candidates": rows,
            "parse_errors": errors, "exact_body_groups": [g for g in groups.values() if len(g) > 1],
            "normalized_body_groups": [g for g in normalized.values() if len(g) > 1]}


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
