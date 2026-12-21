# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Python AST code-graph extraction with TYPE_CHECKING-aware runtime import cycle detection."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

DEFAULT_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".dogfood-venv",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
        "target",
    }
)


@dataclass(frozen=True)
class ModuleGraphInfo:
    """Extracted symbols and imports for a single Python source file."""

    module: str
    path: str
    classes: tuple[str, ...]
    functions: tuple[str, ...]
    runtime_imports: tuple[str, ...]
    type_checking_imports: tuple[str, ...]
    doc_summary: str


@dataclass
class PythonCodeGraph:
    """Aggregated Python module graph separated into runtime vs TYPE_CHECKING edges."""

    root: str
    modules: list[ModuleGraphInfo] = field(default_factory=list)
    runtime_edges: list[tuple[str, str]] = field(default_factory=list)
    type_checking_edges: list[tuple[str, str]] = field(default_factory=list)
    parse_errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def node_count(self) -> int:
        symbol_count = sum(len(m.classes) + len(m.functions) for m in self.modules)
        return len(self.modules) + symbol_count

    @property
    def edge_count(self) -> int:
        return len(self.runtime_edges) + len(self.type_checking_edges)

    def runtime_cycles(self) -> list[list[str]]:
        return detect_runtime_cycles(self.runtime_edges)

    def to_docs(self, max_docs: int = 500) -> list[dict[str, str]]:
        """Serialize modules into `rulite-mcp` `doc_ingest` records."""
        docs: list[dict[str, str]] = []
        for mod in self.modules[:max_docs]:
            body_parts = [
                f"module={mod.module}",
                f"path={mod.path}",
            ]
            if mod.classes:
                body_parts.append("classes=" + ",".join(mod.classes))
            if mod.functions:
                body_parts.append("functions=" + ",".join(mod.functions))
            if mod.runtime_imports:
                body_parts.append("runtime_imports=" + ",".join(mod.runtime_imports))
            if mod.type_checking_imports:
                body_parts.append("type_checking_imports=" + ",".join(mod.type_checking_imports))
            if mod.doc_summary:
                body_parts.append(mod.doc_summary)
            meta = (
                f"runtime_edges={len(mod.runtime_imports)};"
                f"tc_edges={len(mod.type_checking_imports)}"
            )
            docs.append(
                {
                    "id": f"py:{mod.module}",
                    "kind": "python_module",
                    "title": f"{mod.module} ({mod.path})",
                    "body": "\n".join(body_parts)[:8000],
                    "meta": meta,
                }
            )
        return docs

    def blast_radius_local(self, seed_query: str, hops: int = 2) -> list[str]:
        """Compute deterministic reverse-dependency blast radius on runtime edges."""
        terms = [t for t in seed_query.lower().split() if t]
        if not terms:
            return []
        seeds: set[str] = set()
        for mod in self.modules:
            haystack = " ".join(
                [mod.module, mod.path, *mod.classes, *mod.functions, mod.doc_summary]
            ).lower()
            if any(term in haystack for term in terms):
                seeds.add(mod.module)
        if not seeds or hops <= 0:
            return sorted(seeds)

        reverse_adj: dict[str, set[str]] = {}
        for src, dst in self.runtime_edges:
            reverse_adj.setdefault(dst, set()).add(src)
        visited = set(seeds)
        frontier = set(seeds)
        for _ in range(hops):
            nxt: set[str] = set()
            for node in frontier:
                for caller in reverse_adj.get(node, ()):
                    if caller not in visited:
                        visited.add(caller)
                        nxt.add(caller)
            if not nxt:
                break
            frontier = nxt
        return sorted(visited)


def _is_type_checking_test(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_type_checking_test(v) for v in test.values)
    return False


def _resolve_relative_module(
    current_module: str, is_pkg: bool, level: int, module: str | None
) -> str:
    parts = current_module.split(".") if current_module else []
    base_parts = parts if is_pkg else parts[:-1]
    drop = max(0, level - 1)
    if drop > len(base_parts):
        anchor: list[str] = []
    else:
        anchor = base_parts[: len(base_parts) - drop]
    if module:
        return ".".join([*anchor, *module.split(".")])
    return ".".join(anchor)


def _module_name_for_path(root: Path, file_path: Path) -> tuple[str, bool]:
    rel = file_path.relative_to(root)
    parts = list(rel.with_suffix("").parts)
    is_pkg = parts[-1] == "__init__"
    if is_pkg:
        parts = parts[:-1]
    return ".".join(parts) or rel.stem, is_pkg


class _ImportVisitor(ast.NodeVisitor):
    """Collects runtime vs `if TYPE_CHECKING:` imports without confusing function-body scopes."""

    def __init__(self, current_module: str, is_pkg: bool) -> None:
        self._current_module = current_module
        self._is_pkg = is_pkg
        self._tc_depth = 0
        self.runtime_imports: list[str] = []
        self.type_checking_imports: list[str] = []

    def _record(self, target: str) -> None:
        if not target:
            return
        if self._tc_depth > 0:
            self.type_checking_imports.append(target)
        else:
            self.runtime_imports.append(target)

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_test(node.test):
            self._tc_depth += 1
            for stmt in node.body:
                self.visit(stmt)
            self._tc_depth -= 1
            for stmt in node.orelse:
                self.visit(stmt)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level and node.level > 0:
            base = _resolve_relative_module(
                self._current_module, self._is_pkg, node.level, node.module
            )
            if base:
                recorded_alias = False
                for alias in node.names:
                    if alias.name != "*":
                        self._record(f"{base}.{alias.name}")
                        recorded_alias = True
                if not recorded_alias:
                    self._record(base)
        elif node.module:
            recorded_alias = False
            for alias in node.names:
                if alias.name != "*":
                    self._record(f"{node.module}.{alias.name}")
                    recorded_alias = True
            if not recorded_alias:
                self._record(node.module)


def analyze_python_file(root: Path, file_path: Path) -> ModuleGraphInfo:
    """Parse a single `.py` file with `ast` and extract symbols + classified imports."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    mod_name, is_pkg = _module_name_for_path(root, file_path)
    classes: list[str] = []
    functions: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)

    visitor = _ImportVisitor(mod_name, is_pkg)
    visitor.visit(tree)
    doc = (ast.get_docstring(tree) or "").splitlines()
    summary = doc[0].strip() if doc else ""
    rel_path = file_path.relative_to(root).as_posix()
    return ModuleGraphInfo(
        module=mod_name,
        path=rel_path,
        classes=tuple(classes),
        functions=tuple(functions),
        runtime_imports=tuple(dict.fromkeys(visitor.runtime_imports)),
        type_checking_imports=tuple(dict.fromkeys(visitor.type_checking_imports)),
        doc_summary=summary,
    )


def _match_internal_target(target: str, known_modules: set[str]) -> str | None:
    if target in known_modules:
        return target
    parts = target.split(".")
    while len(parts) > 1:
        parts.pop()
        candidate = ".".join(parts)
        if candidate in known_modules:
            return candidate
    return None


def analyze_python_tree(
    root: str | Path,
    *,
    ignored_dirs: Iterable[str] = DEFAULT_IGNORED_DIRS,
    include_tests: bool = False,
) -> PythonCodeGraph:
    """Walk `root` and build a `PythonCodeGraph` using stdlib `ast`."""
    root_path = Path(root).resolve()
    ignored = set(ignored_dirs)
    if not include_tests:
        ignored.add("tests")
    graph = PythonCodeGraph(root=str(root_path))

    py_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(
            d for d in dirnames if d not in ignored and not d.endswith(".egg-info")
        )
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                py_files.append(Path(dirpath) / fname)

    for py_file in py_files:
        try:
            graph.modules.append(analyze_python_file(root_path, py_file))
        except (SyntaxError, UnicodeDecodeError, OSError) as exc:
            graph.parse_errors.append(
                {
                    "path": py_file.relative_to(root_path).as_posix(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    known = {m.module for m in graph.modules}
    rt_edges: set[tuple[str, str]] = set()
    tc_edges: set[tuple[str, str]] = set()
    for mod in graph.modules:
        for imp in mod.runtime_imports:
            resolved = _match_internal_target(imp, known)
            if resolved and resolved != mod.module:
                rt_edges.add((mod.module, resolved))
        for imp in mod.type_checking_imports:
            resolved = _match_internal_target(imp, known)
            if resolved and resolved != mod.module:
                tc_edges.add((mod.module, resolved))

    graph.runtime_edges = sorted(rt_edges)
    graph.type_checking_edges = sorted(tc_edges)
    return graph


def detect_runtime_cycles(edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Return all strongly connected components of size >= 2 (Tarjan's algorithm)."""
    adj: dict[str, list[str]] = {}
    nodes: set[str] = set()
    for src, dst in edges:
        if src == dst:
            continue
        adj.setdefault(src, []).append(dst)
        nodes.add(src)
        nodes.add(dst)

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in sorted(adj.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                component.append(w)
                if w == node:
                    break
            if len(component) >= 2:
                cycles.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)

    return sorted(cycles)
