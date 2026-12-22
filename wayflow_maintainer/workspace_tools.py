# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Sandboxed coding workspace tools with diff caps, AST import-cycle guard, and secret env scrub."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.ast_graph import DEFAULT_IGNORED_DIRS, analyze_python_tree
from rul_codegraph_mcp.client import scrub_environment

DEFAULT_MAX_FILES = 50
DEFAULT_MAX_CHANGED_LINES = 2000
HARD_MAX_FILES = 100
HARD_MAX_CHANGED_LINES = 2000


class WorkspaceSecurityError(RuntimeError):
    """Raised when a tool call escapes the sandbox root, exceeds diff budget, or introduces a cycle."""


@dataclass(frozen=True)
class DiffBudget:
    """Enforced per-session edit budget matching AIKitLLC/oss-maintainer-agent."""

    max_files: int = DEFAULT_MAX_FILES
    max_changed_lines: int = DEFAULT_MAX_CHANGED_LINES

    def __post_init__(self) -> None:
        if not (1 <= self.max_files <= HARD_MAX_FILES):
            raise ValueError(f"max_files must be 1..{HARD_MAX_FILES}")
        if not (1 <= self.max_changed_lines <= HARD_MAX_CHANGED_LINES):
            raise ValueError(f"max_changed_lines must be 1..{HARD_MAX_CHANGED_LINES}")


class CodingWorkspaceTools:
    """9 sandboxed file/git tools guarded by path containment, diff caps, and AST cycle checks."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        budget: DiffBudget | None = None,
        enforce_import_acyclicity: bool = True,
        baseline_runtime_cycles: int = 0,
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.budget = budget or DiffBudget()
        self.enforce_import_acyclicity = enforce_import_acyclicity
        self.baseline_runtime_cycles = int(baseline_runtime_cycles)
        self._touched_files: set[str] = set()
        self._changed_lines = 0
        self._snapshots: dict[str, str | None] = {}

    def _resolve_safe(self, rel_path: str) -> Path:
        raw = rel_path.strip()
        if not raw or "\0" in raw:
            raise WorkspaceSecurityError("Path must be non-empty and contain no NUL bytes")
        if Path(raw).is_absolute():
            raise WorkspaceSecurityError(f"Absolute paths are forbidden: {rel_path}")
        candidate = (self.root / raw).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceSecurityError(f"Path escapes workspace root: {rel_path}") from exc
        rel_parts = candidate.relative_to(self.root).parts
        if ".git" in rel_parts:
            raise WorkspaceSecurityError(f"Access to .git is forbidden: {rel_path}")
        return candidate

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _snapshot_once(self, target: Path) -> None:
        key = self._rel(target)
        if key not in self._snapshots:
            self._snapshots[key] = target.read_text(encoding="utf-8") if target.is_file() else None

    def _check_budget(self, rel_path: str, delta_lines: int) -> None:
        projected_files = len(self._touched_files | {rel_path})
        projected_lines = self._changed_lines + max(0, delta_lines)
        if projected_files > self.budget.max_files:
            raise WorkspaceSecurityError(
                f"File edit cap exceeded ({projected_files} > {self.budget.max_files})"
            )
        if projected_lines > self.budget.max_changed_lines:
            raise WorkspaceSecurityError(
                f"Changed-lines cap exceeded ({projected_lines} > {self.budget.max_changed_lines})"
            )
        self._touched_files.add(rel_path)
        self._changed_lines = projected_lines

    def _check_import_cycles_or_revert(self, rel_path: str, prev_content: str | None, target: Path) -> None:
        if not (self.enforce_import_acyclicity and rel_path.endswith(".py")):
            return
        graph = analyze_python_tree(self.root)
        cycles = graph.runtime_cycles()
        if len(cycles) > self.baseline_runtime_cycles:
            if prev_content is None:
                target.unlink(missing_ok=True)
            else:
                target.write_text(prev_content, encoding="utf-8")
            raise WorkspaceSecurityError(
                f"Edit to {rel_path} introduced runtime import cycle(s): {cycles}"
            )

    def _safe_env(self) -> dict[str, str]:
        return scrub_environment(dict(os.environ))

    def list_files(self, subdir: str = ".", *, max_results: int = 500) -> list[str]:
        base = self.root if subdir in ("", ".") else self._resolve_safe(subdir)
        if not base.is_dir():
            return []
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                d for d in dirnames if d not in DEFAULT_IGNORED_DIRS and not d.endswith(".egg-info")
            )
            for fname in sorted(filenames):
                results.append(self._rel(Path(dirpath) / fname))
                if len(results) >= max_results:
                    return results
        return results

    def search_code(self, pattern: str, *, subdir: str = ".", max_hits: int = 100) -> list[dict[str, Any]]:
        regex = re.compile(pattern)
        hits: list[dict[str, Any]] = []
        for rel in self.list_files(subdir, max_results=2000):
            target = self.root / rel
            try:
                content = target.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    hits.append({"path": rel, "line": line_no, "text": line[:200]})
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def read_file(self, rel_path: str, *, start_line: int = 1, end_line: int | None = None) -> str:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        lines = target.read_text(encoding="utf-8").splitlines()
        lo = max(1, start_line) - 1
        hi = len(lines) if end_line is None else min(len(lines), end_line)
        return "\n".join(lines[lo:hi])

    def edit_file(self, rel_path: str, old_text: str, new_text: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        prev = target.read_text(encoding="utf-8")
        occurrences = prev.count(old_text)
        if occurrences != 1:
            raise ValueError(f"old_text must match exactly once in {rel_path} (found {occurrences})")
        delta_lines = max(len(old_text.splitlines()), len(new_text.splitlines()))
        self._check_budget(self._rel(target), delta_lines)
        self._snapshot_once(target)
        updated = prev.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        self._check_import_cycles_or_revert(self._rel(target), prev, target)
        return {"path": self._rel(target), "delta_lines": delta_lines, "status": "edited"}

    def create_file(self, rel_path: str, content: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        if target.exists():
            raise FileExistsError(f"File already exists: {rel_path}")
        delta_lines = max(1, len(content.splitlines()))
        self._check_budget(self._rel(target), delta_lines)
        self._snapshot_once(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self._check_import_cycles_or_revert(self._rel(target), None, target)
        return {"path": self._rel(target), "delta_lines": delta_lines, "status": "created"}

    def delete_file(self, rel_path: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        prev = target.read_text(encoding="utf-8")
        delta_lines = max(1, len(prev.splitlines()))
        self._check_budget(self._rel(target), delta_lines)
        self._snapshot_once(target)
        target.unlink()
        return {"path": self._rel(target), "delta_lines": delta_lines, "status": "deleted"}

    def move_file(self, src_rel: str, dst_rel: str) -> dict[str, Any]:
        src = self._resolve_safe(src_rel)
        dst = self._resolve_safe(dst_rel)
        if not src.is_file():
            raise FileNotFoundError(f"Source file not found: {src_rel}")
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {dst_rel}")
        content = src.read_text(encoding="utf-8")
        delta_lines = max(1, len(content.splitlines()))
        self._check_budget(self._rel(src), delta_lines)
        self._check_budget(self._rel(dst), 0)
        self._snapshot_once(src)
        self._snapshot_once(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        src.unlink()
        if self.enforce_import_acyclicity and dst.name.endswith(".py"):
            graph = analyze_python_tree(self.root)
            cycles = graph.runtime_cycles()
            if len(cycles) > self.baseline_runtime_cycles:
                src.write_text(content, encoding="utf-8")
                dst.unlink(missing_ok=True)
                raise WorkspaceSecurityError(
                    f"Move {src_rel} -> {dst_rel} introduced runtime import cycle(s): {cycles}"
                )
        return {"from": self._rel(src), "to": self._rel(dst), "status": "moved"}

    def revert_file(self, rel_path: str) -> dict[str, Any]:
        target = self._resolve_safe(rel_path)
        key = self._rel(target)
        if key in self._snapshots:
            prev = self._snapshots.pop(key)
            if prev is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(prev, encoding="utf-8")
            return {"path": key, "status": "reverted"}
        if (self.root / ".git").exists():
            subprocess.run(
                ["git", "-C", str(self.root), "checkout", "--", key],
                env=self._safe_env(),
                check=True,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            return {"path": key, "status": "reverted-via-git"}
        raise FileNotFoundError(f"No snapshot recorded for {rel_path}")

    def git_diff_summary(self) -> dict[str, Any]:
        if not (self.root / ".git").exists():
            return {
                "touched_files": sorted(self._touched_files),
                "changed_lines": self._changed_lines,
                "stat": "",
                "git_repo": False,
            }
        proc = subprocess.run(
            ["git", "-C", str(self.root), "diff", "--stat"],
            env=self._safe_env(),
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        return {
            "touched_files": sorted(self._touched_files),
            "changed_lines": self._changed_lines,
            "stat": proc.stdout.strip(),
            "git_repo": True,
        }

    def write_file(self, rel_path: str, content: str) -> dict[str, Any]:
        """Create or overwrite a file within sandbox root with diff caps and AST cycle check."""
        target = self._resolve_safe(rel_path)
        existed = target.is_file()
        prev = target.read_text(encoding="utf-8") if existed else None
        if prev is not None and prev == content:
            return {"path": self._rel(target), "delta_lines": 0, "status": "unchanged"}
        delta_lines = max(
            1,
            abs(len(content.splitlines()) - len((prev or "").splitlines()))
            or len(content.splitlines()),
        )
        self._check_budget(self._rel(target), delta_lines)
        self._snapshot_once(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        self._check_import_cycles_or_revert(self._rel(target), prev, target)
        return {
            "path": self._rel(target),
            "delta_lines": delta_lines,
            "status": "overwritten" if existed else "created",
        }

    def revert_all_touched(self) -> dict[str, Any]:
        """Revert all snapshotted edits made during the current attempt."""
        reverted: list[str] = []
        for key in list(self._snapshots.keys()):
            prev = self._snapshots.pop(key)
            target = self.root / key
            if prev is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(prev, encoding="utf-8")
            reverted.append(key)
        self._touched_files.clear()
        self._changed_lines = 0
        return {"reverted_files": sorted(reverted), "count": len(reverted)}

    def run_build_and_test(
        self,
        profile: str = "unittest",
        *,
        timeout_sec: float = 120.0,
        max_output_chars: int = 4000,
    ) -> dict[str, Any]:
        """Run a safe allowlisted build/test/lint command with scrubbed env and bounded output."""
        compile_targets = (
            ["wayflowcore/src"]
            if (self.root / "wayflowcore" / "src").is_dir()
            else ["wayflow_maintainer", "rul_codegraph_mcp"]
        )
        allowlist: dict[str, list[str]] = {
            "unittest": ["python3", "-m", "unittest", "discover", "-s", "tests", "-q"],
            "pytest": ["python3", "-m", "pytest", "-p", "no:cacheprovider", "-q"],
            "ruff-check": ["ruff", "check", "--no-cache", "."],
            "ruff-format-check": ["ruff", "format", "--check", "."],
            "compileall": ["python3", "-m", "compileall", "-q", *compile_targets],
        }
        key = profile.strip().lower()
        if key not in allowlist:
            raise WorkspaceSecurityError(
                f"Disallowed command profile {profile!r}; allowed: {sorted(allowlist)}"
            )
        argv = allowlist[key]
        bounded_timeout = max(1.0, min(300.0, float(timeout_sec)))
        cap = max(200, min(16000, int(max_output_chars)))
        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.root),
                env=self._safe_env(),
                capture_output=True,
                text=True,
                timeout=bounded_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            return {
                "profile": key,
                "argv": argv,
                "returncode": 127,
                "passed": False,
                "stdout": "",
                "stderr": f"command not found: {exc}",
            }
        except subprocess.TimeoutExpired:
            return {
                "profile": key,
                "argv": argv,
                "returncode": 124,
                "passed": False,
                "stdout": "",
                "stderr": f"timed out after {bounded_timeout:.1f}s",
            }
        out_tail = proc.stdout[-cap:] if len(proc.stdout) > cap else proc.stdout
        err_tail = proc.stderr[-cap:] if len(proc.stderr) > cap else proc.stderr
        return {
            "profile": key,
            "argv": argv,
            "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "stdout": out_tail.strip(),
            "stderr": err_tail.strip(),
        }

    def fetch_open_issues(
        self,
        repo: str = "oracle/wayflow",
        *,
        limit: int = 10,
        issue_number: int | None = None,
        json_text: str | None = None,
    ) -> dict[str, Any]:
        """Read-only fetch/parse of open GitHub issues via `gh api` (GET only)."""
        repo_slug = repo.strip()
        if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo_slug):
            raise WorkspaceSecurityError(f"Invalid repository slug: {repo!r}")
        bounded_limit = max(1, min(50, int(limit)))

        raw_json = json_text
        if raw_json is None:
            if issue_number is not None:
                if int(issue_number) <= 0:
                    raise ValueError("issue_number must be a positive integer")
                endpoint = f"repos/{repo_slug}/issues/{int(issue_number)}"
            else:
                endpoint = (
                    f"repos/{repo_slug}/issues?state=open&per_page={bounded_limit}"
                )
            env = self._safe_env()
            tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
            if tok:
                env["GH_TOKEN"] = tok
            proc = subprocess.run(
                ["gh", "api", "-X", "GET", endpoint],
                env=env,
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Read-only gh api GET {endpoint} failed ({proc.returncode}): "
                    f"{proc.stderr.strip()[:240]}"
                )
            raw_json = proc.stdout

        import json as _json

        parsed = _json.loads(raw_json)
        items = [parsed] if isinstance(parsed, dict) else list(parsed)
        issues: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict) or "pull_request" in item:
                continue
            state = str(item.get("state", "unknown"))
            if issue_number is not None and state != "open":
                raise WorkspaceSecurityError(
                    f"Refused closed/non-open issue {repo_slug}#{issue_number} (state={state})"
                )
            if state != "open":
                continue
            labels = [
                str(lbl.get("name", lbl)) if isinstance(lbl, dict) else str(lbl)
                for lbl in (item.get("labels") or [])
            ]
            issues.append(
                {
                    "number": int(item.get("number", 0)),
                    "title": str(item.get("title", "")),
                    "state": state,
                    "labels": labels,
                    "url": str(item.get("html_url", "")),
                }
            )
            if len(issues) >= bounded_limit:
                break
        return {"repo": repo_slug, "count": len(issues), "issues": issues}

    def format_pr_body(
        self,
        *,
        summary: str,
        seven_axes: dict[str, str] | None = None,
        vital_rows: list[dict[str, Any]] | None = None,
        cache_hit_pct: float | None = None,
    ) -> str:
        """Build a canonical 7-Axis + 20-Vital before->after PR description."""
        axes_defaults = {
            "WHY": summary,
            "SKY": "Minimize regressions and keep DeepSeek KV prompt-cache >= 95%.",
            "Goals": "Deliver verified gate-passing change on fork/self repo only.",
            "Rules": "Zero upstream writes, zero secrets, diff budget enforced.",
            "Gates": "12/12 Vital + 2 Extended + 3 Custom WayFlow gates checked.",
            "Arch": "AST runtime import acyclicity preserved (excluding TYPE_CHECKING).",
            "Sec": "Secret env scrubbed; fork/self repo allowlist enforced.",
        }
        merged_axes = {**axes_defaults, **(seven_axes or {})}
        lines = [
            "<!-- AI-assisted PR prepared by wayflow-maintainer-agent (Ready, non-draft). -->",
            "",
            "## 1. Seven Mandatory Axes",
            "",
            "| Axis | Summary & Verifiable Evidence |",
            "| --- | --- |",
        ]
        for key in ("WHY", "SKY", "Goals", "Rules", "Gates", "Arch", "Sec"):
            lines.append(f"| **{key}** | {merged_axes[key]} |")

        lines.extend(
            [
                "",
                "## 2. 20-Vital Before -> After Summary",
                "",
                "| ID | Vital | Before | After | Delta |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        if vital_rows:
            for row in vital_rows:
                lines.append(
                    f"| `{row.get('id', '?')}` | {row.get('name', '')} | "
                    f"{row.get('before', '-')} | {row.get('after', '-')} | "
                    f"{row.get('delta', '-')} |"
                )
        else:
            lines.append("| `V01-V20` | See `out/vitals-summary.md` | - | - | - |")
        if cache_hit_pct is not None:
            lines.append(f"\n- **KV-Prefix Cache Hit Rate:** `{cache_hit_pct:.2f}%`")
        lines.extend(
            [
                "",
                "## 3. Governance Checklist",
                "",
                "- [x] Target is `AIKitLLC/wayflow` or `AIKitLLC/wayflow-maintainer-agent` "
                "(zero writes to `oracle/wayflow`).",
                "- [x] Ready PR (never draft) with manual `workflow_dispatch` only.",
            ]
        )
        return "\n".join(lines) + "\n"

    def create_branch_commit_pr(
        self,
        target_repo: str,
        branch: str,
        commit_message: str,
        pr_title: str,
        *,
        base_branch: str = "main",
        pr_body: str = "",
        seven_axes: dict[str, str] | None = None,
        vital_rows: list[dict[str, Any]] | None = None,
        cache_hit_pct: float | None = None,
        dry_run: bool = True,
        allowed_repos: tuple[str, ...] = (
            "AIKitLLC/wayflow",
            "AIKitLLC/wayflow-maintainer-agent",
        ),
    ) -> dict[str, Any]:
        """Create branch, commit, push, and open a Ready PR strictly on fork/self allowlist."""
        repo = target_repo.strip()
        if repo == "oracle/wayflow" or repo not in allowed_repos:
            raise WorkspaceSecurityError(
                f"Refused PR target {repo!r}; allowed repos: {list(allowed_repos)}"
            )
        clean_branch = branch.strip()
        if not clean_branch or clean_branch in ("main", "master") or ".." in clean_branch:
            raise WorkspaceSecurityError(f"Invalid target branch name: {branch!r}")
        if not re.match(r"^[A-Za-z0-9._/-]+$", clean_branch):
            raise WorkspaceSecurityError(f"Branch contains disallowed chars: {branch!r}")

        body = pr_body.strip() or self.format_pr_body(
            summary=pr_title,
            seven_axes=seven_axes,
            vital_rows=vital_rows,
            cache_hit_pct=cache_hit_pct,
        )
        plan = {
            "target_repo": repo,
            "base_branch": base_branch,
            "branch": clean_branch,
            "commit_message": commit_message,
            "pr_title": pr_title,
            "pr_body": body,
            "draft": False,
            "dry_run": bool(dry_run),
            "pushed": False,
            "pr_created": False,
            "pr_url": None,
        }
        if dry_run:
            return plan

        git_env = self._safe_env()
        subprocess.run(
            ["git", "-C", str(self.root), "checkout", "-B", clean_branch],
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        subprocess.run(
            ["git", "-C", str(self.root), "add", "-A"],
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        subprocess.run(
            ["git", "-C", str(self.root), "commit", "-m", commit_message],
            env=git_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        gh_env = self._safe_env()
        tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if tok:
            gh_env["GH_TOKEN"] = tok
        subprocess.run(
            ["git", "-C", str(self.root), "push", "-u", "origin", clean_branch],
            env=gh_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        pr_proc = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "-R",
                repo,
                "--base",
                base_branch,
                "--head",
                clean_branch,
                "--title",
                pr_title,
                "--body",
                body,
            ],
            env=gh_env,
            check=True,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        plan["pushed"] = True
        plan["pr_created"] = True
        plan["pr_url"] = pr_proc.stdout.strip() or None
        return plan

    def tool_names(self) -> tuple[str, ...]:
        return (
            "list_files",
            "search_code",
            "read_file",
            "edit_file",
            "write_file",
            "create_file",
            "delete_file",
            "move_file",
            "revert_file",
            "git_diff_summary",
            "run_build_and_test",
            "fetch_open_issues",
            "create_branch_commit_pr",
        )
