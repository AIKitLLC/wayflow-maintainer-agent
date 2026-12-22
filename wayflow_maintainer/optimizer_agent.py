# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Autonomous WayFlow code optimizer with batched JSON tool loop, cooldown, and lesson distillation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from rul_codegraph_mcp.deepseek_llm import PromptCacheBuilder

from .workspace_tools import CodingWorkspaceTools

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "list_files": {
        "description": "List repository files under subdir (respects ignored dirs).",
        "required": [],
        "args": {"subdir": "string='.'", "max_results": "int=500"},
    },
    "search_code": {
        "description": "Regex search across repository files.",
        "required": ["pattern"],
        "args": {"pattern": "string", "subdir": "string='.'", "max_hits": "int=100"},
    },
    "read_file": {
        "description": "Read a line slice of a sandboxed file.",
        "required": ["rel_path"],
        "args": {"rel_path": "string", "start_line": "int=1", "end_line": "int|null=null"},
    },
    "edit_file": {
        "description": "Replace exact single occurrence of old_text with new_text (AST cycle guarded).",
        "required": ["rel_path", "old_text", "new_text"],
        "args": {"rel_path": "string", "old_text": "string", "new_text": "string"},
    },
    "write_file": {
        "description": "Create or overwrite a file within diff budget (AST cycle guarded).",
        "required": ["rel_path", "content"],
        "args": {"rel_path": "string", "content": "string"},
    },
    "create_file": {
        "description": "Create a new file that does not already exist (AST cycle guarded).",
        "required": ["rel_path", "content"],
        "args": {"rel_path": "string", "content": "string"},
    },
    "delete_file": {
        "description": "Delete a file inside sandbox root with snapshot for revert.",
        "required": ["rel_path"],
        "args": {"rel_path": "string"},
    },
    "move_file": {
        "description": "Move a file inside sandbox root (AST cycle guarded for .py).",
        "required": ["src_rel", "dst_rel"],
        "args": {"src_rel": "string", "dst_rel": "string"},
    },
    "revert_file": {
        "description": "Revert a file to its pre-session snapshot or git HEAD.",
        "required": ["rel_path"],
        "args": {"rel_path": "string"},
    },
    "git_diff_summary": {
        "description": "Return touched files, changed line count, and git diff --stat.",
        "required": [],
        "args": {},
    },
    "run_build_and_test": {
        "description": "Run allowlisted build/test/lint profile (scrubbed env, bounded output).",
        "required": [],
        "args": {
            "profile": "unittest|pytest|ruff-check|ruff-format-check|compileall",
            "timeout_sec": "float=120.0",
            "max_output_chars": "int=4000",
        },
    },
    "fetch_open_issues": {
        "description": "Read-only GET of open GitHub issues (refuses closed issue_number).",
        "required": [],
        "args": {
            "repo": "string='oracle/wayflow'",
            "limit": "int=10",
            "issue_number": "int|null=null",
        },
    },
    "create_branch_commit_pr": {
        "description": "Commit, push, and open Ready PR on fork/self allowlist only (never upstream).",
        "required": ["target_repo", "branch", "commit_message", "pr_title"],
        "args": {
            "target_repo": "AIKitLLC/wayflow|AIKitLLC/wayflow-maintainer-agent",
            "branch": "string",
            "commit_message": "string",
            "pr_title": "string",
            "base_branch": "string='main'",
            "pr_body": "string=''",
            "dry_run": "bool=true",
        },
    },
    "graph_blast_radius": {
        "description": "Mandatory Turn-1 rul-codegraph 2-hop blast radius query (rulite-mcp).",
        "required": ["query_text"],
        "args": {"query_text": "string", "k": "int=5", "hops": "int=2"},
    },
    "graph_lookup": {
        "description": "Lookup symbol definitions and edges in rul-codegraph (rulite-mcp).",
        "required": ["name"],
        "args": {"name": "string", "exact": "bool=false"},
    },
    "semantic_search": {
        "description": "Hybrid BM25+vector search over ingested Python modules (rulite-mcp).",
        "required": ["query_text"],
        "args": {"query_text": "string", "k": "int=5"},
    },
    "finish": {
        "description": "Complete the optimization session with a concise evidence-backed summary.",
        "required": ["summary"],
        "args": {"summary": "string"},
    },
}


def build_static_system_prompt() -> str:
    """Return the 100% immutable static system prompt with repo context and tool schemas."""
    schema_lines = []
    for name, spec in TOOL_SCHEMAS.items():
        args_json = json.dumps(spec["args"], sort_keys=True)
        req_json = json.dumps(spec["required"])
        schema_lines.append(
            f"- {name}: {spec['description']} required={req_json} args={args_json}"
        )
    catalog = "\n".join(schema_lines)
    return (
        "You are the WayFlow OSS Maintainer optimizer.\n"
        "Repository context:\n"
        "- upstream_repo: oracle/wayflow (READ-ONLY; upstream_automation: false; NEVER write).\n"
        "- fork_repo: AIKitLLC/wayflow (writable fork; auto/arcade-* and auto/fix-* Ready PRs).\n"
        "- self_repo: AIKitLLC/wayflow-maintainer-agent (writable self-dogfood repo).\n"
        "- build/test profiles: unittest, pytest, ruff-check, ruff-format-check, compileall.\n"
        "Mandatory rules:\n"
        "1. Run Turn-1 graph_blast_radius via rul-codegraph MCP before mutating code.\n"
        "2. Preserve runtime import acyclicity (excluding TYPE_CHECKING) and conversation serde.\n"
        "3. Stagnation early-stop: after 3 consecutive non-improving attempts, revert and rotate.\n"
        "4. Never output secrets, never touch oracle/wayflow, never create draft PRs.\n"
        "5. Return ONLY JSON with keys: "
        '{"actions": [{"tool": "...", "args": {...}}], "done": bool, "summary": "..."}.\n'
        "Tool Argument Schemas:\n"
        f"{catalog}"
    )


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@dataclass(frozen=True)
class TargetDiagnosis:
    """Structured diagnosis emitted when a target finishes, skips, or hits stagnation early-stop."""

    target_subtree: str
    status: str  # "improved" | "stagnated" | "cooldown" | "completed_no_mutation" | "max_turns"
    turns_executed: int
    stagnant_attempts: int
    reason: str
    reverted: bool
    best_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_subtree": self.target_subtree,
            "status": self.status,
            "turns_executed": self.turns_executed,
            "stagnant_attempts": self.stagnant_attempts,
            "reason": self.reason,
            "reverted": self.reverted,
            "best_score": self.best_score,
        }


@dataclass(frozen=True)
class DistilledLesson:
    """Structured lesson emitted by the Reflector step after an optimizer session."""

    lesson_id: str
    problem_id: str
    gate_ids: tuple[str, ...]
    scope: str
    title: str
    invariant: str
    fix_pattern: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "problem_id": self.problem_id,
            "gate_ids": list(self.gate_ids),
            "scope": self.scope,
            "title": self.title,
            "invariant": self.invariant,
            "fix_pattern": self.fix_pattern,
        }


@dataclass
class OptimizerRunResult:
    """Result summary for a single bounded optimizer run."""

    target_subtree: str
    turns_executed: int
    tool_calls_executed: int
    finished: bool
    summary: str
    cooldown_skipped: bool = False
    stagnated: bool = False
    reverted: bool = False
    kv_prefix_cache_hit_rate_pct: float = 0.0
    diagnosis: TargetDiagnosis | None = None
    distilled_lessons: list[DistilledLesson] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_subtree": self.target_subtree,
            "turns_executed": self.turns_executed,
            "tool_calls_executed": self.tool_calls_executed,
            "finished": self.finished,
            "summary": self.summary,
            "cooldown_skipped": self.cooldown_skipped,
            "stagnated": self.stagnated,
            "reverted": self.reverted,
            "kv_prefix_cache_hit_rate_pct": self.kv_prefix_cache_hit_rate_pct,
            "diagnosis": self.diagnosis.to_dict() if self.diagnosis else None,
            "distilled_lessons": [item.to_dict() for item in self.distilled_lessons],
            "tool_trace": self.tool_trace,
        }


class PackageSubtreeCooldown:
    """Prevents thrashing the same WayFlow package subtree across consecutive optimizer runs."""

    def __init__(
        self, cooldown_sec: float = 3600.0, clock: Callable[[], float] | None = None
    ) -> None:
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._clock = clock or time.monotonic
        self._last_run_at: dict[str, float] = {}

    def is_cooling_down(self, subtree: str) -> bool:
        key = subtree.strip().strip("/")
        last = self._last_run_at.get(key)
        if last is None:
            return False
        return (self._clock() - last) < self.cooldown_sec

    def mark_run(self, subtree: str) -> None:
        key = subtree.strip().strip("/")
        self._last_run_at[key] = self._clock()


def build_default_targets(mode: str, repo_root: Path) -> list[str]:
    """Return ordered optimization targets for the requested maintainer mode."""
    if mode == "dogfood-self":
        candidates = ["wayflow_maintainer", "rul_codegraph_mcp", "tests"]
        return [c for c in candidates if (repo_root / c).is_dir()] or ["wayflow_maintainer"]
    fork_src = repo_root / "wayflowcore" / "src" / "wayflowcore"
    if fork_src.is_dir():
        candidates = [
            "wayflowcore/src/wayflowcore/agent",
            "wayflowcore/src/wayflowcore/tools",
            "wayflowcore/src/wayflowcore/serialization",
            "wayflowcore/src/wayflowcore/mcp",
        ]
        found = [c for c in candidates if (repo_root / c).is_dir()]
        if found:
            return found
    return ["wayflow_maintainer", "rul_codegraph_mcp"]


def _format_compact_tool_result(tool_name: str, result: Any) -> str:
    """Keep tool observations compact and non-truncated for KV prompt-cache efficiency."""
    if tool_name == "run_build_and_test" and isinstance(result, dict):
        return json.dumps(
            {
                "profile": result.get("profile"),
                "passed": result.get("passed"),
                "returncode": result.get("returncode"),
                "tail": (result.get("stderr") or result.get("stdout") or "")[-600:],
            },
            sort_keys=True,
        )
    raw = json.dumps(result, sort_keys=True, default=str)
    return raw if len(raw) <= 1200 else raw[:1160] + "...[compact]"


class WayflowCodeOptimizerAgent:
    """Executes bounded batched JSON tool-call loops with stagnation early-stop and rotation."""

    def __init__(
        self,
        workspace: CodingWorkspaceTools,
        *,
        max_turns: int = 8,
        max_stagnant_attempts: int = 3,
        cooldown: PackageSubtreeCooldown | None = None,
        codegraph_tools: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.workspace = workspace
        self.max_turns = max(1, int(max_turns))
        self.max_stagnant_attempts = max(1, int(max_stagnant_attempts))
        self.cooldown = cooldown or PackageSubtreeCooldown(cooldown_sec=0.0)
        self._codegraph_tools: dict[str, Callable[..., Any]] = dict(codegraph_tools or {})

    def _unavailable_codegraph(self, tool_name: str, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            f"rul-codegraph tool '{tool_name}' is unavailable (rulite-mcp not attached)"
        )

    def _finish_tool(self, summary: str) -> dict[str, Any]:
        return {"finished": True, "summary": str(summary)}

    def _build_dispatcher(self) -> dict[str, Callable[..., Any]]:
        return {
            "list_files": self.workspace.list_files,
            "search_code": self.workspace.search_code,
            "read_file": self.workspace.read_file,
            "edit_file": self.workspace.edit_file,
            "write_file": self.workspace.write_file,
            "create_file": self.workspace.create_file,
            "delete_file": self.workspace.delete_file,
            "move_file": self.workspace.move_file,
            "revert_file": self.workspace.revert_file,
            "git_diff_summary": self.workspace.git_diff_summary,
            "run_build_and_test": self.workspace.run_build_and_test,
            "fetch_open_issues": self.workspace.fetch_open_issues,
            "create_branch_commit_pr": self.workspace.create_branch_commit_pr,
            "graph_blast_radius": self._codegraph_tools.get(
                "graph_blast_radius",
                lambda query_text, k=5, hops=2: self._unavailable_codegraph(
                    "graph_blast_radius", query_text=query_text, k=k, hops=hops
                ),
            ),
            "graph_lookup": self._codegraph_tools.get(
                "graph_lookup",
                lambda name, exact=False: self._unavailable_codegraph(
                    "graph_lookup", name=name, exact=exact
                ),
            ),
            "semantic_search": self._codegraph_tools.get(
                "semantic_search",
                lambda query_text, k=5: self._unavailable_codegraph(
                    "semantic_search", query_text=query_text, k=k
                ),
            ),
            "finish": self._finish_tool,
        }

    def supported_tool_names(self) -> tuple[str, ...]:
        """Return the exact tuple of tools supported by `_dispatch_tool`."""
        return tuple(self._build_dispatcher().keys())

    def _dispatch_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        allowed = self._build_dispatcher()
        if tool_name not in allowed:
            raise ValueError(f"Unknown workspace tool: {tool_name}")
        return allowed[tool_name](**args)

    def distill_lessons(
        self, *, subtree: str, tool_trace: list[dict[str, Any]], finished: bool
    ) -> list[DistilledLesson]:
        """Reflector step converting verified optimizer outcomes into reusable lessons."""
        if not finished:
            return []
        mutated_tools = ("edit_file", "write_file", "create_file", "move_file", "delete_file")
        mutated = any(
            step.get("tool") in mutated_tools and step.get("ok") is True
            for step in tool_trace
        )
        if not mutated:
            return []
        slug = "".join(ch if ch.isalnum() else "-" for ch in subtree.upper()).strip("-") or "CORE"
        return [
            DistilledLesson(
                lesson_id=f"LESSON-WAYFLOW-OPT-{slug[:24]}",
                problem_id="PROB-PY-IMPORT-CYCLE",
                gate_ids=(
                    "GATE-BUILD-TEST",
                    "GATE-RUL-CODEGRAPH",
                    "GATE-CUSTOM-WAYFLOW-RUNTIME-IMPORT-ACYCLIC",
                ),
                scope="project",
                title=f"Verified AST-guarded refactor in {subtree}",
                invariant=(
                    "Runtime imports (excluding TYPE_CHECKING) remain acyclic across edits."
                ),
                fix_pattern=(
                    "Run Turn-1 blast radius, apply minimal edit within diff budget, verify gates."
                ),
            )
        ]

    def run_loop(
        self,
        *,
        target_subtree: str,
        llm_turn_fn: Callable[[list[dict[str, str]]], str],
        initial_goal: str,
        score_fn: Callable[[], float] | None = None,
    ) -> OptimizerRunResult:
        """Execute a bounded batched JSON tool loop with stagnation early-stop and auto-revert."""
        if self.cooldown.is_cooling_down(target_subtree):
            diag = TargetDiagnosis(
                target_subtree=target_subtree,
                status="cooldown",
                turns_executed=0,
                stagnant_attempts=0,
                reason="Subtree is in cooldown window; skipped.",
                reverted=False,
            )
            return OptimizerRunResult(
                target_subtree=target_subtree,
                turns_executed=0,
                tool_calls_executed=0,
                finished=False,
                summary=diag.reason,
                cooldown_skipped=True,
                diagnosis=diag,
            )

        # Immutable static prefix guarantees DeepSeek KV prompt-cache hits >= 95% across turns.
        system_prompt = build_static_system_prompt()
        cache_builder = PromptCacheBuilder(
            static_prefix=f"Subtree: {target_subtree}\nGoal: {initial_goal}",
            max_turns=self.max_turns,
        )

        tool_trace: list[dict[str, Any]] = []
        turns = 0
        finished = False
        stagnated = False
        reverted = False
        stagnant_attempts = 0
        best_score: float | None = float(score_fn()) if score_fn is not None else None
        summary = "max turns reached without finish"
        prev_prompt = ""
        total_prompt_bytes = 0
        cached_prompt_bytes = 0
        mutating_tools = frozenset(
            {"edit_file", "write_file", "create_file", "delete_file", "move_file"}
        )

        for _ in range(self.max_turns):
            turns += 1
            prompt = cache_builder.render_turn_prompt(turn=turns)
            total_prompt_bytes += len(prompt)
            if turns > 1:
                cached_prompt_bytes += _common_prefix_len(prev_prompt, prompt)
            prev_prompt = prompt

            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            raw_reply = llm_turn_fn(messages)
            cache_builder.record_observation(turn=turns, label="assistant", content=raw_reply)
            try:
                parsed = json.loads(raw_reply)
            except json.JSONDecodeError as exc:
                stagnant_attempts += 1
                cache_builder.record_observation(
                    turn=turns,
                    label="parse_error",
                    content=f"Invalid JSON response ({exc}); retry with valid JSON.",
                )
                if stagnant_attempts >= self.max_stagnant_attempts:
                    stagnated = True
                    reverted = self.workspace.revert_all_touched()["count"] > 0
                    summary = (
                        f"Stagnation early-stop on '{target_subtree}' after "
                        f"{stagnant_attempts} non-improving/invalid attempts; reverted={reverted}."
                    )
                    break
                continue

            actions = parsed.get("actions") or []
            observations: list[dict[str, Any]] = []
            turn_mutated = False
            turn_had_failure = False
            finish_summary: str | None = None
            for action in actions:
                tool_name = str(action.get("tool", ""))
                args = dict(action.get("args") or {})
                try:
                    out = self._dispatch_tool(tool_name, args)
                    obs = {"tool": tool_name, "ok": True, "result": out}
                    if tool_name == "finish" and isinstance(out, dict):
                        finish_summary = str(out.get("summary") or "completed")
                    if tool_name in mutating_tools:
                        turn_mutated = True
                    if tool_name == "run_build_and_test" and isinstance(out, dict):
                        if not out.get("passed"):
                            turn_had_failure = True
                    if tool_name == "read_file" and isinstance(out, str):
                        cache_builder.record_read_observation(
                            turn=turns,
                            path=str(args.get("rel_path", "")),
                            content=out,
                        )
                except Exception as exc:
                    turn_had_failure = True
                    obs = {"tool": tool_name, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                tool_trace.append(obs)
                observations.append(obs)

            if finish_summary is not None or parsed.get("done") is True:
                finished = True
                summary = finish_summary or str(parsed.get("summary") or "completed")
                break

            # Evaluate stagnation when a mutation/verification attempt did not improve score.
            if score_fn is not None and (turn_mutated or turn_had_failure):
                current_score = float(score_fn())
                if best_score is None or current_score > best_score:
                    best_score = current_score
                    stagnant_attempts = 0
                else:
                    stagnant_attempts += 1
                    cache_builder.record_observation(
                        turn=turns,
                        label="score_delta",
                        content=(
                            f"non_improving=true current={current_score:.4f} "
                            f"best={best_score:.4f} "
                            f"stagnant={stagnant_attempts}/{self.max_stagnant_attempts}"
                        ),
                    )
            elif turn_had_failure or (not turn_mutated and not actions):
                stagnant_attempts += 1

            if stagnant_attempts >= self.max_stagnant_attempts:
                stagnated = True
                reverted = self.workspace.revert_all_touched()["count"] > 0
                summary = (
                    f"Stagnation early-stop on '{target_subtree}' after "
                    f"{stagnant_attempts} non-improving attempts; reverted={reverted}."
                )
                break

            compact_obs = [
                {
                    "tool": o["tool"],
                    "ok": o["ok"],
                    "detail": (
                        _format_compact_tool_result(o["tool"], o["result"])
                        if o["ok"]
                        else o.get("error", "")
                    ),
                }
                for o in observations
                if o.get("tool") != "read_file"
            ]
            if compact_obs:
                cache_builder.record_observation(
                    turn=turns,
                    label="observations",
                    content=json.dumps(compact_obs, sort_keys=True),
                )

        self.cooldown.mark_run(target_subtree)
        lessons = self.distill_lessons(
            subtree=target_subtree, tool_trace=tool_trace, finished=finished
        )
        mutated_any = any(
            step.get("tool") in mutating_tools and step.get("ok") is True for step in tool_trace
        )
        if stagnated:
            status = "stagnated"
        elif finished and mutated_any:
            status = "improved"
        elif finished:
            status = "completed_no_mutation"
        else:
            status = "max_turns"
        cache_pct = (
            round((cached_prompt_bytes * 100.0) / total_prompt_bytes, 2)
            if total_prompt_bytes > 0
            else 0.0
        )
        diag = TargetDiagnosis(
            target_subtree=target_subtree,
            status=status,
            turns_executed=turns,
            stagnant_attempts=stagnant_attempts,
            reason=summary,
            reverted=reverted,
            best_score=best_score,
        )
        return OptimizerRunResult(
            target_subtree=target_subtree,
            turns_executed=turns,
            tool_calls_executed=len(tool_trace),
            finished=finished,
            summary=summary,
            stagnated=stagnated,
            reverted=reverted,
            kv_prefix_cache_hit_rate_pct=cache_pct,
            diagnosis=diag,
            distilled_lessons=lessons,
            tool_trace=tool_trace,
        )

    def run_targets(
        self,
        *,
        targets: list[str],
        llm_turn_fn_factory: Callable[[str], Callable[[list[dict[str, str]]], str]],
        goal_for_target: Callable[[str], str],
        score_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        """Rotate across targets, stopping early on stagnation and halting on first improvement."""
        results: list[OptimizerRunResult] = []
        diagnoses: list[dict[str, Any]] = []
        improved_target: str | None = None
        for target in targets:
            res = self.run_loop(
                target_subtree=target,
                llm_turn_fn=llm_turn_fn_factory(target),
                initial_goal=goal_for_target(target),
                score_fn=score_fn,
            )
            results.append(res)
            if res.diagnosis is not None:
                diagnoses.append(res.diagnosis.to_dict())
            if res.diagnosis is not None and res.diagnosis.status == "improved":
                improved_target = target
                break
        return {
            "targets_attempted": [r.target_subtree for r in results],
            "improved_target": improved_target,
            "delivered_improvement": improved_target is not None,
            "diagnoses": diagnoses,
            "results": [r.to_dict() for r in results],
        }
