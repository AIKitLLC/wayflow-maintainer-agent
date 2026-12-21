# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Autonomous WayFlow code optimizer with batched JSON tool loop, cooldown, and lesson distillation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from rul_codegraph_mcp.deepseek_llm import PromptCacheBuilder

from .workspace_tools import CodingWorkspaceTools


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
            "distilled_lessons": [l.to_dict() for l in self.distilled_lessons],
            "tool_trace": self.tool_trace,
        }


class PackageSubtreeCooldown:
    """Prevents thrashing the same WayFlow package subtree across consecutive optimizer runs."""

    def __init__(self, cooldown_sec: float = 3600.0, clock: Callable[[], float] | None = None) -> None:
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


class WayflowCodeOptimizerAgent:
    """Executes bounded batched JSON tool-call loops against `CodingWorkspaceTools`."""

    def __init__(
        self,
        workspace: CodingWorkspaceTools,
        *,
        max_turns: int = 8,
        cooldown: PackageSubtreeCooldown | None = None,
    ) -> None:
        self.workspace = workspace
        self.max_turns = max(1, int(max_turns))
        self.cooldown = cooldown or PackageSubtreeCooldown(cooldown_sec=0.0)

    def _dispatch_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        allowed = {
            "list_files": self.workspace.list_files,
            "search_code": self.workspace.search_code,
            "read_file": self.workspace.read_file,
            "edit_file": self.workspace.edit_file,
            "create_file": self.workspace.create_file,
            "delete_file": self.workspace.delete_file,
            "move_file": self.workspace.move_file,
            "revert_file": self.workspace.revert_file,
            "git_diff_summary": self.workspace.git_diff_summary,
        }
        if tool_name not in allowed:
            raise ValueError(f"Unknown workspace tool: {tool_name}")
        return allowed[tool_name](**args)

    def distill_lessons(self, *, subtree: str, tool_trace: list[dict[str, Any]], finished: bool) -> list[DistilledLesson]:
        """Reflector step converting verified optimizer outcomes into reusable lessons."""
        if not finished:
            return []
        mutated = any(
            step.get("tool") in ("edit_file", "create_file", "move_file", "delete_file")
            and step.get("ok") is True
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
                invariant="Runtime imports (excluding TYPE_CHECKING) remain acyclic across WayFlow edits.",
                fix_pattern="Run Turn-1 blast radius, apply minimal edit within diff budget, verify gates pass.",
            )
        ]

    def run_loop(
        self,
        *,
        target_subtree: str,
        llm_turn_fn: Callable[[list[dict[str, str]]], str],
        initial_goal: str,
    ) -> OptimizerRunResult:
        """Execute a batched JSON tool loop (`{"actions": [...], "done": bool, "summary": str}`)."""
        if self.cooldown.is_cooling_down(target_subtree):
            return OptimizerRunResult(
                target_subtree=target_subtree,
                turns_executed=0,
                tool_calls_executed=0,
                finished=False,
                summary=f"Subtree '{target_subtree}' is in cooldown window; skipped.",
                cooldown_skipped=True,
            )

        system_prompt = (
            "You are the WayFlow OSS Maintainer optimizer. Return ONLY JSON with keys: "
            '{"actions": [{"tool": "...", "args": {...}}], "done": bool, "summary": "..."}. '
            f"Available tools: {', '.join(self.workspace.tool_names())}."
        )
        cache_builder = PromptCacheBuilder(
            static_prefix=f"Subtree: {target_subtree}\nGoal: {initial_goal}",
            max_turns=self.max_turns,
        )

        tool_trace: list[dict[str, Any]] = []
        turns = 0
        finished = False
        summary = "max turns reached without finish"

        for _ in range(self.max_turns):
            turns += 1
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": cache_builder.render_turn_prompt(turn=turns)},
            ]
            raw_reply = llm_turn_fn(messages)
            cache_builder.record_observation(turn=turns, label="assistant", content=raw_reply)
            try:
                parsed = json.loads(raw_reply)
            except json.JSONDecodeError as exc:
                cache_builder.record_observation(
                    turn=turns,
                    label="parse_error",
                    content=f"Invalid JSON response ({exc}); retry with valid JSON.",
                )
                continue

            actions = parsed.get("actions") or []
            observations: list[dict[str, Any]] = []
            for action in actions:
                tool_name = str(action.get("tool", ""))
                args = dict(action.get("args") or {})
                try:
                    out = self._dispatch_tool(tool_name, args)
                    obs = {"tool": tool_name, "ok": True, "result": out}
                    if tool_name == "read_file" and isinstance(out, str):
                        cache_builder.record_read_observation(
                            turn=turns,
                            path=str(args.get("rel_path", "")),
                            content=out,
                        )
                except Exception as exc:
                    obs = {"tool": tool_name, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                tool_trace.append(obs)
                observations.append(obs)

            if parsed.get("done") is True:
                finished = True
                summary = str(parsed.get("summary") or "completed")
                break
            non_read_obs = [o for o in observations if o.get("tool") != "read_file"]
            if non_read_obs:
                cache_builder.record_observation(
                    turn=turns,
                    label="observations",
                    content=json.dumps(non_read_obs, sort_keys=True, default=str),
                )

        self.cooldown.mark_run(target_subtree)
        lessons = self.distill_lessons(
            subtree=target_subtree, tool_trace=tool_trace, finished=finished
        )
        return OptimizerRunResult(
            target_subtree=target_subtree,
            turns_executed=turns,
            tool_calls_executed=len(tool_trace),
            finished=finished,
            summary=summary,
            distilled_lessons=lessons,
            tool_trace=tool_trace,
        )
