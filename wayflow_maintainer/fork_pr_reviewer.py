# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Fail-closed PR review and fork-only auto-merge policy gate for `AIKitLLC/wayflow`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from .gates import evaluate_vital_and_custom_policy

UPSTREAM_REPO = "oracle/wayflow"
DEFAULT_FORK_REPO = "AIKitLLC/wayflow"
UPSTREAM_OWNER = "tuannx"
AUTO_MERGE_BRANCH_RE = re.compile(r"^auto/(arcade|fix)-[A-Za-z0-9._/-]+$")


@dataclass(frozen=True)
class ForkPrCandidate:
    """Pull request metadata evaluated against fork-only auto-merge invariants."""

    target_repo: str
    head_repo: str
    head_branch: str
    base_branch: str
    pr_number: int
    vital_gates: Mapping[str, bool]
    extended_gates: Mapping[str, bool] | None = None
    custom_gates: tuple[dict[str, Any], ...] = ()
    has_secrets: bool = False


@dataclass(frozen=True)
class ForkPrReviewDecision:
    """Deterministic review verdict for a pull request."""

    pr_number: int
    target_repo: str
    head_branch: str
    auto_merge_eligible: bool
    requires_owner_approval: bool
    approval_owner: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pr_number": self.pr_number,
            "target_repo": self.target_repo,
            "head_branch": self.head_branch,
            "auto_merge_eligible": self.auto_merge_eligible,
            "requires_owner_approval": self.requires_owner_approval,
            "approval_owner": self.approval_owner,
            "reasons": list(self.reasons),
        }


class ForkPrReviewer:
    """Enforces fork-only `auto/arcade-*`/`auto/fix-*` auto-merge at 100% Vital+Custom gates."""

    def __init__(self, *, allowed_fork_repo: str = DEFAULT_FORK_REPO) -> None:
        if allowed_fork_repo.lower() == UPSTREAM_REPO.lower():
            raise ValueError(f"Upstream repository {UPSTREAM_REPO} cannot be registered for auto-merge")
        self.allowed_fork_repo = allowed_fork_repo

    def evaluate(self, candidate: ForkPrCandidate) -> ForkPrReviewDecision:
        reasons: list[str] = []

        if candidate.target_repo.lower() == UPSTREAM_REPO.lower():
            return ForkPrReviewDecision(
                pr_number=candidate.pr_number,
                target_repo=candidate.target_repo,
                head_branch=candidate.head_branch,
                auto_merge_eligible=False,
                requires_owner_approval=True,
                approval_owner=UPSTREAM_OWNER,
                reasons=(
                    f"Upstream repo {UPSTREAM_REPO} is strictly read-only; "
                    f"explicit {UPSTREAM_OWNER} approval required.",
                ),
            )

        if candidate.target_repo.lower() != self.allowed_fork_repo.lower():
            reasons.append(
                f"Target repo '{candidate.target_repo}' is not registered fork '{self.allowed_fork_repo}'."
            )
        if candidate.head_repo.lower() != candidate.target_repo.lower():
            reasons.append(
                f"Cross-repository PR ({candidate.head_repo} -> {candidate.target_repo}) is not auto-merge eligible."
            )
        if candidate.base_branch != "main":
            reasons.append(f"Base branch '{candidate.base_branch}' must be 'main'.")
        if not AUTO_MERGE_BRANCH_RE.match(candidate.head_branch.strip()):
            reasons.append(
                f"Head branch '{candidate.head_branch}' does not match auto/arcade-* or auto/fix-*."
            )
        if candidate.has_secrets:
            reasons.append("Redteam Doctrine secret scan flagged potential secret.")

        policy = evaluate_vital_and_custom_policy(
            candidate.vital_gates,
            candidate.extended_gates,
            list(candidate.custom_gates),
        )
        if policy["missing_vital_gates"]:
            reasons.append("Missing Vital Gates: " + ", ".join(policy["missing_vital_gates"]))
        if policy["failed_vital_gates"]:
            reasons.append("Failed Vital Gates: " + ", ".join(policy["failed_vital_gates"]))
        if policy["failed_extended_gates"]:
            reasons.append("Failed Extended Gates: " + ", ".join(policy["failed_extended_gates"]))
        if policy["failed_custom_gates"]:
            reasons.append("Failed Blocking Custom Gates: " + ", ".join(policy["failed_custom_gates"]))

        eligible = len(reasons) == 0
        return ForkPrReviewDecision(
            pr_number=candidate.pr_number,
            target_repo=candidate.target_repo,
            head_branch=candidate.head_branch,
            auto_merge_eligible=eligible,
            requires_owner_approval=not eligible,
            approval_owner=UPSTREAM_OWNER,
            reasons=tuple(
                reasons
                if not eligible
                else [
                    "Fork-only auto-merge branch passed 12/12 Vital Gates and all blocking Extended/Custom gates."
                ]
            ),
        )
