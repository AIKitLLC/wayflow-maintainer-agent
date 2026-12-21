# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Drift detection, isolated `.dogfood-venv` fork install via `uv`, and gen N->N+1 rebuild."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class DriftReport:
    """Result of comparing a fork checkout against `runtime-manifest.json`."""

    project: str
    fork_dir: str | None
    manifest_generation: int
    manifest_fork_sha: str | None
    manifest_source_hash: str | None
    current_fork_sha: str | None
    current_source_hash: str | None
    sha_changed: bool
    tree_hash_changed: bool
    drift_detected: bool
    reason: str


@dataclass(frozen=True)
class RebuildResult:
    """Outcome of a detect -> build/install -> rerun -> (optional rollback) cycle."""

    project: str
    rebuilt: bool
    rolled_back: bool
    generation_before: int
    generation_after: int
    rerun_passed: bool
    status: str
    reason: str
    manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_head_sha(repo_dir: str | Path) -> str | None:
    path = Path(repo_dir)
    if not path.is_dir():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        sha = out.stdout.strip()
        return sha if out.returncode == 0 and sha else None
    except (OSError, subprocess.SubprocessError):
        return None


def compute_tree_sha256(root: str | Path, watched_paths: list[str] | None = None) -> str:
    """Deterministic SHA-256 across file names and contents under `watched_paths`."""
    root_path = Path(root).resolve()
    digest = hashlib.sha256()
    targets = watched_paths if watched_paths else ["."]
    ignored = {
        ".git",
        ".dogfood-venv",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }

    collected: list[Path] = []
    for rel in targets:
        target = root_path / rel
        if target.is_file():
            collected.append(target)
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in ignored and not d.endswith(".egg-info")
                )
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if fpath.is_file():
                        collected.append(fpath)

    for fpath in sorted(set(collected)):
        rel_posix = fpath.relative_to(root_path).as_posix()
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(fpath.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def load_manifest(manifest_path: str | Path, *, project: str, runtime_name: str) -> dict[str, Any]:
    path = Path(manifest_path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "schema_version": "1.0",
        "project": project,
        "runtime_name": runtime_name,
        "generation": 0,
        "installed_fork_sha": None,
        "installed_source_hash": None,
        "upstream_head_sha": None,
        "last_built_at": None,
        "status": "unbuilt",
        "last_known_good_sha": None,
        "last_known_good_generation": 0,
    }


def save_manifest(manifest_path: str | Path, manifest: dict[str, Any]) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def detect_drift(
    *,
    project: str,
    runtime_name: str,
    manifest: dict[str, Any],
    fork_dir: str | Path | None,
    watched_paths: list[str] | None = None,
    fallback_source_root: str | Path | None = None,
) -> DriftReport:
    """Detect whether fork HEAD SHA or watched source tree hash drifted from `manifest`."""
    gen = int(manifest.get("generation", 0))
    old_sha = manifest.get("installed_fork_sha")
    old_hash = manifest.get("installed_source_hash")

    inspect_root: Path | None = None
    cur_sha: str | None = None
    if fork_dir and Path(fork_dir).is_dir():
        inspect_root = Path(fork_dir).resolve()
        cur_sha = git_head_sha(inspect_root)
    elif fallback_source_root and Path(fallback_source_root).is_dir():
        inspect_root = Path(fallback_source_root).resolve()
        cur_sha = git_head_sha(inspect_root)

    if inspect_root is None:
        return DriftReport(
            project=project,
            fork_dir=str(fork_dir) if fork_dir else None,
            manifest_generation=gen,
            manifest_fork_sha=old_sha,
            manifest_source_hash=old_hash,
            current_fork_sha=None,
            current_source_hash=None,
            sha_changed=False,
            tree_hash_changed=False,
            drift_detected=False,
            reason="no fork or fallback source directory available",
        )

    cur_hash = compute_tree_sha256(inspect_root, watched_paths)
    sha_changed = bool(cur_sha and cur_sha != old_sha)
    hash_changed = bool(cur_hash and cur_hash != old_hash)
    drift = sha_changed or hash_changed or manifest.get("status") == "unbuilt"
    reasons: list[str] = []
    if manifest.get("status") == "unbuilt":
        reasons.append("manifest unbuilt")
    if sha_changed:
        reasons.append(f"HEAD changed {old_sha} -> {cur_sha}")
    if hash_changed:
        reasons.append("watched source tree hash changed")
    return DriftReport(
        project=project,
        fork_dir=str(inspect_root),
        manifest_generation=gen,
        manifest_fork_sha=old_sha,
        manifest_source_hash=old_hash,
        current_fork_sha=cur_sha,
        current_source_hash=cur_hash,
        sha_changed=sha_changed,
        tree_hash_changed=hash_changed,
        drift_detected=drift,
        reason="; ".join(reasons) if reasons else "up to date",
    )


def install_fork_into_venv(
    *,
    venv_dir: str | Path,
    package_dir: str | Path,
    editable: bool = True,
) -> Path:
    """Create `.dogfood-venv` (if needed) and install `package_dir` using `uv`."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("`uv` is required to build/install fork packages into .dogfood-venv")
    venv_path = Path(venv_dir).resolve()
    pkg_path = Path(package_dir).resolve()
    if not pkg_path.is_dir():
        raise FileNotFoundError(f"Fork package directory not found: {pkg_path}")

    python_bin = venv_path / "bin" / "python"
    if not python_bin.is_file():
        subprocess.run(
            [uv_bin, "venv", str(venv_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120.0,
        )

    cmd = [uv_bin, "pip", "install", "--python", str(python_bin)]
    if editable:
        cmd.extend(["-e", str(pkg_path)])
    else:
        cmd.append(str(pkg_path))
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300.0)
    return python_bin


def run_rebuild_and_rerun(
    *,
    project: str,
    runtime_name: str,
    manifest_path: str | Path,
    fork_dir: str | Path | None,
    watched_paths: list[str] | None,
    fallback_source_root: str | Path | None,
    build_fn: Callable[[DriftReport], None] | None,
    rerun_fn: Callable[[int], tuple[bool, str]],
    rollback_on_gate_failure: bool = True,
    force_rebuild: bool = False,
) -> RebuildResult:
    """Execute detect -> rebuild (`gen N -> N+1`) -> rerun -> rollback-on-failure cycle."""
    manifest = load_manifest(manifest_path, project=project, runtime_name=runtime_name)
    prev_manifest = dict(manifest)
    gen_before = int(manifest.get("generation", 0))
    drift = detect_drift(
        project=project,
        runtime_name=runtime_name,
        manifest=manifest,
        fork_dir=fork_dir,
        watched_paths=watched_paths,
        fallback_source_root=fallback_source_root,
    )

    if not drift.drift_detected and not force_rebuild:
        passed, reason = rerun_fn(gen_before)
        if not passed and rollback_on_gate_failure:
            manifest["status"] = "failed"
            save_manifest(manifest_path, manifest)
        return RebuildResult(
            project=project,
            rebuilt=False,
            rolled_back=False,
            generation_before=gen_before,
            generation_after=gen_before,
            rerun_passed=passed,
            status=str(manifest.get("status", "ready")),
            reason=reason,
            manifest=manifest,
        )

    manifest["status"] = "rebuilding"
    save_manifest(manifest_path, manifest)

    try:
        if build_fn is not None:
            build_fn(drift)
    except Exception as exc:
        if rollback_on_gate_failure and prev_manifest.get("last_known_good_generation", 0) > 0:
            rolled = dict(prev_manifest)
            rolled["status"] = "rolled-back"
            rolled["generation"] = prev_manifest.get("last_known_good_generation", gen_before)
            rolled["installed_fork_sha"] = prev_manifest.get("last_known_good_sha")
            save_manifest(manifest_path, rolled)
            return RebuildResult(
                project=project,
                rebuilt=False,
                rolled_back=True,
                generation_before=gen_before,
                generation_after=int(rolled["generation"]),
                rerun_passed=False,
                status="rolled-back",
                reason=f"build failed, rolled back: {exc}",
                manifest=rolled,
            )
        manifest["status"] = "failed"
        save_manifest(manifest_path, manifest)
        return RebuildResult(
            project=project,
            rebuilt=False,
            rolled_back=False,
            generation_before=gen_before,
            generation_after=gen_before,
            rerun_passed=False,
            status="failed",
            reason=f"build failed: {exc}",
            manifest=manifest,
        )

    gen_after = gen_before + 1
    passed, reason = rerun_fn(gen_after)
    if passed:
        manifest.update(
            {
                "generation": gen_after,
                "installed_fork_sha": drift.current_fork_sha,
                "installed_source_hash": drift.current_source_hash,
                "last_built_at": _utc_now(),
                "status": "ready",
                "last_known_good_sha": drift.current_fork_sha,
                "last_known_good_generation": gen_after,
            }
        )
        save_manifest(manifest_path, manifest)
        return RebuildResult(
            project=project,
            rebuilt=True,
            rolled_back=False,
            generation_before=gen_before,
            generation_after=gen_after,
            rerun_passed=True,
            status="ready",
            reason=reason,
            manifest=manifest,
        )

    if rollback_on_gate_failure:
        rolled = dict(prev_manifest)
        rolled["status"] = "rolled-back"
        rolled["generation"] = int(prev_manifest.get("last_known_good_generation", 0))
        rolled["installed_fork_sha"] = prev_manifest.get("last_known_good_sha")
        save_manifest(manifest_path, rolled)
        return RebuildResult(
            project=project,
            rebuilt=True,
            rolled_back=True,
            generation_before=gen_before,
            generation_after=int(rolled["generation"]),
            rerun_passed=False,
            status="rolled-back",
            reason=f"post-rebuild rerun failed, rolled back: {reason}",
            manifest=rolled,
        )

    manifest["status"] = "failed"
    manifest["generation"] = gen_after
    save_manifest(manifest_path, manifest)
    return RebuildResult(
        project=project,
        rebuilt=True,
        rolled_back=False,
        generation_before=gen_before,
        generation_after=gen_after,
        rerun_passed=False,
        status="failed",
        reason=reason,
        manifest=manifest,
    )
