# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only Python rul-codegraph MCP client, AST analyzer, and self-rebuild harness."""

from .ast_graph import (
    ModuleGraphInfo,
    PythonCodeGraph,
    analyze_python_tree,
    detect_runtime_cycles,
)
from .client import (
    SECRET_ENV_PATTERN,
    RuliteMcpClient,
    RuliteMcpError,
    build_codegraph_receipt,
    run_codegraph_session,
    scrub_environment,
)
from .meta_llm import (
    DEFAULT_META_BASE_URL,
    DEFAULT_META_MAX_OUTPUT_TOKENS,
    DEFAULT_META_MODEL,
    DEFAULT_META_MODEL_CHAIN,
    DEFAULT_META_PROVIDER,
    MetaCompletionResult,
    MetaLlmConfig,
    MetaLlmError,
    MetaMuseLlmClient,
    build_chat_completion_payload,
    resolve_meta_llm_config,
)
from .self_rebuild import (
    DriftReport,
    RebuildResult,
    compute_tree_sha256,
    detect_drift,
    git_head_sha,
    load_manifest,
    run_rebuild_and_rerun,
    save_manifest,
)

__all__ = [
    "DEFAULT_META_BASE_URL",
    "DEFAULT_META_MAX_OUTPUT_TOKENS",
    "DEFAULT_META_MODEL",
    "DEFAULT_META_MODEL_CHAIN",
    "DEFAULT_META_PROVIDER",
    "DriftReport",
    "MetaCompletionResult",
    "MetaLlmConfig",
    "MetaLlmError",
    "MetaMuseLlmClient",
    "ModuleGraphInfo",
    "PythonCodeGraph",
    "RebuildResult",
    "RuliteMcpClient",
    "RuliteMcpError",
    "SECRET_ENV_PATTERN",
    "analyze_python_tree",
    "build_chat_completion_payload",
    "build_codegraph_receipt",
    "compute_tree_sha256",
    "detect_drift",
    "detect_runtime_cycles",
    "git_head_sha",
    "load_manifest",
    "resolve_meta_llm_config",
    "run_codegraph_session",
    "run_rebuild_and_rerun",
    "save_manifest",
    "scrub_environment",
]
