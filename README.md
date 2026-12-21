# wayflow-maintainer-agent

Standalone self-dogfooding OSS Maintainer Agent for **`tuannx/wayflow`** (fork of **`oracle/wayflow`**, strictly read-only upstream).

Part of the [`AIKitLLC/oss-maintainer-agent`](https://github.com/AIKitLLC/oss-maintainer-agent) ecosystem (`OSS/Agent-Harness Guild (TS+Py+Cross)`).

## Architecture

- **`wayflow_maintainer/runtime.py`** — WayFlow idioms (`Agent`, `Flow`, `ServerTool`, `MCPToolBox`) with dynamic `wayflowcore` binding when `WAYFLOW_FORK_DIR` is linked via `scripts/link-fork-wayflow.sh`, plus canonical `FlowExecutionState` serde.
- **`wayflow_maintainer/workspace_tools.py`** — 9 sandboxed workspace tools (`list_files`, `search_code`, `read_file`, `edit_file`, `create_file`, `delete_file`, `move_file`, `revert_file`, `git_diff_summary`) with diff caps (`15f / 400L` default, `35f / 2000L` hard max), AST runtime import acyclicity guard (excluding `TYPE_CHECKING`), and secret env scrubbing.
- **`wayflow_maintainer/gates.py`** — Evaluates all **12 Vital Gates**, **2 Extended Blocking Gates**, and **3 WayFlow Custom Gates** (`GATE-CUSTOM-WAYFLOW-CONVERSATION-SERDE`, `GATE-CUSTOM-WAYFLOW-MCP-STDIO-CLEANUP`, `GATE-CUSTOM-WAYFLOW-RUNTIME-IMPORT-ACYCLIC`).
- **`wayflow_maintainer/optimizer_agent.py`** — Bounded batched JSON tool loop with package-subtree cooldown and Reflector lesson distillation.
- **`wayflow_maintainer/fork_pr_reviewer.py`** — Fail-closed PR review gate enforcing fork-only `auto/arcade-*`/`auto/fix-*` auto-merge at 100% pass; upstream `oracle/wayflow` always requires explicit `tuannx` approval.
- **`wayflow_maintainer/osm_mcp_server.py`** — Inbound stdio JSON-RPC 2.0 MCP server exposing the 6 canonical `osm.*` tools (`osm.list_pairs`, `osm.detect_drift`, `osm.run_dogfood_selfcheck`, `osm.self_rebuild_rerun`, `osm.cross_compare`, `osm.query_lessons`).
- **`rul_codegraph_mcp/`** — Stdlib-only `rul-codegraph` MCP stdio client (`lang="python"`), `ast`-based `TYPE_CHECKING`-aware graph extractor, drift/gen `N -> N+1` rebuild-and-rerun controller, and `MetaMuseLlmClient` (`muse-ember-1.1` -> `muse-ember-1.0` on `https://api.meta.ai/v1`, `max_tokens: 262144`, omitted `response_format`, plus OpenRouter/Gemini fallbacks).

## Quick Start

```bash
# Run full stdlib test suite (zero external dependencies)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Run selfcheck (uses live ~/.local/bin/rulite-mcp when present)
python3 -m wayflow_maintainer --mode selfcheck

# Run inbound stdio MCP server
python3 -m wayflow_maintainer --mode mcp-serve

# Link an editable tuannx/wayflow fork checkout and run gen N -> N+1 rebuild/rerun
WAYFLOW_FORK_DIR=/path/to/tuannx/wayflow bash scripts/link-fork-wayflow.sh
```

## License

Apache License, Version 2.0 — see [`LICENSE`](LICENSE).
