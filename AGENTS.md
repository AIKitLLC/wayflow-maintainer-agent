# Agents

This repository (`AIKitLLC/wayflow-maintainer-agent`) is the standalone self-dogfooding OSS Maintainer Agent for **`AIKitLLC/wayflow`** (fork of **`oracle/wayflow`**, strictly read-only upstream). Built with Python 3.12 stdlib-only core and dynamic `wayflowcore` binding (`Apache-2.0`).

## Source of Truth (SSOT)

1. **`maintainer.yaml`** — pair configuration (`oracle/wayflow` <-> `AIKitLLC/wayflow`), unified LLM provider (`deepseek` / `deepseek-flash` on `https://api.deepseek.com/v1`, key `DEEPSEEK_API_KEY`, overrides `DEEPSEEK_BASE_URL` / `OSM_DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` / `OSM_DEEPSEEK_MODEL`, optional OpenRouter/Gemini fallback), `rul-codegraph` MCP settings, diff budgets (`15f / 400L` default, `35f / 2000L` max), and all 12 Vital + 2 Extended + 3 Custom Gates.
2. **Orphan branch `triage-state`** — `metrics.jsonl`, `lessons.json`, `xref-index.json`, and `runtime-manifest.json`. Zero fabricated PRs, SHAs, benchmark scores (`unmappedClaims == 0`), or secrets.
3. **Central hub registry** — `AIKitLLC/oss-maintainer-agent` (`registry.yaml`) registers this repository for cross-framework learning (`OSS/Agent-Harness Guild (TS+Py+Cross)`).

## Merge, Upstream & Trigger Governance

1. **Fork Internal Auto-Merge (`auto/arcade-*`, `auto/fix-*`)**: Eligible on **`AIKitLLC/wayflow`** ONLY when **12/12 Vital Gates** plus all blocking Extended (`GATE-PUBLIC-API-COMPAT`, `GATE-SUPPLYCHAIN-HYGIENE`) and Custom Gates (`GATE-CUSTOM-WAYFLOW-*`) pass on the exact head SHA with `0` secret findings.
2. **Upstream Protection**: **`oracle/wayflow`** is **100% read-only**. Upstream PRs, issues, and comments are **never automated** and always require explicit owner (`tuannx`) approval.
3. **Workflow Triggers**: `.github/workflows/maintainer-loop.yml` uses manual **`workflow_dispatch` only**. Zero `schedule` / `cron` triggers.

## 7 Axes, 12 Vital Gates & 3 WayFlow Custom Gates

Every PR fills [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) with all 7 Mandatory Axes (`WHY`, `SKY`, `Goals`, `Rules`, `Gates`, `Arch`, `Sec`) and before -> after deltas across:

- **12 Vital Gates**: `GATE-BUILD-TEST`, `GATE-LINT-FORMAT`, `GATE-ARCADE-L1-L2`, `GATE-ARCADE-ATTEST`, `GATE-REDTEAM-DOCTRINE`, `GATE-DEFECT-PERSISTENCE-SYMMETRY`, `GATE-DEFECT-MULTIPASS-GUARD`, `GATE-DEFECT-EXCEPTION-CONTRACT`, `GATE-DEFECT-OBSERVABILITY-TRAJECTORY`, `GATE-RUL-CODEGRAPH`, `GATE-DOGFOOD-SELFHOST`, `GATE-SELF-REBUILD-RERUN`.
- **2 Extended Blocking Gates**: `GATE-PUBLIC-API-COMPAT`, `GATE-SUPPLYCHAIN-HYGIENE`.
- **3 Custom WayFlow Gates**:
  - `GATE-CUSTOM-WAYFLOW-CONVERSATION-SERDE` — lossless `FlowExecutionState` round-trip symmetry (`PROB-ALL-PERSISTENCE-ASYMMETRY`).
  - `GATE-CUSTOM-WAYFLOW-MCP-STDIO-CLEANUP` — MCP child subprocess cleanup & zero leaked secret env vars (`PROB-ALL-EXCEPTION-DRIFT`).
  - `GATE-CUSTOM-WAYFLOW-RUNTIME-IMPORT-ACYCLIC` — Python AST + `rul-codegraph` MCP (`lang="python"`) runtime import acyclicity excluding `TYPE_CHECKING`.

## Local Checks

```bash
python3 -m compileall -q wayflow_maintainer rul_codegraph_mcp
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
bash -n scripts/link-fork-wayflow.sh
```
