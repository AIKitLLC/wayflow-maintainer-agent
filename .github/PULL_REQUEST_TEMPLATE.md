<!--
  AI-assisted draft disclosure: if an agent prepared or assisted this PR, state it explicitly.
  Every claim must map to verifiable evidence (test name, artifact field, or commit SHA).
  No LLM judge. See AGENTS.md.
-->

## 1. Seven Mandatory Axes

| Axis | Summary & Verifiable Evidence |
| --- | --- |
| **WHY** | |
| **SKY** | |
| **Goals** | |
| **Rules** | |
| **Gates** | |
| **Arch** | |
| **Sec** | |

## 2. Vital Gates, Extended Gates & Custom WayFlow Gates

| Gate ID | Before | After | Delta | Passed? | Evidence |
| --- | --- | --- | --- | --- | --- |
| `GATE-BUILD-TEST` | | | | [ ] | `python3 -m unittest discover -s tests -v` |
| `GATE-LINT-FORMAT` | | | | [ ] | |
| `GATE-ARCADE-L1-L2` | | | | [ ] | |
| `GATE-ARCADE-ATTEST` | | | | [ ] | |
| `GATE-REDTEAM-DOCTRINE` | | | | [ ] | `0 / 0 / 0 / 0` required |
| `GATE-DEFECT-PERSISTENCE-SYMMETRY` | | | | [ ] | |
| `GATE-DEFECT-MULTIPASS-GUARD` | | | | [ ] | |
| `GATE-DEFECT-EXCEPTION-CONTRACT` | | | | [ ] | |
| `GATE-DEFECT-OBSERVABILITY-TRAJECTORY` | | | | [ ] | |
| `GATE-RUL-CODEGRAPH` | | | | [ ] | `codegraph-receipt.json` |
| `GATE-DOGFOOD-SELFHOST` | | | | [ ] | |
| `GATE-SELF-REBUILD-RERUN` | | | | [ ] | `runtime-manifest.json` |
| `GATE-PUBLIC-API-COMPAT` | | | | [ ] | |
| `GATE-SUPPLYCHAIN-HYGIENE` | | | | [ ] | |
| `GATE-CUSTOM-WAYFLOW-CONVERSATION-SERDE` | | | | [ ] | |
| `GATE-CUSTOM-WAYFLOW-MCP-STDIO-CLEANUP` | | | | [ ] | |
| `GATE-CUSTOM-WAYFLOW-RUNTIME-IMPORT-ACYCLIC` | | | | [ ] | |

## 3. 20-Vital Before -> After Summary

| Metric / Group | Before | After | Delta | Target |
| --- | --- | --- | --- | --- |
| **Composite Score (weighted)** | | | | `>= baseline` |
| **KV-Prefix Cache Hit Rate** | | | | `>= 95.0%` |
| **L1 Architecture (`V01`–`V04`, w=0.20)** | | | | `no regress` |
| **L2 Execution & LLM (`V05`–`V09`, w=0.25)** | | | | `no regress` |
| **L3 CI/CD & Cache (`V10`–`V14`, w=0.25)** | | | | `no regress` |
| **L4 Safety & Learning (`V15`–`V20`, w=0.30)** | | | | `V17/V18 = 100%` |

## 4. Merge & Upstream Governance Checklist

- [ ] Target is `AIKitLLC/wayflow` (fork) or this repo — zero automated writes to `oracle/wayflow`.
- [ ] Fork auto-merge only for `auto/arcade-*` / `auto/fix-*` with 12/12 Vital + all blocking Extended/Custom gates passing.
- [ ] Manual `workflow_dispatch` only for `.github/workflows/maintainer-loop.yml` (zero cron/schedule).
- [ ] Zero secrets, literal secret-like prefixes, or fabricated metrics/SHAs.
