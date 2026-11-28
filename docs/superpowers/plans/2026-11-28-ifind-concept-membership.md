# iFinD Concept Membership Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 使用 iFinD 数据 API 生成指定股票集合的同花顺概念多标签快照。

**Architecture:** 生产代码只接收已审核概念 ID。每个概念通过 `p03291` 拉取成分，再反向映射到股票集合。命令行入口负责参数解析和 CSV 落盘。

**Tech Stack:** Python 3.12、pandas、requests、pytest。

**Spec:** `docs/superpowers/specs/2026-11-28-ifind-concept-membership-design.md`

## Global Constraints

- 只使用 conda 环境 `qlib_ifind_beta`。
- 不新增依赖，不调用 iFinD MCP。
- 复用现有令牌缓存和刷新合同。
- 网络测试必须离线。
- 不声称 `p03291` 是历史时点成员数据。

## Review Focus

- iFinD 与 Qlib 代码混用时应得到同一股票。
- 重复概念 ID 应在网络请求前失败。
- API 缺字段时应明确失败。
- 股票属于多个概念时应保留多行。
- 未匹配股票应保留覆盖缺口。

---

### Task 1: 概念快照与多标签接口

**Files:**
- Create: `qlib_ifind_beta/data/concepts.py`
- Create: `tests/test_concepts.py`

**Interfaces:**
- Consumes: `ifind.fetch_data_pool(...)` 与 `universe.ifind_to_qlib(...)`。
- Produces: `ConceptSpec`、`fetch_concept_snapshot(...)`、`classify_stock_pool(...)`。

- [ ] **Step 1: Write failing tests**

覆盖请求参数、代码转换、多标签、未匹配、重复概念和缺字段。

- [ ] **Step 2: Run tests to verify RED**

Run: `conda run -n qlib_ifind_beta python -m pytest tests/test_concepts.py -q`
Expected: FAIL because `qlib_ifind_beta.data.concepts` does not exist.

- [ ] **Step 3: Implement the minimal module**

使用固定 `p03291` 字段，输出设计文档规定的七列。

- [ ] **Step 4: Run tests to verify GREEN**

Run: `conda run -n qlib_ifind_beta python -m pytest tests/test_concepts.py -q`
Expected: all tests pass.

### Task 2: 可复现命令与实测记录

**Files:**
- Create: `scripts/snapshot_concepts.py`
- Create: `tests/test_snapshot_concepts.py`
- Create: `docs/research/2026-11-28-ifind-concept-membership-api.md`

**Interfaces:**
- Consumes: Task 1 的 `ConceptSpec` 与 `classify_stock_pool(...)`。
- Produces: 重复参数命令行、CSV 快照和脱敏验证报告。

- [ ] **Step 1: Write failing CLI tests**

覆盖参数解析、CSV 写入与覆盖率摘要。

- [ ] **Step 2: Run tests to verify RED**

Run: `conda run -n qlib_ifind_beta python -m pytest tests/test_snapshot_concepts.py -q`
Expected: FAIL because the script does not exist.

- [ ] **Step 3: Implement the CLI**

支持重复 `--concept NAME=ID`、重复 `--stock-code`、`--query-date` 和 `--output`。

- [ ] **Step 4: Run tests to verify GREEN**

Run: `conda run -n qlib_ifind_beta python -m pytest tests/test_snapshot_concepts.py -q`
Expected: all tests pass.

- [ ] **Step 5: Execute live smoke test and write report**

使用已审核的 3 个概念与 10 只股票。
报告只记录行数、覆盖率和口径，不记录令牌。

- [ ] **Step 6: Run task suite**

Run: `conda run -n qlib_ifind_beta python -m pytest tests/test_concepts.py tests/test_snapshot_concepts.py tests/test_ifind_token_loader.py -q`
Expected: all tests pass.
