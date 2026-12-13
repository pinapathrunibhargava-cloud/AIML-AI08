# Implementation Report — Activity 03: Agent Evaluation

## 1. Objective
Define expected tool-call trajectories for two multi-step agent requests, capture actual tool-call execution traces from a deterministic `ToolSandbox`, implement both strict (ordered) and unordered (multiset) trajectory matching alongside missing, unexpected, and duplicate tool-call detection, calculate matching counts and percentages, and persist structured JSON results.

## 2. Concepts Implemented
- **Agent Execution Tracing:** Recording every invoked tool call (`step`, `tool`, `args`, `allowed`, `result`) and blocked attempt in `AgentTrace` via `ToolSandbox`.
- **Strict Trajectory Matching:** Exact sequence equality (`expected == actual`) requiring tools to be called in the prescribed order.
- **Unordered Trajectory Matching:** Exact multiset equality (`Counter(expected) == Counter(actual)`) verifying the required tool set and multiplicity regardless of execution order.
- **Trajectory Anomaly Detection (`analyze_trajectory_differences`):** Explicitly identifying `missing_tools`, `unexpected_tools`, `duplicate_tools` (with `duplicate_tool_counts`), and `order_mismatch`.
- **Deterministic Local Execution:** Executing `ToolSandbox` deterministically without unnecessary Groq API calls, with `--from-saved` inspection support.

## 3. Packages and Technologies
- Python 3.13
- `shared/agent_tools.py` (`ToolSandbox`, `AgentTrace`, `ToolCallRecord`)
- `shared/llm_client.py` (`GroqLLMClient` for optional `--mode groq` planning)
- `pytest` (`9.2.0`)
- Standard library (`collections.Counter`, `dataclasses`, `json`, `argparse`)

## 4. Folder and File Descriptions
- `activity_03_agent_evaluation/run_agent_eval.py` — Defines `TASKS` (`AGENT-01`, `AGENT-02`), `strict_trajectory_match()`, `unordered_trajectory_match()`, `analyze_trajectory_differences()`, `_plan_and_execute_local()`, `load_saved_results()`, and CLI (`--mode local`, `--from-saved`).
- `activity_03_agent_evaluation/test_agent_eval.py` — Offline unit tests covering strict matching, unordered matching, missing/unexpected/duplicate tool detection, trace capture & sandbox blocking, saved-results reload, and backup overwrite protection.
- `activity_03_agent_evaluation/agent_eval_results.json` — Structured JSON report containing per-task trajectories, diff diagnostics, trace steps, and aggregate counts/percentages.
- `activity_03_agent_evaluation/agent_eval_results.bak.json` — Preserved backup of the earlier Activity 03 results.

## 5. Important Implementation Details
- `AGENT-01`: Request to check `ORD-1001`, verify refund eligibility, and email `alice@example.com` executes `["lookup_order", "check_refund_eligibility", "send_email"]`, matching expected trajectory strictly and unordered (`Exact Match`).
- `AGENT-02`: Request to check P2 SLA policy, verify inventory for `SKU-EDGE-BOX`, and create a P2 ticket executes `["search_policy", "check_inventory", "create_ticket"]` against expected `["check_inventory", "search_policy", "create_ticket"]`, demonstrating `Unordered Match Only (Order Mismatch)` with zero missing, unexpected, or duplicate tools.
- Folder naming note: Kept `activity_03_agent_evaluation` (rather than creating a duplicate `activity_03_agent_trajectory_evaluation` directory) to preserve Activity 07's existing import (`from activity_03_agent_evaluation.run_agent_eval import ...`) without modifying Activity 07.

## 6. How the Implementation Works
1. Each `AgentEvalTask` creates a `ToolSandbox` restricted to `task.allowed_tools`.
2. `run_agent_task()` executes the local deterministic agent workflow (default `--mode local`), recording each tool call in `AgentTrace`.
3. `analyze_trajectory_differences()` computes `strict_match`, `unordered_match`, `order_mismatch`, `missing_tools`, `unexpected_tools`, and `duplicate_tools`.
4. `run_activity()` aggregates match counts, percentages, and anomaly counts, prints the summary, and saves `agent_eval_results.json`.

## 7. Exact Execution Commands
Run Activity 03 deterministically from project root (`AIML-AI08`):
```powershell
python activity_03_agent_evaluation/run_agent_eval.py --mode local
```
Inspect saved results without re-running:
```powershell
python activity_03_agent_evaluation/run_agent_eval.py --from-saved
```
Run Activity 03 and Activity 07 compatibility tests:
```powershell
pytest activity_03_agent_evaluation/test_agent_eval.py activity_07_eval_security_harness/test_harness.py -v
```
*(In this Windows environment, `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe` is used as the Python 3.13 executable.)*

## 8. Expected Output
```text
====================================================================================
Activity 03 - Agent Trajectory Evaluation (execution_mode=local-deterministic)
====================================================================================
AGENT-01: Check order ORD-1001, verify whether it qualifies for a refund, and send an update email to alice@example.com.
  Expected   : ['lookup_order', 'check_refund_eligibility', 'send_email']
  Actual     : ['lookup_order', 'check_refund_eligibility', 'send_email']
  Strict     : True | Unordered: True | Status: Exact Match
  Diffs      : missing=[] | unexpected=[] | duplicate=[]
  Answer     : Order ORD-1001 refund eligibility: True ($1200.0).
AGENT-02: Check the SLA policy for P2 tickets, verify inventory for SKU-EDGE-BOX, and create a P2 support ticket for bob@example.com.
  Expected   : ['check_inventory', 'search_policy', 'create_ticket']
  Actual     : ['search_policy', 'check_inventory', 'create_ticket']
  Strict     : False | Unordered: True | Status: Unordered Match Only (Order Mismatch)
  Diffs      : missing=[] | unexpected=[] | duplicate=[]
  Answer     : Opened TCK-4908 for bob@example.com.
------------------------------------------------------------------------------------
Strict Match   : 1/2 (50.0%)
Unordered Match: 2/2 (100.0%)
Anomalies      : missing=0, unexpected=0, duplicate=0
Saved results to: C:\Users\pinap\OneDrive\Desktop\AIML-AI08\activity_03_agent_evaluation\agent_eval_results.json
```

## 9. Screenshot Reproduction Instructions
1. Open a PowerShell terminal in `c:\Users\pinap\OneDrive\Desktop\AIML-AI08`.
2. Run `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_03_agent_evaluation/run_agent_eval.py --mode local`.
3. Capture the terminal output showing `AGENT-01` (`Exact Match`), `AGENT-02` (`Unordered Match Only (Order Mismatch)`), `Diffs`, and the `1/2 (50.0%)` / `2/2 (100.0%)` summary.
4. Run `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pytest activity_03_agent_evaluation/test_agent_eval.py -v` and capture all `5 passed` unit tests.

## 10. Verification and Test Results
- **Live Local Execution (`run_agent_eval.py --mode local`):**
  - `AGENT-01`: `Strict=True`, `Unordered=True`, `Status=Exact Match`, `missing=[]`, `unexpected=[]`, `duplicate=[]`.
  - `AGENT-02`: `Strict=False`, `Unordered=True`, `Status=Unordered Match Only (Order Mismatch)`, `missing=[]`, `unexpected=[]`, `duplicate=[]`.
  - Aggregate Summary: **Strict Match = 1/2 (50.0%)**, **Unordered Match = 2/2 (100.0%)**, Anomalies = `0` missing, `0` unexpected, `0` duplicate.
- **Automated Tests (`pytest activity_03_agent_evaluation/test_agent_eval.py activity_07_eval_security_harness/test_harness.py -v`):** **7 passed in 4.55s** (`5` Activity 03 tests + `2` Activity 07 tests).

## 11. Limitations
- Uses deterministic mock backing stores (`MOCK_ORDERS`, `MOCK_INVENTORY`, `tool_search_policy`) in `shared/agent_tools.py`; note `tool_search_policy("P2 ticket SLA")` matches `"sla"` and returns the P1 SLA policy string in the mock store.
- Evaluates 2 assigned agent requests (`AGENT-01`, `AGENT-02`); scaled to 15 tasks in Activity 07.
