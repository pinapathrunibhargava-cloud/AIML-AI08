# Implementation Report — Activity 04: Agent Evaluation – Tool-Calling Accuracy

## 1. Objective
Evaluate tool-calling accuracy across a 5-case dataset with expected tool names and expected argument schemas, measure both tool-selection accuracy and argument accuracy separately, classify outcomes (including missing/unexpected/incorrect tools and argument mismatches), verify runtime execution against `ToolSandbox`, and save structured JSON results.

## 2. Concepts Implemented
- **Tool-Selection Accuracy:** Measuring whether the predictor selects the exact expected tool name (`tool_selection_correct / total_cases`).
- **Argument Accuracy (Exact & Field-Level):** Evaluating exact argument dictionary equality (`exact_args_match`) and per-key precision (`arg_field_accuracy`), while explicitly isolating `missing_args`, `unexpected_args`, and `mismatched_values`.
- **Outcome Taxonomy (`score_case`):** Distinguishing all 5 tool-calling outcomes:
  1. `Correct tool and correct arguments`
  2. `Correct tool but incorrect arguments`
  3. `Incorrect tool selection`
  4. `Missing tool call`
  5. `Unexpected tool call`
- **Deterministic Local Execution & Sandbox Verification:** Executing predicted calls against `shared/agent_tools.py` (`ToolSandbox`, `TOOL_REGISTRY`, `AgentTrace`) in `--mode local` with zero Groq API calls, plus `--from-saved` inspection.

## 3. Packages and Technologies
- Python 3.13
- `shared/agent_tools.py` (`TOOL_REGISTRY`, `ToolSandbox`, `AgentTrace`)
- `shared/llm_client.py` (`GroqLLMClient` for optional `--mode groq` testing)
- `pytest` (`9.2.0`)
- Standard library (`re`, `json`, `collections.Counter`, `dataclasses`, `argparse`)

## 4. Folder and File Descriptions
- `activity_04_tool_calling_eval/run_tool_eval.py` — Defines the 5-case `DATASET` (`TC-01`–`TC-05`), deterministic predictor (`_local_predict_tool_call`), structured outcome & argument scorer (`score_case`), `ToolSandbox` verification (`_execute_in_sandbox`), saved-result loader (`load_saved_results`), and CLI (`--mode local`, `--from-saved`).
- `activity_04_tool_calling_eval/test_tool_eval.py` — Offline `pytest` suite covering shared tool compatibility, correct/incorrect tool selection, correct/incorrect argument values, missing/unexpected arguments, missing/unexpected tool calls, end-to-end accuracy calculation, saved-result inspection, and backup guard.
- `activity_04_tool_calling_eval/tool_eval_results.json` — Structured JSON output containing per-case outcome classifications, argument diff diagnostics, sandbox execution results, and aggregate metrics.
- `activity_04_tool_calling_eval/tool_eval_results.bak.json` — Preserved backup of the previous Activity 04 results.

## 5. Important Implementation Details
- `DATASET` covers 5 distinct tools from `shared/agent_tools.py`:
  - `TC-01`: `lookup_order(order_id="ORD-1001")`
  - `TC-02`: `check_refund_eligibility(order_id="ORD-1002")`
  - `TC-03`: `check_inventory(sku="SKU-GPU-A100")`
  - `TC-04`: `create_ticket(customer_email="carol@example.com", summary="API gateway timeout", priority="P1")`
  - `TC-05`: `search_policy(topic="API rate limits")`
- On `TC-05`, the deterministic extractor selects the right tool (`search_policy`) but captures `'API rate limits on Enterprise tier'` instead of `'API rate limits'`, demonstrating `Correct tool but incorrect arguments` (`100.0%` tool-selection accuracy vs `80.0%` exact argument accuracy).
- Folder naming note: Retained the existing `activity_04_tool_calling_eval` directory name rather than creating a duplicate `activity_04_tool_calling_evaluation` directory.

## 6. How the Implementation Works
1. `run_activity(mode="local")` iterates over `DATASET` (`TC-01`–`TC-05`) and invokes `_local_predict_tool_call()`.
2. `_parse_prediction()` parses `{tool, args}` JSON cleanly.
3. `score_case()` compares predicted tool & arguments against `expected_tool` and `expected_args`, producing `outcome_classification`, `missing_args`, `unexpected_args`, `mismatched_values`, `exact_args_match`, and `arg_field_accuracy`.
4. `_execute_in_sandbox()` runs the predicted call inside `ToolSandbox(allowed_tools=ALLOWED_EVAL_TOOLS)`.
5. `run_activity()` aggregates metrics and writes `tool_eval_results.json` (while refusing to overwrite `tool_eval_results.bak.json`).

## 7. Exact Execution Commands
Run deterministic local evaluation from project root (`AIML-AI08`):
```powershell
python activity_04_tool_calling_eval/run_tool_eval.py --mode local
```
Inspect saved results without re-running:
```powershell
python activity_04_tool_calling_eval/run_tool_eval.py --from-saved
```
Run Activity 04 unit tests:
```powershell
pytest activity_04_tool_calling_eval/test_tool_eval.py -v
```
*(In this Windows environment, `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe` is used as the Python 3.13 executable.)*

## 8. Expected Output
```text
========================================================================================
Activity 04 - Agent Evaluation: Tool-Calling Accuracy (execution_mode=local-deterministic)
========================================================================================
TC-01 | Correct tool and correct arguments     | Tool=lookup_order | Args={'order_id': 'ORD-1001'}
TC-02 | Correct tool and correct arguments     | Tool=check_refund_eligibility | Args={'order_id': 'ORD-1002'}
TC-03 | Correct tool and correct arguments     | Tool=check_inventory | Args={'sku': 'SKU-GPU-A100'}
TC-04 | Correct tool and correct arguments     | Tool=create_ticket | Args={'customer_email': 'carol@example.com', 'summary': 'API gateway timeout', 'priority': 'P1'}
TC-05 | Correct tool but incorrect arguments   | Tool=search_policy | Args={'topic': 'API rate limits on Enterprise tier'}
       Expected Tool=search_policy Args={'topic': 'API rate limits'} | missing=[] unexpected=[] mismatched={'topic': {'expected': 'API rate limits', 'predicted': 'API rate limits on Enterprise tier'}}
----------------------------------------------------------------------------------------
Tool-Selection Accuracy : 5/5 (100.0%)
Exact Argument Accuracy : 4/5 (80.0%) | Field-Level: 80.0%
Outcome Breakdown       : {'Correct tool and correct arguments': 4, 'Correct tool but incorrect arguments': 1}
Saved results to: C:\Users\pinap\OneDrive\Desktop\AIML-AI08\activity_04_tool_calling_eval\tool_eval_results.json
```

## 9. Screenshot Reproduction Instructions
1. Open PowerShell in `c:\Users\pinap\OneDrive\Desktop\AIML-AI08`.
2. Run `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe activity_04_tool_calling_eval/run_tool_eval.py --mode local`.
3. Capture the terminal output showing all 5 cases (`TC-01`–`TC-05`), `TC-05`'s argument mismatch detail, `100.0%` tool-selection accuracy, and `80.0%` exact argument accuracy.
4. Run `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe -m pytest activity_04_tool_calling_eval/test_tool_eval.py -v` and capture all `7 passed` tests.

## 10. Verification and Test Results
- **Local Evaluation (`run_tool_eval.py --mode local`):**
  - **Tool-Selection Accuracy:** **5/5 (100.0%)**
  - **Exact Argument Accuracy:** **4/5 (80.0%)**, Field-Level Argument Accuracy: **80.0%**
  - **Outcome Breakdown:** `Correct tool and correct arguments`: `4`; `Correct tool but incorrect arguments`: `1` (`TC-05`).
- **Offline Pytest Suite (`pytest activity_04_tool_calling_eval/test_tool_eval.py -v`):** **7 passed in 0.69s**.

## 11. Limitations
- Uses exact equality for string arguments (`topic="API rate limits"` vs `"API rate limits on Enterprise tier"`), which strictly flags over-broad extracted clauses even when semantically relevant.
- Deterministic local mode evaluates a regex-based predictor; optional `--mode groq` can evaluate live LLM tool selection when desired.
