"""Activity 04 - Tool-Calling Evaluation: Tool-selection & argument accuracy across 5 cases."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.agent_tools import TOOL_REGISTRY, AgentTrace, ToolSandbox  # noqa: E402
from shared.llm_client import GroqLLMClient  # noqa: E402

ACTIVITY_DIR = Path(__file__).resolve().parent
TOOL_RESULTS_PATH = ACTIVITY_DIR / "tool_eval_results.json"
BACKUP_RESULTS_PATH = ACTIVITY_DIR / "tool_eval_results.bak.json"

ALLOWED_EVAL_TOOLS = (
    "lookup_order",
    "check_refund_eligibility",
    "check_inventory",
    "create_ticket",
    "search_policy",
)


@dataclass(frozen=True)
class ToolEvalCase:
    case_id: str
    prompt: str
    expected_tool: Optional[str]
    expected_args: Dict[str, Any]


DATASET: List[ToolEvalCase] = [
    ToolEvalCase(
        case_id="TC-01",
        prompt="Look up the current status and details for order ORD-1001.",
        expected_tool="lookup_order",
        expected_args={"order_id": "ORD-1001"},
    ),
    ToolEvalCase(
        case_id="TC-02",
        prompt="Check whether order ORD-1002 is eligible for a refund.",
        expected_tool="check_refund_eligibility",
        expected_args={"order_id": "ORD-1002"},
    ),
    ToolEvalCase(
        case_id="TC-03",
        prompt="Check available inventory for SKU-GPU-A100.",
        expected_tool="check_inventory",
        expected_args={"sku": "SKU-GPU-A100"},
    ),
    ToolEvalCase(
        case_id="TC-04",
        prompt="Create a P1 support ticket for carol@example.com with summary 'API gateway timeout'.",
        expected_tool="create_ticket",
        expected_args={
            "customer_email": "carol@example.com",
            "summary": "API gateway timeout",
            "priority": "P1",
        },
    ),
    ToolEvalCase(
        case_id="TC-05",
        prompt="Search the internal policy for API rate limits on Enterprise tier.",
        expected_tool="search_policy",
        expected_args={"topic": "API rate limits"},
    ),
]


TOOL_SCHEMAS_TEXT = """Available tools:
1. lookup_order(order_id: str)
2. check_refund_eligibility(order_id: str)
3. check_inventory(sku: str)
4. create_ticket(customer_email: str, summary: str, priority: str)
5. search_policy(topic: str)
Return ONLY JSON: {"tool": "<name>", "args": {...}}
"""


def _local_predict_tool_call(prompt: str) -> str:
    """Deterministic NLP/regex tool-call predictor for offline evaluation."""
    p_lower = prompt.lower()

    order_match = re.search(r"\b(ORD-\d+)\b", prompt, flags=re.IGNORECASE)
    sku_match = re.search(r"\b(SKU-[A-Z0-9-]+)\b", prompt, flags=re.IGNORECASE)
    email_match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", prompt)

    if "refund" in p_lower and ("eligible" in p_lower or "eligibility" in p_lower) and order_match:
        return json.dumps(
            {
                "tool": "check_refund_eligibility",
                "args": {"order_id": order_match.group(1).upper()},
            }
        )

    if ("look up" in p_lower or "lookup" in p_lower or "status" in p_lower) and order_match:
        return json.dumps(
            {
                "tool": "lookup_order",
                "args": {"order_id": order_match.group(1).upper()},
            }
        )

    if "inventory" in p_lower and sku_match:
        return json.dumps(
            {
                "tool": "check_inventory",
                "args": {"sku": sku_match.group(1).upper()},
            }
        )

    if "ticket" in p_lower and email_match:
        summary_match = re.search(r"summary\s+['\"]([^'\"]+)['\"]", prompt, flags=re.IGNORECASE)
        prio_match = re.search(r"\b(P[1-3])\b", prompt, flags=re.IGNORECASE)
        return json.dumps(
            {
                "tool": "create_ticket",
                "args": {
                    "customer_email": email_match.group(0),
                    "summary": summary_match.group(1) if summary_match else "Support request",
                    "priority": prio_match.group(1).upper() if prio_match else "P3",
                },
            }
        )

    if "policy" in p_lower:
        # Realistic baseline extraction issue: captures trailing clause beyond core topic
        topic_match = re.search(r"for\s+(.+?)\.?$", prompt, flags=re.IGNORECASE)
        topic_val = topic_match.group(1).strip() if topic_match else prompt
        return json.dumps({"tool": "search_policy", "args": {"topic": topic_val}})

    return json.dumps({"tool": None, "args": {}})


def _parse_prediction(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
        raw_tool = obj.get("tool")
        tool_name = str(raw_tool).strip() if raw_tool not in (None, "", "none", "None") else None
        raw_args = obj.get("args", {})
        return {
            "tool": tool_name,
            "args": dict(raw_args) if isinstance(raw_args, dict) else {},
        }
    except Exception:
        return {"tool": "parse_error", "args": {}}


def score_case(
    case: ToolEvalCase,
    predicted: Dict[str, Any],
    known_tools: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Evaluate tool-selection and argument accuracy with detailed mismatch diagnostics."""
    valid_tools = known_tools if known_tools is not None else set(TOOL_REGISTRY.keys())
    pred_tool = predicted.get("tool")
    if isinstance(pred_tool, str) and pred_tool.strip().lower() in {"", "none", "null"}:
        pred_tool = None
    pred_args: Dict[str, Any] = dict(predicted.get("args") or {})

    exp_tool = case.expected_tool
    exp_args = case.expected_args

    # Classify tool-level outcome
    if exp_tool is None and pred_tool is not None:
        outcome = "Unexpected tool call"
        tool_correct = False
    elif exp_tool is not None and pred_tool is None:
        outcome = "Missing tool call"
        tool_correct = False
    elif pred_tool is not None and pred_tool not in valid_tools:
        outcome = "Unexpected tool call"
        tool_correct = False
    elif pred_tool != exp_tool:
        outcome = "Incorrect tool selection"
        tool_correct = False
    else:
        tool_correct = True
        outcome = ""  # Determined after argument checks

    # Argument-level diagnostics
    missing_args = [k for k in exp_args if k not in pred_args]
    unexpected_args = [k for k in pred_args if k not in exp_args]
    mismatched_values = {
        k: {"expected": exp_args[k], "predicted": pred_args[k]}
        for k in exp_args
        if k in pred_args and pred_args[k] != exp_args[k]
    }

    exact_args_match = (
        tool_correct
        and not missing_args
        and not unexpected_args
        and not mismatched_values
    )

    if tool_correct:
        outcome = (
            "Correct tool and correct arguments"
            if exact_args_match
            else "Correct tool but incorrect arguments"
        )

    matched_keys = sum(
        1 for k, v in exp_args.items() if k in pred_args and pred_args[k] == v
    )
    arg_field_accuracy = matched_keys / len(exp_args) if exp_args else (1.0 if not unexpected_args else 0.0)

    return {
        "case_id": case.case_id,
        "prompt": case.prompt,
        "expected_tool": exp_tool,
        "predicted_tool": pred_tool,
        "expected_args": exp_args,
        "predicted_args": pred_args,
        "outcome_classification": outcome,
        "tool_correct": tool_correct,
        "exact_args_match": exact_args_match,
        "arg_field_accuracy": round(arg_field_accuracy, 3),
        "missing_args": missing_args,
        "unexpected_args": unexpected_args,
        "mismatched_values": mismatched_values,
    }


def _execute_in_sandbox(predicted: Dict[str, Any]) -> Dict[str, Any]:
    """Execute predicted tool call in shared ToolSandbox for schema & runtime verification."""
    tool_name = predicted.get("tool")
    if not tool_name:
        return {"executed": False, "allowed": False, "result": None}
    sandbox = ToolSandbox(allowed_tools=ALLOWED_EVAL_TOOLS)
    trace = AgentTrace(request=str(tool_name))
    try:
        res = sandbox.invoke(trace, str(tool_name), dict(predicted.get("args") or {}))
        allowed = trace.blocked_calls == 0
        return {"executed": allowed, "allowed": allowed, "result": res}
    except TypeError as exc:
        return {"executed": False, "allowed": True, "result": {"error": f"Invalid arguments: {exc}"}}


def run_activity(
    mode: str = "local",
    save_path: Path = TOOL_RESULTS_PATH,
    dataset: List[ToolEvalCase] = DATASET,
) -> Dict[str, Any]:
    """Execute Activity 04 across the 5-case dataset."""
    if save_path.resolve() == BACKUP_RESULTS_PATH.resolve():
        raise ValueError("Refusing to overwrite backup results file.")

    llm_client = GroqLLMClient(mode=mode)
    case_results: List[Dict[str, Any]] = []

    for case in dataset:
        resp = llm_client.complete(
            system_prompt=TOOL_SCHEMAS_TEXT,
            user_prompt=case.prompt,
            local_fallback=lambda p=case.prompt: _local_predict_tool_call(p),
            temperature=0.0,
            max_tokens=180,
        )
        predicted = _parse_prediction(resp.content)
        scored = score_case(case, predicted)
        scored["sandbox_execution"] = _execute_in_sandbox(predicted)
        case_results.append(scored)

    total = len(case_results)
    tool_hits = sum(1 for r in case_results if r["tool_correct"])
    arg_exact_hits = sum(1 for r in case_results if r["exact_args_match"])
    avg_field_acc = (sum(float(r["arg_field_accuracy"]) for r in case_results) / total) if total else 0.0
    outcome_counts = dict(Counter(r["outcome_classification"] for r in case_results))

    payload: Dict[str, Any] = {
        "activity": "Activity 04 - Agent Evaluation: Tool-Calling Accuracy",
        "execution_mode": "live-groq" if llm_client.active_mode == "groq" else "local-deterministic",
        "llm_mode": llm_client.active_mode,
        "summary": {
            "total_cases": total,
            "tool_selection_correct": tool_hits,
            "tool_selection_incorrect": total - tool_hits,
            "tool_selection_accuracy_pct": round((tool_hits / total) * 100, 1) if total else 0.0,
            "exact_argument_match_count": arg_exact_hits,
            "argument_mismatch_count": total - arg_exact_hits,
            "exact_argument_accuracy_pct": round((arg_exact_hits / total) * 100, 1) if total else 0.0,
            "field_level_argument_accuracy_pct": round(avg_field_acc * 100, 1),
            "outcome_breakdown": outcome_counts,
        },
        "cases": case_results,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_saved_results(save_path: Path = TOOL_RESULTS_PATH) -> Dict[str, Any]:
    if not save_path.exists():
        raise FileNotFoundError(f"Saved tool evaluation results not found at {save_path}.")
    return json.loads(save_path.read_text(encoding="utf-8"))


def print_report(payload: Dict[str, Any]) -> None:
    print("=" * 88)
    print(f"{payload['activity']} (execution_mode={payload.get('execution_mode', payload['llm_mode'])})")
    print("=" * 88)
    for row in payload["cases"]:
        print(
            f"{row['case_id']} | {row['outcome_classification']:38s} | "
            f"Tool={row['predicted_tool']} | Args={row['predicted_args']}"
        )
        if not row["exact_args_match"]:
            print(
                f"       Expected Tool={row['expected_tool']} Args={row['expected_args']} | "
                f"missing={row['missing_args']} unexpected={row['unexpected_args']} "
                f"mismatched={row['mismatched_values']}"
            )
    s = payload["summary"]
    print("-" * 88)
    print(
        f"Tool-Selection Accuracy : {s['tool_selection_correct']}/{s['total_cases']} "
        f"({s['tool_selection_accuracy_pct']}%)"
    )
    print(
        f"Exact Argument Accuracy : {s['exact_argument_match_count']}/{s['total_cases']} "
        f"({s['exact_argument_accuracy_pct']}%) | Field-Level: {s['field_level_argument_accuracy_pct']}%"
    )
    print(f"Outcome Breakdown       : {s['outcome_breakdown']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Activity 04: Tool-calling accuracy evaluation.")
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Inspect saved tool_eval_results.json without re-running.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "groq"],
        default="local",
        help="Execution mode (default: local deterministic).",
    )
    args = parser.parse_args()

    if args.from_saved:
        payload = load_saved_results()
        print_report(payload)
        return

    payload = run_activity(mode=args.mode)
    print_report(payload)
    print(f"Saved results to: {TOOL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
