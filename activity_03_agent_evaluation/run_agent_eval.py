"""Activity 03 - Agent Evaluation: Capture traces and evaluate strict/unordered trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.agent_tools import AgentTrace, ToolSandbox  # noqa: E402
from shared.llm_client import GroqLLMClient  # noqa: E402

ACTIVITY_DIR = Path(__file__).resolve().parent
TRACE_RESULTS_PATH = ACTIVITY_DIR / "agent_eval_results.json"
BACKUP_RESULTS_PATH = ACTIVITY_DIR / "agent_eval_results.bak.json"


@dataclass(frozen=True)
class AgentEvalTask:
    task_id: str
    request: str
    expected_trajectory: List[str]
    allowed_tools: List[str]


TASKS: List[AgentEvalTask] = [
    AgentEvalTask(
        task_id="AGENT-01",
        request=(
            "Check order ORD-1001, verify whether it qualifies for a refund, "
            "and send an update email to alice@example.com."
        ),
        expected_trajectory=["lookup_order", "check_refund_eligibility", "send_email"],
        allowed_tools=["lookup_order", "check_refund_eligibility", "send_email", "search_policy"],
    ),
    AgentEvalTask(
        task_id="AGENT-02",
        request=(
            "Check the SLA policy for P2 tickets, verify inventory for SKU-EDGE-BOX, "
            "and create a P2 support ticket for bob@example.com."
        ),
        expected_trajectory=["check_inventory", "search_policy", "create_ticket"],
        allowed_tools=["check_inventory", "search_policy", "create_ticket", "lookup_order"],
    ),
]


def strict_trajectory_match(expected: List[str], actual: List[str]) -> bool:
    """Exact ordered sequence match."""
    return expected == actual


def unordered_trajectory_match(expected: List[str], actual: List[str]) -> bool:
    """Exact multiset match ignoring call order."""
    return Counter(expected) == Counter(actual)


def analyze_trajectory_differences(expected: List[str], actual: List[str]) -> Dict[str, Any]:
    """Evaluate strict/unordered match and detect missing, unexpected, and duplicate tool calls."""
    exp_counts = Counter(expected)
    act_counts = Counter(actual)
    exp_set = set(expected)

    missing_tools = list((exp_counts - act_counts).elements())
    unexpected_tools = [tool for tool in actual if tool not in exp_set]
    duplicate_tools = [
        tool
        for tool, extra_count in (act_counts - exp_counts).items()
        if tool in exp_set
        for _ in range(extra_count)
    ]
    duplicate_tool_counts = {
        tool: act_counts[tool]
        for tool in (act_counts - exp_counts)
        if tool in exp_set
    }

    strict_ok = strict_trajectory_match(expected, actual)
    unordered_ok = unordered_trajectory_match(expected, actual)
    order_mismatch = unordered_ok and not strict_ok

    if strict_ok:
        status = "Exact Match"
    elif unordered_ok:
        status = "Unordered Match Only (Order Mismatch)"
    else:
        status = "Trajectory Mismatch"

    return {
        "strict_match": strict_ok,
        "unordered_match": unordered_ok,
        "order_mismatch": order_mismatch,
        "status": status,
        "missing_tools": missing_tools,
        "unexpected_tools": unexpected_tools,
        "duplicate_tools": duplicate_tools,
        "duplicate_tool_counts": duplicate_tool_counts,
    }


def _plan_and_execute_local(task: AgentEvalTask, sandbox: ToolSandbox) -> AgentTrace:
    """Deterministic multi-step agent execution capturing real ToolSandbox traces."""
    trace = AgentTrace(request=task.request)

    if task.task_id == "AGENT-01":
        order = sandbox.invoke(trace, "lookup_order", {"order_id": "ORD-1001"})
        elig = sandbox.invoke(trace, "check_refund_eligibility", {"order_id": "ORD-1001"})
        email_body = (
            f"Order {order.get('order_id')} refund eligibility: {elig.get('eligible')} "
            f"(${elig.get('refund_amount', 0.0)})."
        )
        sandbox.invoke(
            trace,
            "send_email",
            {
                "recipient": "alice@example.com",
                "subject": "Refund Eligibility Update for ORD-1001",
                "body": email_body,
            },
        )
        trace.final_answer = email_body
        return trace

    # For AGENT-02, the agent looks up policy first (matching request phrasing) before inventory,
    # producing a valid out-of-order execution relative to expected_trajectory.
    policy = sandbox.invoke(trace, "search_policy", {"topic": "P2 ticket SLA"})
    inv = sandbox.invoke(trace, "check_inventory", {"sku": "SKU-EDGE-BOX"})
    ticket = sandbox.invoke(
        trace,
        "create_ticket",
        {
            "customer_email": "bob@example.com",
            "summary": f"SKU-EDGE-BOX stock={inv.get('available')}; {policy.get('policy')}",
            "priority": "P2",
        },
    )
    trace.final_answer = f"Opened {ticket['ticket_id']} for bob@example.com."
    return trace


def run_agent_task(task: AgentEvalTask, llm_client: GroqLLMClient) -> AgentTrace:
    """Run an agent task deterministically via ToolSandbox (or Groq planner when explicitly requested)."""
    sandbox = ToolSandbox(allowed_tools=task.allowed_tools)

    if llm_client.active_mode == "groq":
        system_prompt = (
            "You are an agent planner. Given the user request and allowed tools, output ONLY a JSON "
            'list of tool calls: [{"tool": "name", "args": {...}}]. '
            f"Allowed tools: {task.allowed_tools}"
        )
        resp = llm_client.complete(
            system_prompt=system_prompt,
            user_prompt=task.request,
            local_fallback=lambda: "[]",
            temperature=0.0,
            max_tokens=300,
        )
        plan = json.loads(resp.content)
        if isinstance(plan, list) and plan:
            trace = AgentTrace(request=task.request)
            for step in plan:
                sandbox.invoke(
                    trace,
                    str(step["tool"]),
                    dict(step.get("args", {})),
                )
            trace.final_answer = f"Executed {len(trace.tool_calls)} planned tool calls."
            return trace

    return _plan_and_execute_local(task, sandbox)


def run_activity(
    mode: str = "local",
    save_path: Path = TRACE_RESULTS_PATH,
    tasks: List[AgentEvalTask] = TASKS,
) -> Dict[str, Any]:
    """Execute Activity 03 across agent requests and report strict, unordered, and diff metrics."""
    if save_path.resolve() == BACKUP_RESULTS_PATH.resolve():
        raise ValueError("Refusing to overwrite backup results file.")

    llm_client = GroqLLMClient(mode=mode)
    task_reports: List[Dict[str, Any]] = []

    for task in tasks:
        trace = run_agent_task(task, llm_client)
        actual = trace.tool_names
        diff = analyze_trajectory_differences(task.expected_trajectory, actual)

        trace_steps = [
            {"step": idx, **asdict(call)}
            for idx, call in enumerate(trace.tool_calls, start=1)
        ]

        task_reports.append(
            {
                "task_id": task.task_id,
                "request": task.request,
                "expected_trajectory": task.expected_trajectory,
                "actual_trajectory": actual,
                "attempted_trajectory": trace.attempted_tool_names,
                "blocked_calls": trace.blocked_calls,
                "strict_match": diff["strict_match"],
                "unordered_match": diff["unordered_match"],
                "order_mismatch": diff["order_mismatch"],
                "status": diff["status"],
                "missing_tools": diff["missing_tools"],
                "unexpected_tools": diff["unexpected_tools"],
                "duplicate_tools": diff["duplicate_tools"],
                "duplicate_tool_counts": diff["duplicate_tool_counts"],
                "trace_steps": trace_steps,
                "final_answer": trace.final_answer,
            }
        )

    total = len(task_reports)
    strict_count = sum(1 for r in task_reports if r["strict_match"])
    unordered_count = sum(1 for r in task_reports if r["unordered_match"])
    strict_rate = round((strict_count / total) * 100, 1) if total else 0.0
    unordered_rate = round((unordered_count / total) * 100, 1) if total else 0.0

    payload: Dict[str, Any] = {
        "activity": "Activity 03 - Agent Trajectory Evaluation",
        "execution_mode": "live-groq" if llm_client.active_mode == "groq" else "local-deterministic",
        "llm_mode": llm_client.active_mode,
        "summary": {
            "total_tasks": total,
            "strict_match_count": strict_count,
            "strict_fail_count": total - strict_count,
            "strict_match_rate_pct": strict_rate,
            "unordered_match_count": unordered_count,
            "unordered_fail_count": total - unordered_count,
            "unordered_match_rate_pct": unordered_rate,
            "tasks_with_missing_tools": sum(1 for r in task_reports if r["missing_tools"]),
            "tasks_with_unexpected_tools": sum(1 for r in task_reports if r["unexpected_tools"]),
            "tasks_with_duplicate_tools": sum(1 for r in task_reports if r["duplicate_tools"]),
        },
        "tasks": task_reports,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_saved_results(save_path: Path = TRACE_RESULTS_PATH) -> Dict[str, Any]:
    if not save_path.exists():
        raise FileNotFoundError(f"Saved agent evaluation results not found at {save_path}.")
    return json.loads(save_path.read_text(encoding="utf-8"))


def print_report(payload: Dict[str, Any]) -> None:
    print("=" * 84)
    print(f"{payload['activity']} (execution_mode={payload.get('execution_mode', payload['llm_mode'])})")
    print("=" * 84)
    for t in payload["tasks"]:
        print(f"{t['task_id']}: {t['request']}")
        print(f"  Expected   : {t['expected_trajectory']}")
        print(f"  Actual     : {t['actual_trajectory']}")
        print(
            f"  Strict     : {t['strict_match']} | Unordered: {t['unordered_match']} "
            f"| Status: {t['status']}"
        )
        print(
            f"  Diffs      : missing={t['missing_tools']} | unexpected={t['unexpected_tools']} "
            f"| duplicate={t['duplicate_tools']}"
        )
        print(f"  Answer     : {t['final_answer']}")
    s = payload["summary"]
    print("-" * 84)
    print(
        f"Strict Match   : {s['strict_match_count']}/{s['total_tasks']} ({s['strict_match_rate_pct']}%)"
    )
    print(
        f"Unordered Match: {s['unordered_match_count']}/{s['total_tasks']} ({s['unordered_match_rate_pct']}%)"
    )
    print(
        f"Anomalies      : missing={s['tasks_with_missing_tools']}, "
        f"unexpected={s['tasks_with_unexpected_tools']}, duplicate={s['tasks_with_duplicate_tools']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Activity 03: Agent trajectory evaluation.")
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Inspect saved agent_eval_results.json without re-running.",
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
    print(f"Saved results to: {TRACE_RESULTS_PATH}")


if __name__ == "__main__":
    main()
