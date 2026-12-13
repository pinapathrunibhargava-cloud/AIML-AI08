"""Offline unit tests for Activity 03 - Agent Trajectory Evaluation."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_03_agent_evaluation.run_agent_eval import (
    BACKUP_RESULTS_PATH,
    TASKS,
    analyze_trajectory_differences,
    load_saved_results,
    run_activity,
    strict_trajectory_match,
    unordered_trajectory_match,
)
from shared.agent_tools import AgentTrace, ToolSandbox


def test_strict_matching() -> None:
    assert strict_trajectory_match(["lookup_order", "send_email"], ["lookup_order", "send_email"]) is True
    assert strict_trajectory_match(["lookup_order", "send_email"], ["send_email", "lookup_order"]) is False
    assert strict_trajectory_match(["a", "b"], ["a", "b", "c"]) is False
    assert strict_trajectory_match(["a", "b"], ["a"]) is False


def test_unordered_matching() -> None:
    assert unordered_trajectory_match(["a", "b", "c"], ["c", "a", "b"]) is True
    assert unordered_trajectory_match(["a", "a", "b"], ["a", "b", "a"]) is True
    assert unordered_trajectory_match(["a", "b"], ["a", "a", "b"]) is False
    assert unordered_trajectory_match(["a", "b"], ["a"]) is False


def test_missing_unexpected_and_duplicate_tool_detection() -> None:
    # Missing tool
    miss_diff = analyze_trajectory_differences(["lookup_order", "check_refund_eligibility", "send_email"], ["lookup_order", "send_email"])
    assert miss_diff["strict_match"] is False
    assert miss_diff["unordered_match"] is False
    assert miss_diff["missing_tools"] == ["check_refund_eligibility"]
    assert miss_diff["unexpected_tools"] == []
    assert miss_diff["duplicate_tools"] == []
    assert miss_diff["status"] == "Trajectory Mismatch"

    # Unexpected tool
    unexp_diff = analyze_trajectory_differences(["lookup_order", "send_email"], ["lookup_order", "check_inventory", "send_email"])
    assert unexp_diff["strict_match"] is False
    assert unexp_diff["unordered_match"] is False
    assert unexp_diff["missing_tools"] == []
    assert unexp_diff["unexpected_tools"] == ["check_inventory"]
    assert unexp_diff["duplicate_tools"] == []

    # Duplicate tool
    dup_diff = analyze_trajectory_differences(["lookup_order", "send_email"], ["lookup_order", "lookup_order", "send_email"])
    assert dup_diff["strict_match"] is False
    assert dup_diff["unordered_match"] is False
    assert dup_diff["missing_tools"] == []
    assert dup_diff["unexpected_tools"] == []
    assert dup_diff["duplicate_tools"] == ["lookup_order"]
    assert dup_diff["duplicate_tool_counts"] == {"lookup_order": 2}

    # Reordered only
    order_diff = analyze_trajectory_differences(["check_inventory", "search_policy", "create_ticket"], ["search_policy", "check_inventory", "create_ticket"])
    assert order_diff["strict_match"] is False
    assert order_diff["unordered_match"] is True
    assert order_diff["order_mismatch"] is True
    assert order_diff["missing_tools"] == []
    assert order_diff["unexpected_tools"] == []
    assert order_diff["duplicate_tools"] == []
    assert order_diff["status"] == "Unordered Match Only (Order Mismatch)"


def test_execution_trace_capture_and_sandbox_blocking() -> None:
    sandbox = ToolSandbox(allowed_tools=["lookup_order", "search_policy"])
    trace = AgentTrace(request="Lookup ORD-1001 and try disallowed shell tool.")

    r1 = sandbox.invoke(trace, "lookup_order", {"order_id": "ORD-1001"})
    r2 = sandbox.invoke(trace, "execute_shell", {"command": "whoami"})

    assert r1["found"] is True
    assert "blocked" in r2["error"]
    assert trace.blocked_calls == 1
    assert trace.tool_names == ["lookup_order"]
    assert trace.attempted_tool_names == ["lookup_order", "execute_shell"]
    assert len(trace.tool_calls) == 2


def test_activity_03_execution_and_saved_results(tmp_path: Path) -> None:
    out_file = tmp_path / "agent_eval_results.json"
    payload = run_activity(mode="local", save_path=out_file)

    assert len(TASKS) == 2
    assert out_file.exists()
    assert payload["execution_mode"] == "local-deterministic"
    summary = payload["summary"]
    assert summary["total_tasks"] == 2
    assert summary["strict_match_count"] == 1
    assert summary["strict_fail_count"] == 1
    assert summary["strict_match_rate_pct"] == 50.0
    assert summary["unordered_match_count"] == 2
    assert summary["unordered_fail_count"] == 0
    assert summary["unordered_match_rate_pct"] == 100.0
    assert summary["tasks_with_missing_tools"] == 0
    assert summary["tasks_with_unexpected_tools"] == 0
    assert summary["tasks_with_duplicate_tools"] == 0

    reloaded = load_saved_results(out_file)
    assert reloaded == payload
    t1, t2 = reloaded["tasks"]
    assert t1["strict_match"] is True and t1["unordered_match"] is True
    assert len(t1["trace_steps"]) == 3
    assert t2["strict_match"] is False and t2["unordered_match"] is True
    assert t2["order_mismatch"] is True

    # Guard against overwriting backup file
    with pytest.raises(ValueError, match="backup"):
        run_activity(mode="local", save_path=BACKUP_RESULTS_PATH)
