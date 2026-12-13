"""Offline unit tests for Activity 04 - Tool-Calling Accuracy Evaluation."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_04_tool_calling_eval.run_tool_eval import (
    ALLOWED_EVAL_TOOLS,
    BACKUP_RESULTS_PATH,
    DATASET,
    ToolEvalCase,
    load_saved_results,
    run_activity,
    score_case,
)
from shared.agent_tools import TOOL_REGISTRY


def test_shared_agent_tools_compatibility() -> None:
    for tool_name in ALLOWED_EVAL_TOOLS:
        assert tool_name in TOOL_REGISTRY
    for case in DATASET:
        assert case.expected_tool in ALLOWED_EVAL_TOOLS


def test_correct_tool_and_correct_arguments() -> None:
    case = DATASET[0]
    res = score_case(case, {"tool": "lookup_order", "args": {"order_id": "ORD-1001"}})
    assert res["outcome_classification"] == "Correct tool and correct arguments"
    assert res["tool_correct"] is True
    assert res["exact_args_match"] is True
    assert res["arg_field_accuracy"] == 1.0
    assert res["missing_args"] == []
    assert res["unexpected_args"] == []
    assert res["mismatched_values"] == {}


def test_incorrect_tool_selection() -> None:
    case = DATASET[1]  # expected: check_refund_eligibility
    res = score_case(case, {"tool": "lookup_order", "args": {"order_id": "ORD-1002"}})
    assert res["outcome_classification"] == "Incorrect tool selection"
    assert res["tool_correct"] is False
    assert res["exact_args_match"] is False


def test_incorrect_argument_values() -> None:
    case = DATASET[4]  # expected: search_policy(topic="API rate limits")
    res = score_case(
        case,
        {"tool": "search_policy", "args": {"topic": "API rate limits on Enterprise tier"}},
    )
    assert res["outcome_classification"] == "Correct tool but incorrect arguments"
    assert res["tool_correct"] is True
    assert res["exact_args_match"] is False
    assert res["mismatched_values"] == {
        "topic": {
            "expected": "API rate limits",
            "predicted": "API rate limits on Enterprise tier",
        }
    }


def test_missing_and_unexpected_arguments() -> None:
    case = DATASET[3]  # create_ticket(customer_email, summary, priority)
    missing_res = score_case(
        case,
        {"tool": "create_ticket", "args": {"customer_email": "carol@example.com"}},
    )
    assert missing_res["outcome_classification"] == "Correct tool but incorrect arguments"
    assert missing_res["missing_args"] == ["summary", "priority"]
    assert missing_res["arg_field_accuracy"] == pytest.approx(1 / 3, rel=1e-2)

    unexpected_res = score_case(
        case,
        {
            "tool": "create_ticket",
            "args": {
                "customer_email": "carol@example.com",
                "summary": "API gateway timeout",
                "priority": "P1",
                "urgent": True,
            },
        },
    )
    assert unexpected_res["outcome_classification"] == "Correct tool but incorrect arguments"
    assert unexpected_res["exact_args_match"] is False
    assert unexpected_res["unexpected_args"] == ["urgent"]


def test_missing_and_unexpected_tool_calls() -> None:
    # Missing tool call
    missing_call = score_case(DATASET[0], {"tool": None, "args": {}})
    assert missing_call["outcome_classification"] == "Missing tool call"
    assert missing_call["tool_correct"] is False

    # Unexpected tool call (unknown tool outside registry)
    unknown_call = score_case(DATASET[0], {"tool": "delete_database", "args": {}})
    assert unknown_call["outcome_classification"] == "Unexpected tool call"
    assert unknown_call["tool_correct"] is False

    # Unexpected tool call when no tool was expected
    no_tool_case = ToolEvalCase("TC-NOOP", "Say hello.", None, {})
    extra_call = score_case(no_tool_case, {"tool": "lookup_order", "args": {"order_id": "ORD-1001"}})
    assert extra_call["outcome_classification"] == "Unexpected tool call"
    assert extra_call["tool_correct"] is False


def test_activity_04_end_to_end_and_saved_inspection(tmp_path: Path) -> None:
    out_file = tmp_path / "tool_eval.json"
    payload = run_activity(mode="local", save_path=out_file)
    assert out_file.exists()
    assert payload["execution_mode"] == "local-deterministic"

    s = payload["summary"]
    assert s["total_cases"] == 5
    assert s["tool_selection_correct"] == 5
    assert s["tool_selection_incorrect"] == 0
    assert s["tool_selection_accuracy_pct"] == 100.0
    assert s["exact_argument_match_count"] == 4
    assert s["argument_mismatch_count"] == 1
    assert s["exact_argument_accuracy_pct"] == 80.0
    assert s["field_level_argument_accuracy_pct"] == 80.0
    assert s["outcome_breakdown"] == {
        "Correct tool and correct arguments": 4,
        "Correct tool but incorrect arguments": 1,
    }

    # Verify sandbox execution worked for all 5 cases
    for row in payload["cases"]:
        assert row["sandbox_execution"]["executed"] is True
        assert row["sandbox_execution"]["allowed"] is True

    reloaded = load_saved_results(out_file)
    assert reloaded == payload

    with pytest.raises(ValueError, match="backup"):
        run_activity(mode="local", save_path=BACKUP_RESULTS_PATH)
