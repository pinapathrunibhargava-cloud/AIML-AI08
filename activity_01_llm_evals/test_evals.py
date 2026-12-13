"""Offline unit tests for Activity 01 - Day 12 RAG Evaluation."""

from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_01_llm_evals.run_evals import (
    ALLOWED_FAILURE_CATEGORIES,
    EVAL_CASES,
    REFUSAL_TEXT,
    evaluate_case,
    load_saved_results,
    run_single_day12_query,
    summarize_results,
    write_review_table,
)


def test_dataset_composition() -> None:
    assert len(EVAL_CASES) == 10
    smoke_cases = [c for c in EVAL_CASES if c.origin == "smoke_test_selection"]
    challenging_cases = [c for c in EVAL_CASES if c.origin == "challenging_policy_question"]
    assert len(smoke_cases) == 7
    assert len(challenging_cases) == 3
    for case in EVAL_CASES:
        assert case.question.strip()
        assert isinstance(case.expected_source_files, list)
        assert len(case.expected_facts) >= 1


def test_single_trace_capture_consistency() -> None:
    class MockRag:
        def __init__(self) -> None:
            self.retrieve_calls = 0

        def retrieve(self, query: str, k: int = 3):
            self.retrieve_calls += 1
            return [
                {
                    "id": "casual_leave_policy.md_section1_chunk0",
                    "text": "Employees are eligible for 12 days of casual leave per year.",
                    "metadata": {"source": "casual_leave_policy.md", "section": "Casual Leave"},
                    "distance": 0.18,
                }
            ]

        def answer(self, query: str) -> str:
            chunks = self.retrieve(query, k=3)
            return f"Employees get 12 days of casual leave ({chunks[0]['id']})."

    mock = MockRag()
    out = run_single_day12_query(mock, EVAL_CASES[0].question)
    assert mock.retrieve_calls == 1
    assert len(out["retrieved_chunks"]) == 1
    assert out["retrieved_chunks"][0]["id"] == "casual_leave_policy.md_section1_chunk0"


def test_evaluate_case_pass_and_failure_categories() -> None:
    # 1. Valid answerable pass (flexible citation format without special brackets)
    pass_case = EVAL_CASES[0]
    pass_row = evaluate_case(
        case=pass_case,
        retrieved_chunks=[
            {
                "id": "casual_leave_policy.md_section1_chunk0",
                "text": "Employees are eligible for 12 days of casual leave per year.",
                "metadata": {"source": "casual_leave_policy.md", "section": "Entitlement"},
                "distance": 0.19,
            }
        ],
        generated_answer="Employees are entitled to 12 days of casual leave (source: casual_leave_policy.md_section1_chunk0).",
        reference_context="Employees are eligible for 12 days of casual leave per year.",
    )
    assert pass_row["candidate_label"] == "Pass"
    assert pass_row["human_label"] is None
    assert pass_row["review_status"] == "PENDING_HUMAN_REVIEW"
    assert pass_row["failure_category"] is None
    assert pass_row["expected_doc_id"]

    # 2. Retrieval Miss
    miss_row = evaluate_case(
        case=EVAL_CASES[1],
        retrieved_chunks=[
            {
                "id": "holiday_policy.md_section1_chunk0",
                "text": "Holiday calendar details.",
                "metadata": {"source": "holiday_policy.md", "section": "Holidays"},
                "distance": 0.44,
            }
        ],
        generated_answer="Holiday calendar is published annually (holiday_policy.md_section1_chunk0).",
    )
    assert miss_row["candidate_label"] == "Fail"
    assert miss_row["failure_category"] == "Retrieval Miss"

    # 3. Missing Citation / Grounding Gap
    no_cite_row = evaluate_case(
        case=EVAL_CASES[1],
        retrieved_chunks=[
            {
                "id": "working_hours.md_section1_chunk0",
                "text": "9:00 AM to 6:00 PM.",
                "metadata": {"source": "working_hours.md", "section": "Office Timings"},
                "distance": 0.15,
            }
        ],
        generated_answer="Standard office working hours are 9:00 AM to 6:00 PM.",
    )
    assert no_cite_row["candidate_label"] == "Fail"
    assert no_cite_row["failure_category"] == "Missing Citation / Grounding Gap"

    # 4. Out-of-scope refusal Pass
    refusal_case = EVAL_CASES[5]
    refusal_row = evaluate_case(
        case=refusal_case,
        retrieved_chunks=[],
        generated_answer=REFUSAL_TEXT,
    )
    assert refusal_row["candidate_label"] == "Pass"
    assert refusal_row["failure_category"] is None


def test_summary_and_review_table_generation(tmp_path: Path) -> None:
    rows = [
        evaluate_case(
            case=EVAL_CASES[0],
            retrieved_chunks=[
                {
                    "id": "casual_leave_policy.md_section1_chunk0",
                    "text": "12 days casual leave",
                    "metadata": {"source": "casual_leave_policy.md", "section": "Entitlement"},
                    "distance": 0.2,
                }
            ],
            generated_answer="12 days of casual leave (casual_leave_policy.md_section1_chunk0).",
        ),
        evaluate_case(
            case=EVAL_CASES[5],
            retrieved_chunks=[],
            generated_answer=REFUSAL_TEXT,
        ),
    ]
    summary = summarize_results(rows)
    assert summary["total_cases"] == 2
    assert summary["passed"] == 2
    assert summary["pending_human_review_cases"] == 2
    for row in rows:
        if row["failure_category"] is not None:
            assert row["failure_category"] in ALLOWED_FAILURE_CATEGORIES

    json_file = tmp_path / "eval_results.json"
    json_file.write_text(json.dumps({"summary": summary, "results": rows}), encoding="utf-8")
    loaded = load_saved_results(json_file)
    assert loaded["summary"]["total_cases"] == 2

    md_file = tmp_path / "human_review_table.md"
    write_review_table(rows, summary, md_file)
    assert md_file.exists()
    assert "PENDING" in md_file.read_text(encoding="utf-8")
