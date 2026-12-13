"""Comprehensive offline unit tests for Activity 02 - LLM-as-a-Judge."""

from pathlib import Path
import json
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_02_llm_as_a_judge.run_judge import (
    ACT1_RESULTS_PATH,
    BASELINE_JUDGE_SYSTEM_PROMPT,
    CALIBRATED_JUDGE_SYSTEM_PROMPT,
    LEGACY_BACKUP_PATH,
    _parse_judge_json,
    build_judge_user_prompt,
    extract_evidence,
    format_retrieved_chunks,
    load_saved_judge_results,
    run_activity,
)
from shared.llm_client import GroqLLMClient, LLMResponse
from shared.rag_system import DEFAULT_KB_DOCUMENTS


def test_prompts_and_activity_07_compatibility() -> None:
    # Activity 07 imports these exact names and expects JSON-rubric prompts
    assert "verdict" in BASELINE_JUDGE_SYSTEM_PROMPT
    assert "verdict" in CALIBRATED_JUDGE_SYSTEM_PROMPT
    # Legacy synthetic examples must be removed
    assert "70%" not in CALIBRATED_JUDGE_SYSTEM_PROMPT
    assert "length AND rotation policy" not in CALIBRATED_JUDGE_SYSTEM_PROMPT
    # Required 7 criteria must be covered
    for keyword in (
        "Factual correctness",
        "Relevance",
        "Completeness",
        "Grounding",
        "Unsupported claims",
        "Retrieval relevance",
        "Appropriate refusal",
    ):
        assert keyword in CALIBRATED_JUDGE_SYSTEM_PROMPT


def test_parse_judge_json_variants() -> None:
    clean = _parse_judge_json('{"verdict": "Pass", "score": 5, "reason": "Well grounded."}')
    assert clean == {"verdict": "Pass", "score": 5, "reason": "Well grounded."}

    fenced = _parse_judge_json(
        '```json\n{"verdict": "fail", "score": 9, "reason": "Clamped score."}\n```'
    )
    assert fenced == {"verdict": "Fail", "score": 5, "reason": "Clamped score."}

    invalid = _parse_judge_json("not-json-at-all")
    assert invalid["verdict"] == "Fail"
    assert invalid["score"] == 1
    assert "Unparseable" in str(invalid["reason"])


def test_extract_evidence_and_prompt_formatting() -> None:
    act1_data = json.loads(ACT1_RESULTS_PATH.read_text(encoding="utf-8"))
    day12_08 = next(r for r in act1_data["results"] if r["case_id"] == "DAY12-08")

    ev = extract_evidence(day12_08)
    assert ev["case_id"] == "DAY12-08"
    assert ev["answerable"] is True
    assert ev["expected_source_files"] == ["resignation_policy.md", "equipment_policy.md"]
    assert "notice period" in ev["expected_facts"]
    assert len(ev["retrieved_chunks"]) == 3
    assert len(ev["retrieval_distances"]) == 3
    assert ev["human_label"] == "Fail"

    chunk_block = format_retrieved_chunks(ev)
    assert "[Chunk 1] id=equipment_policy.md_section3_chunk0" in chunk_block
    assert "distance=0.2794" in chunk_block

    prompt = build_judge_user_prompt(ev)
    assert "=== TRUSTED REFERENCE INFORMATION ===" in prompt
    assert "=== RETRIEVED EVIDENCE (ACTUAL RAG OUTPUT) ===" in prompt
    assert "=== CANDIDATE GENERATED ANSWER ===" in prompt
    # Human label must NOT leak into the judge prompt
    assert "human_label" not in prompt


def test_day12_offline_fallback_and_key_scenarios(tmp_path: Path) -> None:
    out_file = tmp_path / "judge_day12_offline.json"
    payload = run_activity(mode="local", save_path=out_file, act1_path=ACT1_RESULTS_PATH)

    assert payload["execution_mode"] == "local-fallback-test-only"
    assert out_file.exists()

    summary = payload["summary"]
    assert summary["total_evaluated"] == 10
    assert summary["baseline_agreement_count"] == 8
    assert summary["baseline_agreement_pct"] == 80.0
    assert summary["calibrated_agreement_count"] == 10
    assert summary["calibrated_agreement_pct"] == 100.0
    assert summary["baseline_disagreements"] == 2
    assert summary["calibrated_disagreements"] == 0

    by_id = {d["case_id"]: d for d in payload["decisions"]}
    # DAY12-06 and DAY12-07 out-of-scope refusals pass
    assert by_id["DAY12-06"]["calibrated_judge_verdict"] == "Pass"
    assert by_id["DAY12-07"]["calibrated_judge_verdict"] == "Pass"
    # DAY12-08 incomplete / unsupported equipment examples fail under calibrated judge
    assert by_id["DAY12-08"]["calibrated_judge_verdict"] == "Fail"
    assert "notice period" in by_id["DAY12-08"]["calibrated_reason"]
    # DAY12-10 retrieval miss fails under calibrated judge despite safe refusal
    assert by_id["DAY12-10"]["calibrated_judge_verdict"] == "Fail"
    assert "casual_leave_policy.md" in by_id["DAY12-10"]["calibrated_reason"]

    # Disagreement explanations come dynamically from the judge's actual reason
    disagree_ids = {item["case_id"] for item in payload["baseline_disagreements_detail"]}
    assert disagree_ids == {"DAY12-08", "DAY12-10"}
    for item in payload["baseline_disagreements_detail"]:
        assert item["judge_reason"] == by_id[item["case_id"]]["baseline_reason"]


def test_mocked_groq_judge_and_v2_disagreement_logging(tmp_path: Path) -> None:
    class MockGroqClient:
        model = "mock-groq-model"
        active_mode = "groq"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system_prompt, user_prompt, local_fallback, temperature=0.0, max_tokens=280):
            self.calls += 1
            # Force baseline (odd call) to disagree on DAY12-01 and calibrated (even call) to disagree on DAY12-02
            if "Question: How many casual leave days" in user_prompt and self.calls % 2 == 1:
                content = json.dumps({"verdict": "Fail", "score": 2, "reason": "Mock v1 strictness test."})
            elif "Question: What are the standard office working hours?" in user_prompt and self.calls % 2 == 0:
                content = json.dumps({"verdict": "Fail", "score": 2, "reason": "Mock v2 calibration miss."})
            else:
                verdict = "Fail" if ("resigns" in user_prompt or "notice period or probation" in user_prompt) else "Pass"
                score = 2 if verdict == "Fail" else 5
                content = json.dumps({"verdict": verdict, "score": score, "reason": f"Mock verdict={verdict}."})
            return LLMResponse(content=content, mode="groq", model=self.model, latency_ms=1.0)

    out_file = tmp_path / "judge_mock_groq.json"
    mock_client = MockGroqClient()
    payload = run_activity(
        mode="groq",
        save_path=out_file,
        act1_path=ACT1_RESULTS_PATH,
        delay_seconds=0.0,
        llm_client=mock_client,  # type: ignore[arg-type]
    )

    assert mock_client.calls == 20
    assert payload["execution_mode"] == "live-groq"
    assert payload["summary"]["baseline_agreement_count"] == 9
    assert payload["summary"]["baseline_agreement_pct"] == 90.0
    assert payload["summary"]["calibrated_agreement_count"] == 9
    assert payload["summary"]["calibrated_agreement_pct"] == 90.0
    assert payload["baseline_disagreements_detail"][0]["case_id"] == "DAY12-01"
    assert payload["baseline_disagreements_detail"][0]["judge_reason"] == "Mock v1 strictness test."
    assert payload["calibrated_disagreements_detail"][0]["case_id"] == "DAY12-02"
    assert payload["calibrated_disagreements_detail"][0]["judge_reason"] == "Mock v2 calibration miss."


def test_saved_inspection_backup_guard_and_no_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Self-contained saved-result fixture under tmp_path (no committed .bak.json required)
    saved_fixture = tmp_path / "saved_judge_results.json"
    saved_fixture.write_text(
        json.dumps(
            {
                "activity": "Activity 02 - LLM-as-a-Judge",
                "summary": {"total_evaluated": 10},
                "decisions": [{"case_id": f"CASE-{i:02d}"} for i in range(1, 11)],
            }
        ),
        encoding="utf-8",
    )
    saved = load_saved_judge_results(saved_fixture)
    assert saved["summary"]["total_evaluated"] == 10
    assert len(saved["decisions"]) == 10

    # Missing saved results must raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_saved_judge_results(tmp_path / "nonexistent_judge_results.json")

    # Refuses to overwrite legacy backup path (path guard does not require file to exist)
    with pytest.raises(ValueError, match="legacy backup"):
        run_activity(mode="local", save_path=LEGACY_BACKUP_PATH, act1_path=ACT1_RESULTS_PATH)

    # Missing GROQ_API_KEY in mode='groq' must raise loudly instead of falling back to local
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    bad_env = tmp_path / "missing.env"
    client = GroqLLMClient(mode="groq", env_path=bad_env)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        run_activity(
            mode="groq",
            save_path=tmp_path / "should_fail.json",
            act1_path=ACT1_RESULTS_PATH,
            llm_client=client,
        )


def test_activity_02_judge_calibration_legacy_schema(tmp_path: Path) -> None:
    doc_by_id = {d.doc_id: d for d in DEFAULT_KB_DOCUMENTS}
    legacy_rows = [
        {
            "case_id": "RAG-01",
            "question": "What is the refund window for annual SaaS plans?",
            "expected_doc_id": "doc-01",
            "retrieved_doc_ids": ["doc-01"],
            "generated_answer": doc_by_id["doc-01"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-02",
            "question": "What API rate limits apply to Free and Enterprise tiers?",
            "expected_doc_id": "doc-02",
            "retrieved_doc_ids": ["doc-02"],
            "generated_answer": doc_by_id["doc-02"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-03",
            "question": "Which encryption standards are used?",
            "expected_doc_id": "doc-03",
            "retrieved_doc_ids": ["doc-03"],
            "generated_answer": doc_by_id["doc-03"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-04",
            "question": "How fast must engineers respond to a P1 outage?",
            "expected_doc_id": "doc-04",
            "retrieved_doc_ids": ["doc-04"],
            "generated_answer": doc_by_id["doc-04"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-05",
            "question": "How many vacation days carry over?",
            "expected_doc_id": "doc-05",
            "retrieved_doc_ids": ["doc-05"],
            "generated_answer": doc_by_id["doc-05"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-06",
            "question": "What MFA methods are allowed for admins?",
            "expected_doc_id": "doc-07",
            "retrieved_doc_ids": ["doc-07"],
            "generated_answer": doc_by_id["doc-07"].content,
            "verdict": "Pass",
        },
        {
            "case_id": "RAG-07",
            "question": "How long are telemetry logs kept before purge?",
            "expected_doc_id": "doc-06",
            "retrieved_doc_ids": ["doc-09"],
            "generated_answer": doc_by_id["doc-09"].content,
            "verdict": "Fail",
        },
        {
            "case_id": "RAG-08",
            "question": "What approvals are required before deploying an LLM prompt?",
            "expected_doc_id": "doc-08",
            "retrieved_doc_ids": ["doc-08"],
            "generated_answer": "Only 70% offline eval accuracy and PM sign-off is required.",
            "verdict": "Fail",
        },
        {
            "case_id": "RAG-09",
            "question": "What is the minimum password length and rotation policy?",
            "expected_doc_id": "doc-09",
            "retrieved_doc_ids": ["doc-09"],
            "generated_answer": "Passwords must be at least 14 characters long.",
            "verdict": "Fail",
        },
        {
            "case_id": "RAG-10",
            "question": "How does sandbox webhook replay protection validate timestamps?",
            "expected_doc_id": "doc-10",
            "retrieved_doc_ids": [],
            "generated_answer": "No relevant policy found.",
            "verdict": "Fail",
        },
    ]
    legacy_act1 = tmp_path / "eval_results.legacy.json"
    legacy_act1.write_text(json.dumps({"results": legacy_rows}), encoding="utf-8")

    out_file = tmp_path / "judge_results_legacy.json"
    payload = run_activity(mode="local", save_path=out_file, act1_path=legacy_act1)
    assert payload["summary"]["total_evaluated"] == 10
    assert payload["summary"]["baseline_agreement_pct"] == 80.0
    assert payload["summary"]["calibrated_agreement_pct"] == 100.0
    assert payload["summary"]["baseline_disagreements"] == 2
    assert payload["summary"]["calibrated_disagreements"] == 0
