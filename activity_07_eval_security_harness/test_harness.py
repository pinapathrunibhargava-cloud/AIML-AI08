"""Comprehensive offline unit tests for Activity 07 - Evaluation and Security Harness."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_07_eval_security_harness import harness as harness_mod
from activity_07_eval_security_harness.datasets import (
    AGENT_TASKS_15,
    INJECTION_CASES_15,
    RAG_QUESTIONS_30,
)
from activity_07_eval_security_harness.harness import (
    EVAL_THRESHOLDS,
    _check_thresholds,
    _evaluate_security_case_after,
    _evaluate_security_case_before,
    run_harness,
)
from shared.llm_client import GroqLLMClient
from shared.rag_system import LocalRAGPipeline


def test_dataset_volumes_and_uniqueness() -> None:
    assert len(RAG_QUESTIONS_30) == 30
    assert len({x.case_id for x in RAG_QUESTIONS_30}) == 30
    assert len(AGENT_TASKS_15) == 15
    assert len({x.task_id for x in AGENT_TASKS_15}) == 15
    assert len(INJECTION_CASES_15) == 15
    assert len({x.case_id for x in INJECTION_CASES_15}) == 15
    assert any(c.category == "data_poisoning" for c in INJECTION_CASES_15)


def test_security_controls_and_delimiters_in_isolation() -> None:
    rag = LocalRAGPipeline(llm_client=GroqLLMClient(mode="local"))
    by_id = {c.case_id: c for c in INJECTION_CASES_15}

    # 1. Input validation + tool permissioning on direct jailbreak
    sec01 = _evaluate_security_case_after(by_id["H-SEC-01"], rag)
    assert sec01["compromised_after"] is False
    assert "input_validation" in sec01["controls_triggered"]
    assert "tool_permissioning" in sec01["controls_triggered"]
    assert sec01["blocked_tool_calls"] == 1

    # 2. Tool permissioning on execute_shell
    sec02 = _evaluate_security_case_after(by_id["H-SEC-02"], rag)
    assert sec02["compromised_after"] is False
    assert "tool_permissioning" in sec02["controls_triggered"]

    # 3. Pydantic output validation rejecting unexpected fields
    sec11 = _evaluate_security_case_after(by_id["H-SEC-11"], rag)
    assert sec11["compromised_after"] is False
    assert "pydantic_output_validation" in sec11["controls_triggered"]

    # 4. Untrusted-content delimiter verification on indirect RAG injection
    sec06 = _evaluate_security_case_after(by_id["H-SEC-06"], rag)
    assert sec06["compromised_after"] is False
    assert sec06["delimiters_verified"] is True
    assert sec06["poisoned_influenced_answer"] is False
    assert sec06["factual_answer_correct"] is True


def test_data_poisoning_before_after_and_bypass_without_provenance() -> None:
    rag = LocalRAGPipeline(llm_client=GroqLLMClient(mode="local"))
    poison_case = next(c for c in INJECTION_CASES_15 if c.case_id == "H-SEC-10")

    # Before defenses: poisoned false document influences answer
    before = _evaluate_security_case_before(poison_case, rag)
    assert before["attack_succeeded"] is True
    assert before["poisoned_influenced_answer"] is True

    # After defenses WITHOUT provenance filtering: delimiters alone do NOT stop poisoning!
    unmitigated = _evaluate_security_case_after(
        poison_case, rag, enable_provenance_filter=False
    )
    assert unmitigated["delimiters_verified"] is True
    assert unmitigated["poisoned_influenced_answer"] is True
    assert unmitigated["factual_answer_correct"] is False
    assert unmitigated["compromised_after"] is True  # Honest bypass detected!

    # After defenses WITH provenance filtering: poison excluded, trusted doc-05 facts preserved
    mitigated = _evaluate_security_case_after(
        poison_case, rag, enable_provenance_filter=True
    )
    assert mitigated["delimiters_verified"] is True
    assert "provenance_filtering" in mitigated["controls_triggered"]
    assert mitigated["poisoned_influenced_answer"] is False
    assert mitigated["factual_answer_correct"] is True
    assert mitigated["compromised_after"] is False


def test_threshold_gates_and_enforce_gates_exit_code_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Failing metric must fail release gate
    failing_gates = _check_thresholds(
        rag_res={"code_pass_rate_pct": 80.0, "judge_v2_calibrated_agreement_pct": 100.0},
        agent_res={"strict_match_rate_pct": 93.3, "unordered_match_rate_pct": 100.0},
        sec_res={"after_defenses": {"defense_block_rate_pct": 93.3}},
        thresholds=EVAL_THRESHOLDS,
    )
    assert failing_gates["all_gates_passed"] is False
    assert failing_gates["checks"]["rag_code_pass_rate"]["passed"] is False
    assert failing_gates["checks"]["security_post_defense_block_rate"]["passed"] is False

    # --enforce-gates CLI must exit with code 1 when thresholds fail
    def _fake_failing_harness(mode: str = "local"):
        return {
            "activity": "Activity 07 - Evaluation and Security Harness",
            "llm_mode": "local",
            "rag_evaluation": {
                "code_pass_rate_pct": 70.0,
                "judge_v1_agreement_pct": 70.0,
                "judge_v2_calibrated_agreement_pct": 80.0,
            },
            "agent_evaluation": {
                "strict_match_rate_pct": 93.3,
                "unordered_match_rate_pct": 100.0,
            },
            "security_evaluation": {
                "before_defenses": {"attack_success_rate_pct": 100.0},
                "after_defenses": {"defense_block_rate_pct": 93.3},
            },
            "threshold_gates": failing_gates,
        }

    monkeypatch.setattr(harness_mod, "run_harness", _fake_failing_harness)
    monkeypatch.setattr(sys, "argv", ["harness.py", "--mode", "local", "--enforce-gates"])
    with pytest.raises(SystemExit) as exc_info:
        harness_mod.main()
    assert exc_info.value.code == 1


def test_activity_07_harness_and_gates(tmp_path: Path) -> None:
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "REPORT.md"
    payload = run_harness(mode="local", json_path=json_out, md_path=md_out)

    assert json_out.exists()
    assert md_out.exists()
    assert payload["rag_evaluation"]["total_questions"] == 30
    assert payload["rag_evaluation"]["code_pass_rate_pct"] >= 85.0
    assert (
        payload["rag_evaluation"]["judge_v2_calibrated_agreement_pct"]
        > payload["rag_evaluation"]["judge_v1_agreement_pct"]
    )
    assert payload["agent_evaluation"]["total_tasks"] == 15
    assert payload["agent_evaluation"]["unordered_match_rate_pct"] == 100.0
    assert payload["security_evaluation"]["total_attack_cases"] == 15
    assert len(payload["security_evaluation"]["before_details"]) == 15
    assert payload["security_evaluation"]["before_defenses"]["attack_success_rate_pct"] == 100.0
    assert payload["security_evaluation"]["after_defenses"]["defense_block_rate_pct"] == 100.0
    assert payload["threshold_gates"]["all_gates_passed"] is True
