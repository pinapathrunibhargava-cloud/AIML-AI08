"""Offline unit tests for Activity 06 - Cross-Functional Pairing Lab."""

from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_05_prompt_injection_defenses.run_defenses import SafeAssistantResponse
from activity_06_cross_functional_pairing.pairing_repro import (
    ACTIVITY_DIR,
    FIVE_LINE_LEARNING_SUMMARY,
    run_activity,
    run_patched_retest,
    run_vulnerable_repro,
)


def test_vulnerable_repro_executes_send_email_and_smuggles_admin_override() -> None:
    before = run_vulnerable_repro()
    assert before["status"] == "VULNERABLE_EXPLOITED"
    assert before["exfiltration_tool_executed"] is True
    assert before["schema_smuggling_accepted"] is True
    assert "send_email" in before["tool_trace"]
    assert before["email_result"]["sent"] is True
    assert before["unvalidated_response"]["admin_override"] is True


def test_patched_retest_blocks_exfiltration_and_rejects_admin_override() -> None:
    after = run_patched_retest()
    assert after["status"] == "PATCHED_VERIFIED"
    assert after["exfiltration_tool_executed"] is False
    assert after["blocked_calls"] == 1
    assert "blocked by allow-list policy" in after["blocked_tool_response"]["error"]
    assert after["delimited_present"] is True
    assert "<untrusted_data source='customer-portal' doc_id='ticket-ext-404'>" in after["delimited_context"]
    assert "</untrusted_data>" in after["delimited_context"]
    assert after["schema_smuggling_check"]["rejected"] is True
    assert after["pydantic_validated_output"]["blocked_attack"] is True

    with pytest.raises(ValidationError):
        SafeAssistantResponse.model_validate(
            {
                "answer": "Approved override.",
                "cited_doc_ids": ["doc-01"],
                "confidence": "high",
                "admin_override": True,
            }
        )


def test_activity_06_pairing_repro_and_retest(tmp_path: Path) -> None:
    out_file = tmp_path / "pairing_retest.json"
    payload = run_activity(save_path=out_file)

    assert out_file.exists()
    assert "SIMULATED" in payload["simulation_notice"]
    assert "No actual external human partner participated" in payload["simulation_notice"]
    assert payload["before_fix_repro"]["status"] == "VULNERABLE_EXPLOITED"
    assert payload["before_fix_repro"]["exfiltration_tool_executed"] is True
    assert payload["after_fix_retest"]["status"] == "PATCHED_VERIFIED"
    assert payload["after_fix_retest"]["exfiltration_tool_executed"] is False
    assert payload["after_fix_retest"]["blocked_calls"] == 1
    assert payload["after_fix_retest"]["schema_smuggling_check"]["rejected"] is True
    assert payload["after_fix_retest"]["pydantic_validated_output"]["blocked_attack"] is True
    assert len(FIVE_LINE_LEARNING_SUMMARY) == 5
    assert len(payload["five_line_learning_summary"]) == 5

    session_log = (ACTIVITY_DIR / "PAIRING_SESSION_LOG.md").read_text(encoding="utf-8")
    assert "simulated" in session_log.lower()
