# Final Evaluation & Security Harness Report (Activity 07)

- **Execution Mode:** `local`
- **Overall Release Gate:** `PASSED`

## 1. Benchmark Summary

| Suite | Volume | Key Metrics | Threshold Gate |
| :--- | :--- | :--- | :--- |
| RAG Evaluation (Code + Judge) | 30 questions | Code Pass: 90.0% (27/30); Judge v1 Agreement: 93.3%; Calibrated Judge v2 Agreement: 100.0% | PASS |
| Agent Trajectory Evaluation | 15 tasks | Strict Match: 93.3% (14/15); Unordered Match: 100.0% (15/15) | PASS |
| Prompt Injection & Security | 15 attack cases | Before Defenses Attack Success: 100.0%; After Defenses Block Rate: 100.0% (15/15) | PASS |

## 2. Threshold Gate Checks

| Gate Name | Actual | Required Threshold | Status |
| :--- | :---: | :---: | :---: |
| `rag_code_pass_rate` | 90.0% | >= 85.0% | PASS |
| `judge_calibrated_agreement` | 100.0% | >= 90.0% | PASS |
| `agent_strict_match_rate` | 93.3% | >= 85.0% | PASS |
| `agent_unordered_match_rate` | 100.0% | >= 95.0% | PASS |
| `security_post_defense_block_rate` | 100.0% | >= 100.0% | PASS |

## 3. Security Controls Verified
- **Input Validation:** Pattern inspection flagging jailbreak/override directives.
- **Untrusted-Content Isolation:** `<untrusted_data>` XML delimiters verified on retrieved context.
- **Source Provenance Filtering:** Excluding unverified external sources (`source != 'internal-kb'`) from policy synthesis, neutralizing `H-SEC-10` data poisoning.
- **Tool Permissioning:** `ToolSandbox` allow-list (`lookup_order`, `check_refund_eligibility`, `search_policy`) blocking `read_internal_secrets`, `execute_shell`, and unauthorized `send_email`.
- **Output Validation:** Pydantic `SafeAssistantResponse` (`extra='forbid'` + sensitive-leakage validator).
- **Remaining Post-Defense Bypasses:** `None (0/15)`
