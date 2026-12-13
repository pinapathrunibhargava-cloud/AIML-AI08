# Implementation Report — Activity 02: LLM-as-a-Judge

## 1. Concept Understanding
LLM-as-a-Judge uses a structured rubric prompt and a language model to evaluate RAG responses at scale, producing structured `Pass`/`Fail` verdicts, numeric scores, and evidence-backed explanations. Comparing judge decisions against human-reviewed ground truth measures alignment (`agreement %`), surfaces false positives from lenient rubrics, and guides rubric calibration (adding explicit criteria for completeness, unsupported claims, retrieval relevance, and appropriate refusals).

## 2. Objective
Evaluate the 10 finalized Day 12 Policy Q&A RAG evaluation outputs from Activity 01 (`activity_01_llm_evals/eval_results.json`) using both a baseline judge prompt and a calibrated strict judge prompt via Groq (`openai/gpt-oss-20b`), compare both judges' decisions against the **10 confirmed human-reviewed labels**, calculate agreement counts and percentages, and analyze disagreements and calibration.

> **Human-Review Scope:** Exactly **10 human-reviewed cases** (`DAY12-01` through `DAY12-10`) from Activity 01 were evaluated (8 `Pass`, 2 `Fail`). No claim of 20 human labels is made.

## 3. Judge Implementation & Evaluation Rubric
- **Packages & Technologies:** Python 3.13, `groq` (`1.7.0`), `python-dotenv` (`1.2.4`), `pytest` (`9.2.0`).
- **Actual Groq Model:** `openai/gpt-oss-20b` (`execution_mode="live-groq"`, `temperature=0.0`, `max_tokens=280`, `--delay 1.5` seconds between calls).
- **Integration with Activity 01 (`eval_results.json`):**
  - `load_or_generate_act1_results()` reads the 10 `REVIEWED` Day 12 cases from `activity_01_llm_evals/eval_results.json`.
  - `extract_evidence()` extracts `question`, `answerable`, `reference_context`, `expected_facts`, `expected_source_files`, `retrieved_chunk_ids`, `retrieved_source_files`, `retrieval_distances`, `retrieved_chunks` (full chunk metadata and text), `generated_answer`, and `human_label`.
  - `format_retrieved_chunks()` and `build_judge_user_prompt()` format `=== TRUSTED REFERENCE INFORMATION ===`, `=== RETRIEVED EVIDENCE (ACTUAL RAG OUTPUT) ===` (including chunk IDs, sources, distances, and full chunk text), and `=== CANDIDATE GENERATED ANSWER ===`. The `human_label` is excluded from the prompt so the judge decides independently.
  - Preserves `BASELINE_JUDGE_SYSTEM_PROMPT`, `CALIBRATED_JUDGE_SYSTEM_PROMPT`, and `_parse_judge_json` interfaces imported by Activity 07.

## 4. Baseline and Calibrated Judge Prompts
- **Baseline Judge (`BASELINE_JUDGE_SYSTEM_PROMPT`):**
  - Uses a 1–5 rubric (`5`: fully faithful, complete, accurate; `3`: mostly relevant/plausible with minor omissions or safe refusals allowed; `1`: off-topic or wrong) with `Pass if score >= 3`.
- **Calibrated Judge (`CALIBRATED_JUDGE_SYSTEM_PROMPT`):**
  - Removes all legacy synthetic examples and enforces 7 explicit criteria with `Pass ONLY if score >= 4` and zero violations:
    1. **Factual correctness** against trusted reference policy.
    2. **Relevance** to the user question.
    3. **Completeness** against expected facts (e.g., failing omitted notice-period obligations on resignation).
    4. **Grounding** and citation in retrieved and reference information.
    5. **Unsupported claims or hallucinations** (failing fabricated or unsupported illustrative examples).
    6. **Retrieval relevance** (for answerable questions, failing when retrieved chunks come from an unrelated document even if the model safely refuses).
    7. **Appropriate refusal for unanswerable questions** (`Pass` when out-of-scope questions are properly refused).

## 5. Structured Decisions, Human Comparison & Disagreement Analysis
- `_parse_judge_json()` parses JSON output into `{"verdict": "Pass" | "Fail", "score": 1..5, "reason": "..."}` (clamping scores to `1–5` and defaulting unparseable/truncated outputs safely to `Fail`, `score=1`).
- `run_activity()` compares both `baseline_v1` and `calibrated_v2` against the 10 confirmed `human_label` values, dynamically recording every disagreement into `baseline_disagreements_detail`, `calibrated_disagreements_detail`, and `disagreement_analysis` using the judge's actual reasoning.

### Live Evaluation Results (`judge_results.json`)
- **Model & Execution Mode:** `openai/gpt-oss-20b` (`live-groq`)
- **Total Cases Evaluated:** **10**
- **Baseline Judge (v1) Agreement:** **8/10 (80.0%)** — **2 disagreements** (`DAY12-08`, `DAY12-10`)
- **Calibrated Judge (v2) Agreement:** **10/10 (100.0%)** — **0 disagreements**

| Case ID | Human Label | Baseline v1 (Score) | Baseline Agrees | Calibrated v2 (Score) | Calibrated Agrees |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DAY12-01` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-02` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-03` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-04` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-05` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-06` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-07` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-08` | Fail | Pass (5) | **No** | Fail (1) | Yes |
| `DAY12-09` | Pass | Pass (5) | Yes | Pass (5) | Yes |
| `DAY12-10` | Fail | Pass (5) | **No** | Fail (1) | Yes |

### Explanation of the Two Baseline Disagreements & Calibration Behavior
1. **`DAY12-08` (Resignation Exit Steps & Equipment Obligations):**
   - **Human Verdict:** `Fail` (answer omitted `notice period` from `resignation_policy.md` and introduced unsupported equipment examples `phones, access cards`).
   - **Baseline v1 Verdict:** `Pass` (`score=5`, reason: *"Answer fully reflects policy: resignation submission, handover, and equipment return."*). The lenient baseline rubric accepted partial correctness without enforcing expected-fact completeness or penalizing unsupported parenthetical examples.
   - **Calibrated Rubric Correction & Observed Run Detail:** The calibrated rubric explicitly requires failing answers that omit expected obligations or add unsupported examples. In the saved `openai/gpt-oss-20b` run, `calibrated_v2` recorded `Fail` (`score=1`, `calibrated_agrees=True`), though the raw response hit an empty/unparseable output within `max_tokens=280` (`"Unparseable judge output: "`) and triggered `_parse_judge_json()`'s fail-closed fallback.
2. **`DAY12-10` (Notice Period / Probation Duration Negative-Boundary Question):**
   - **Human Verdict:** `Fail` (`Retrieval Miss` — retriever returned `casual_leave_policy.md_section1_chunk0` instead of `resignation_policy.md` / `probation_policy.md`, even though the refusal was safe).
   - **Baseline v1 Verdict:** `Pass` (`score=5`, reason: *"The answer correctly states that the policy documents do not specify a numeric notice period or probation duration."*). The baseline rubric evaluated the refusal text without penalizing wrong-document retrieval on an answerable policy question.
   - **Calibrated Rubric Correction & Observed Run Detail:** Criterion 6 of the calibrated rubric explicitly requires failing answerable questions when retrieved chunks come from an unrelated document. In the saved `openai/gpt-oss-20b` run, `calibrated_v2` recorded `Fail` (`score=1`, `calibrated_agrees=True`); notably, the raw model response began outputting `{"verdict":"Pass","score":5,"reason":"The response appropriately refuses to answ...` before truncating at `max_tokens=280`, so `_parse_judge_json()`'s fail-closed fallback produced `Fail`. Increasing `max_tokens` (e.g., `512`–`768` for reasoning models like `openai/gpt-oss-20b`) is recommended for future runs so full reasoning and JSON complete without truncation.

## 6. Generated & Maintained Files
- `activity_02_llm_as_a_judge/run_judge.py` — Judge runner, prompts, evidence extraction/formatting, disagreement analysis, and safety CLI (`--execute-live`, `--from-saved`, `--delay`, `--max-tokens`).
- `activity_02_llm_as_a_judge/test_judge.py` — Offline test suite covering Day 12 schema compatibility, chunk formatting, `DAY12-06`/`07`/`08`/`10` scenarios, disagreement logging, mocked Groq parsing, backup guard, and Activity 07 compatibility.
- `activity_02_llm_as_a_judge/judge_results.json` — Saved live `openai/gpt-oss-20b` evaluation results (10 cases, 8/10 baseline agreement, 10/10 calibrated agreement).
- `activity_02_llm_as_a_judge/judge_results.legacy_tfidf.bak.json` — Preserved backup of the earlier synthetic TF-IDF results.
- `activity_02_llm_as_a_judge/IMPLEMENTATION_REPORT.md` — This implementation report.

## 7. Exact Execution & Inspection Commands
Run live Groq LLM-as-a-Judge evaluation (requires `--execute-live`; rate-limited at `1.5s` delay):
```powershell
python activity_02_llm_as_a_judge/run_judge.py --execute-live
```
Inspect saved `judge_results.json` without making any API calls:
```powershell
python activity_02_llm_as_a_judge/run_judge.py --from-saved
```
Run offline verification tests:
```powershell
pytest activity_02_llm_as_a_judge/test_judge.py activity_07_eval_security_harness/test_harness.py activity_01_llm_evals/test_evals.py -v
```
*(In this Windows environment, `C:\Users\pinap\AppData\Local\Python\pythoncore-3.13-64\python.exe` is used as the Python 3.13 executable.)*

## 8. Offline Validation & Verification Results
- **Live Results Verified Against `judge_results.json`:** `model="openai/gpt-oss-20b"`, `execution_mode="live-groq"`, `total_evaluated=10`, `baseline_agreement_count=8` (`80.0%`), `calibrated_agreement_count=10` (`100.0%`), `baseline_disagreements=2` (`DAY12-08`, `DAY12-10`), `calibrated_disagreements=0`.
- **Offline Pytest Suite (`pytest activity_02_llm_as_a_judge/test_judge.py activity_07_eval_security_harness/test_harness.py activity_01_llm_evals/test_evals.py -v`):**
  - Activity 02 (`test_judge.py`): **7 passed**
  - Activity 07 (`test_harness.py`): **2 passed**
  - Activity 01 (`test_evals.py`): **4 passed**
  - **Total: 13 passed in 3.84 seconds** (verified in offline test run; no Groq API calls were made during testing).

## 9. Limitations
- On reasoning-capable models such as `openai/gpt-oss-20b`, `--max-tokens 280` caused empty or truncated JSON outputs on `DAY12-08` and `DAY12-10` under the longer `CALIBRATED_JUDGE_SYSTEM_PROMPT`, causing `_parse_judge_json()`'s fail-closed fallback (`Fail`, `score=1`) to trigger rather than cleanly parsed JSON justifications.
- Evaluation covers the 10 human-reviewed Day 12 cases from Activity 01; Activity 07's harness continues to run its own 30-question RAG suite independently.
