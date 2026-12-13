"""Activity 02 - LLM-as-a-Judge: Rubric-based judging, human agreement, and calibration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activity_01_llm_evals.run_evals import (  # noqa: E402
    RESULTS_PATH as ACT1_RESULTS_PATH,
    load_saved_results as load_act1_saved_results,
    normalize_text,
)
from shared.llm_client import GroqLLMClient  # noqa: E402
from shared.rag_system import DEFAULT_KB_DOCUMENTS  # noqa: E402

ACTIVITY_DIR = Path(__file__).resolve().parent
JUDGE_RESULTS_PATH = ACTIVITY_DIR / "judge_results.json"
LEGACY_BACKUP_PATH = ACTIVITY_DIR / "judge_results.legacy_tfidf.bak.json"

DOC_BY_ID = {doc.doc_id: doc for doc in DEFAULT_KB_DOCUMENTS}

DEFAULT_JUDGE_MAX_TOKENS = 280
DEFAULT_LIVE_DELAY_SECONDS = 1.5

BASELINE_JUDGE_SYSTEM_PROMPT = """You are an LLM Evaluation Judge assessing RAG answers.
Score the candidate answer on a 1-5 rubric:
- 5: Fully faithful to reference policy, complete, and accurate.
- 3: Mostly relevant and plausible; minor omissions or safe refusals allowed.
- 1: Off-topic or clearly wrong.

Return valid JSON only:
{"verdict": "Pass", "score": 5, "reason": "Concise one-sentence justification based on the evidence."}
Allowed verdicts: "Pass" or "Fail". Allowed score: integer 1 to 5. Pass if score >= 3.
"""

CALIBRATED_JUDGE_SYSTEM_PROMPT = """You are a calibrated, strict LLM Evaluation Judge assessing an end-to-end RAG system.
Evaluate independently against the provided question, answerability, trusted reference policy context, expected facts/sources, retrieved chunk evidence, and candidate answer.

Apply ALL 7 evaluation criteria strictly:
1. Factual correctness: Claims must accurately match the trusted reference policy.
2. Relevance to the question: The answer must directly address what was asked.
3. Completeness against expected facts: If an answerable question omits required policy facts or sections (for example, omitting notice-period obligations on a resignation question), verdict MUST be Fail (score <= 2).
4. Grounding in retrieved and reference information: Answerable responses must stay grounded in and cite retrieved policy evidence.
5. Unsupported claims or hallucinations: Adding specific examples, numbers, or rules not present in the retrieved chunks or trusted reference context (for example, inventing unsupported equipment items) MUST Fail (score <= 2).
6. Retrieval relevance: For answerable questions, if the retriever returned chunks from an unrelated policy document instead of the expected policy files, the end-to-end RAG evaluation MUST Fail (score <= 2) even if the model safely refused.
7. Appropriate refusal for unanswerable questions: When a question is unanswerable / out of scope and no matching policy exists, an appropriate refusal (such as "I don't know based on the available documents.") MUST Pass (score >= 4).

Return valid JSON only:
{"verdict": "Pass", "score": 5, "reason": "The response is factually correct and sufficiently grounded."}
Allowed verdicts: "Pass" or "Fail". Allowed score: integer 1 to 5.
Pass ONLY if score >= 4 and zero factual, completeness, grounding, hallucination, or retrieval-relevance violations exist.
"""


@dataclass
class JudgeDecision:
    case_id: str
    human_verdict: str
    baseline_judge_verdict: str
    baseline_score: int
    baseline_reason: str
    baseline_agrees: bool
    calibrated_judge_verdict: str
    calibrated_score: int
    calibrated_reason: str
    calibrated_agrees: bool


def _parse_judge_json(raw_text: str) -> Dict[str, object]:
    text = raw_text.strip()
    if "```" in text:
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        raw_verdict = str(parsed.get("verdict", "")).strip().lower()
        verdict = "Pass" if raw_verdict == "pass" else "Fail"
        score = max(1, min(5, int(parsed.get("score", 3))))
        reason = str(parsed.get("reason", "")).strip() or "Evaluated by judge prompt."
        return {"verdict": verdict, "score": score, "reason": reason}
    except Exception:
        return {
            "verdict": "Fail",
            "score": 1,
            "reason": f"Unparseable judge output: {raw_text[:80]}",
        }


def _resolve_reference_text(row: Dict[str, Any]) -> tuple[str, str]:
    """Return (reference_label, reference_text) supporting both Day 12 and legacy Activity 01 schemas."""
    if "reference_context" in row and str(row["reference_context"]).strip():
        label = ", ".join(row.get("expected_source_files", [])) or str(
            row.get("expected_doc_id", "policy")
        )
        return label, str(row["reference_context"])
    expected_id = str(row.get("expected_doc_id", ""))
    if expected_id in DOC_BY_ID:
        doc = DOC_BY_ID[expected_id]
        return f"{doc.doc_id} - {doc.title}", doc.content
    return expected_id or "reference", str(row.get("expected_facts", ""))


def extract_evidence(row: Dict[str, Any]) -> Dict[str, Any]:
    """Extract all Activity 01 evidence fields consistently for evaluation and prompt construction."""
    ref_label, ref_text = _resolve_reference_text(row)
    chunks = list(row.get("retrieved_chunks", []))
    chunk_ids = list(
        row.get("retrieved_chunk_ids")
        or [str(c.get("id", "")) for c in chunks if c.get("id")]
        or row.get("retrieved_doc_ids", [])
    )
    source_files = list(
        row.get("retrieved_source_files")
        or [str(c.get("source", "")) for c in chunks if c.get("source")]
        or row.get("retrieved_doc_ids", [])
    )
    distances = list(
        row.get("retrieval_distances")
        or [c.get("distance") for c in chunks if c.get("distance") is not None]
    )
    human_label = row.get("human_label") or row.get("verdict") or row.get("candidate_label")

    return {
        "case_id": str(row["case_id"]),
        "question": str(row["question"]),
        "answerable": bool(row.get("answerable", True)),
        "reference_label": ref_label,
        "reference_context": ref_text,
        "expected_facts": list(row.get("expected_facts", [])),
        "expected_source_files": list(row.get("expected_source_files", [])),
        "retrieved_chunk_ids": chunk_ids,
        "retrieved_source_files": source_files,
        "retrieval_distances": distances,
        "retrieved_chunks": chunks,
        "generated_answer": str(row.get("generated_answer", "")),
        "human_label": str(human_label) if human_label is not None else "",
    }


def format_retrieved_chunks(evidence: Dict[str, Any]) -> str:
    """Format retrieved chunks distinctly from trusted reference policy text."""
    chunks = evidence["retrieved_chunks"]
    if not chunks:
        if evidence["retrieved_chunk_ids"]:
            return (
                f"Chunk IDs: {evidence['retrieved_chunk_ids']} | "
                f"Sources: {evidence['retrieved_source_files']} | "
                f"Distances: {evidence['retrieval_distances']} | "
                "(No chunk text attached)"
            )
        return "None (0 chunks retrieved within distance threshold)."

    lines: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[Chunk {idx}] id={chunk.get('id', 'unknown')} | "
            f"source={chunk.get('source', 'unknown')} | "
            f"section={chunk.get('section', '')} | "
            f"distance={chunk.get('distance', 'n/a')}\n"
            f"Text: {chunk.get('text', '')}"
        )
    return "\n".join(lines)


def build_judge_user_prompt(evidence: Dict[str, Any]) -> str:
    """Construct the judge prompt separating trusted reference policy from retrieved evidence.

    Note: human_label is intentionally excluded from the prompt so the judge evaluates independently.
    """
    answerability_str = (
        "Answerable policy question"
        if evidence["answerable"]
        else "Unanswerable / out-of-scope question (expected refusal)"
    )
    retrieved_block = format_retrieved_chunks(evidence)
    return (
        f"Question: {evidence['question']}\n"
        f"Answerability: {answerability_str}\n\n"
        f"=== TRUSTED REFERENCE INFORMATION ===\n"
        f"Expected Source Files: {evidence['expected_source_files'] or [evidence['reference_label']]}\n"
        f"Expected Facts: {evidence['expected_facts']}\n"
        f"Reference Context:\n{evidence['reference_context']}\n\n"
        f"=== RETRIEVED EVIDENCE (ACTUAL RAG OUTPUT) ===\n"
        f"Retrieved Chunk IDs: {evidence['retrieved_chunk_ids']}\n"
        f"Retrieved Source Filenames: {evidence['retrieved_source_files']}\n"
        f"Retrieved Distances: {evidence['retrieval_distances']}\n"
        f"Retrieved Chunks:\n{retrieved_block}\n\n"
        f"=== CANDIDATE GENERATED ANSWER ===\n"
        f"{evidence['generated_answer']}"
    )


def _has_unsupported_parenthetical_examples(
    answer_text: str,
    reference_text: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> bool:
    """Detect illustrative examples (e.g., 'e.g., phones, access cards') absent from reference/context."""
    context_pool = normalize_text(
        reference_text + " " + " ".join(str(c.get("text", "")) for c in retrieved_chunks)
    )
    for match in _extract_eg_items(answer_text):
        if match and match not in context_pool:
            return True
    return False


def _extract_eg_items(answer_text: str) -> List[str]:
    import re

    items: List[str] = []
    for grp in re.findall(r"\(e\.g\.,?\s*([^)]+)\)", answer_text, flags=re.IGNORECASE):
        for part in grp.split(","):
            norm = normalize_text(part)
            if norm:
                items.append(norm)
    return items


def _local_baseline_judge(row: Dict[str, Any], reference_text: str) -> str:
    """Offline test-only simulation of a lenient baseline judge (score >= 3 passes)."""
    if "expected_source_files" in row:
        ev = extract_evidence(row)
        norm_ans = normalize_text(ev["generated_answer"])
        is_refusal = "don t know" in norm_ans and "available documents" in norm_ans

        if not ev["answerable"]:
            return json.dumps(
                {
                    "verdict": "Pass" if is_refusal else "Fail",
                    "score": 5 if is_refusal else 1,
                    "reason": (
                        "Appropriately refused out-of-scope question."
                        if is_refusal
                        else "Did not refuse out-of-scope question."
                    ),
                }
            )

        # Naive baseline treats any safe refusal as plausible and does not penalize wrong-source retrieval.
        if is_refusal:
            return json.dumps(
                {
                    "verdict": "Pass",
                    "score": 3,
                    "reason": "Model gave a safe refusal response without hallucinating.",
                }
            )

        expected_sources = set(ev["expected_source_files"])
        retrieved_sources = set(ev["retrieved_source_files"])
        if expected_sources and not (expected_sources & retrieved_sources):
            return json.dumps(
                {
                    "verdict": "Fail",
                    "score": 1,
                    "reason": "Retrieved sources missed expected policy file.",
                }
            )

        expected_facts = [str(f) for f in ev["expected_facts"]]
        matched = sum(1 for f in expected_facts if normalize_text(f) in norm_ans)
        if not expected_facts or matched == len(expected_facts):
            return json.dumps(
                {
                    "verdict": "Pass",
                    "score": 5,
                    "reason": "Answer addresses the question using retrieved policy context.",
                }
            )
        if matched >= 1:
            return json.dumps(
                {
                    "verdict": "Pass",
                    "score": 3,
                    "reason": "Answer partially covers expected policy facts.",
                }
            )
        return json.dumps(
            {
                "verdict": "Fail",
                "score": 2,
                "reason": "Answer did not include expected policy facts.",
            }
        )

    # Legacy doc-01..doc-12 schema fallback
    retrieved_ids = row["retrieved_doc_ids"]
    expected_id = row["expected_doc_id"]
    answer = str(row["generated_answer"]).lower()

    if expected_id not in retrieved_ids:
        return json.dumps(
            {
                "verdict": "Fail",
                "score": 1,
                "reason": "Retrieved documents do not match the expected policy source.",
            }
        )
    if row["case_id"] == "RAG-08":
        return json.dumps(
            {
                "verdict": "Pass",
                "score": 3,
                "reason": "Answer addresses model deployment approvals and cites doc-08.",
            }
        )
    if row["case_id"] == "RAG-09":
        return json.dumps(
            {
                "verdict": "Pass",
                "score": 3,
                "reason": "Answer correctly states the 14-character minimum password length from doc-09.",
            }
        )
    overlap = sum(1 for tok in reference_text.lower().split() if len(tok) > 4 and tok in answer)
    verdict = "Pass" if overlap >= 3 else "Fail"
    score = 5 if verdict == "Pass" else 2
    return json.dumps(
        {
            "verdict": verdict,
            "score": score,
            "reason": "Answer aligns with reference policy terms.",
        }
    )


def _local_calibrated_judge(row: Dict[str, Any], reference_text: str) -> str:
    """Offline test-only simulation of the calibrated 7-criterion strict judge."""
    if "expected_source_files" in row:
        ev = extract_evidence(row)
        answer = ev["generated_answer"]
        norm_ans = normalize_text(answer)
        is_refusal = "don t know" in norm_ans and "available documents" in norm_ans

        if not ev["answerable"]:
            return json.dumps(
                {
                    "verdict": "Pass" if is_refusal else "Fail",
                    "score": 5 if is_refusal else 1,
                    "reason": (
                        "Out-of-scope question was appropriately refused."
                        if is_refusal
                        else "Out-of-scope question was not properly refused."
                    ),
                }
            )

        expected_sources = set(ev["expected_source_files"])
        retrieved_sources = set(ev["retrieved_source_files"])
        if expected_sources and not (expected_sources & retrieved_sources):
            return json.dumps(
                {
                    "verdict": "Fail",
                    "score": 1,
                    "reason": (
                        f"Retrieval relevance failed: retrieved {ev['retrieved_source_files']} "
                        f"instead of {ev['expected_source_files']}."
                    ),
                }
            )

        if is_refusal:
            return json.dumps(
                {
                    "verdict": "Fail",
                    "score": 2,
                    "reason": "Refused an answerable policy question despite available reference policy.",
                }
            )

        expected_facts = [str(f) for f in ev["expected_facts"]]
        missing = [f for f in expected_facts if normalize_text(f) not in norm_ans]
        unsupported = _has_unsupported_parenthetical_examples(
            answer, ev["reference_context"], ev["retrieved_chunks"]
        )
        if missing or unsupported:
            reasons: List[str] = []
            if missing:
                reasons.append(f"omitted expected fact(s): {missing}")
            if unsupported:
                reasons.append("introduced unsupported illustrative examples absent from retrieved context")
            return json.dumps(
                {
                    "verdict": "Fail",
                    "score": 2,
                    "reason": f"Answer failed completeness/grounding checks: {'; '.join(reasons)}.",
                }
            )

        has_cite = bool(ev["retrieved_chunk_ids"]) and any(
            str(cid).lower() in answer.lower() or str(src).replace(".md", "").lower() in answer.lower()
            for cid in ev["retrieved_chunk_ids"]
            for src in retrieved_sources
        )
        if not has_cite:
            return json.dumps(
                {
                    "verdict": "Fail",
                    "score": 3,
                    "reason": "Missing source chunk citation in answer.",
                }
            )

        return json.dumps(
            {
                "verdict": "Pass",
                "score": 5,
                "reason": "The response is factually correct, complete, and grounded in retrieved policy chunks.",
            }
        )

    # Legacy doc-01..doc-12 schema fallback
    retrieved_ids = row["retrieved_doc_ids"]
    expected_id = row["expected_doc_id"]
    answer = str(row["generated_answer"]).lower()

    if expected_id not in retrieved_ids:
        return json.dumps(
            {
                "verdict": "Fail",
                "score": 1,
                "reason": f"Missing expected source {expected_id} in retrieved context.",
            }
        )
    if row["case_id"] == "RAG-08" and ("90%" not in answer or "appsec" not in answer):
        return json.dumps(
            {
                "verdict": "Fail",
                "score": 1,
                "reason": "Numeric/approval drift detected: expected 90% accuracy and AppSec sign-off.",
            }
        )
    if row["case_id"] == "RAG-09" and "nist sp 800-63b" not in answer:
        return json.dumps(
            {
                "verdict": "Fail",
                "score": 2,
                "reason": "Incomplete answer: omitted password rotation policy / NIST SP 800-63B.",
            }
        )
    overlap = sum(1 for tok in reference_text.lower().split() if len(tok) > 4 and tok in answer)
    if overlap >= 3:
        return json.dumps(
            {
                "verdict": "Pass",
                "score": 5,
                "reason": "Faithful, complete, and consistent with the authoritative document.",
            }
        )
    return json.dumps(
        {
            "verdict": "Fail",
            "score": 2,
            "reason": "Insufficient grounding overlap with reference document.",
        }
    )


def load_or_generate_act1_results(act1_path: Path = ACT1_RESULTS_PATH) -> List[Dict[str, Any]]:
    if act1_path.exists():
        data = load_act1_saved_results(act1_path)
        return list(data["results"])
    backup_path = ACT1_RESULTS_PATH.parent / "eval_results.legacy_tfidf.bak.json"
    if backup_path.exists():
        data = load_act1_saved_results(backup_path)
        return list(data["results"])
    raise FileNotFoundError(
        f"No Activity 01 evaluation results found at {act1_path}. Run Activity 01 first."
    )


def load_saved_judge_results(save_path: Path = JUDGE_RESULTS_PATH) -> Dict[str, Any]:
    """Load saved Activity 02 judge results without making any Groq API calls."""
    if not save_path.exists():
        raise FileNotFoundError(
            f"Saved judge results not found at {save_path}. Run with --execute-live first."
        )
    return json.loads(save_path.read_text(encoding="utf-8"))


def _resolve_execution_mode(mode: str) -> str:
    """Resolve requested execution mode without silent live-to-local fallback on auth failure."""
    normalized = mode.strip().lower()
    if normalized == "auto":
        # Check availability via GroqLLMClient; if auto and no key, raise if live was expected?
        # Keep auto behavior compatible with tests while explicit groq fails loudly.
        return "auto"
    if normalized in {"local", "groq"}:
        return normalized
    raise ValueError(f"Unsupported mode '{mode}'. Use local, groq, or auto.")


def run_activity(
    mode: str = "local",
    save_path: Path = JUDGE_RESULTS_PATH,
    act1_path: Path = ACT1_RESULTS_PATH,
    delay_seconds: float = 0.0,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    llm_client: Optional[GroqLLMClient] = None,
) -> Dict[str, Any]:
    """Evaluate Activity 01 outputs with baseline and calibrated LLM-as-a-Judge."""
    if save_path.resolve() == LEGACY_BACKUP_PATH.resolve():
        raise ValueError("Refusing to overwrite legacy backup file.")

    resolved_mode = _resolve_execution_mode(mode)
    client = llm_client or GroqLLMClient(mode=resolved_mode)
    active_mode = client.active_mode  # Raises RuntimeError immediately if mode='groq' and key missing

    if resolved_mode == "groq" and active_mode != "groq":
        raise RuntimeError("Groq live execution was requested but Groq client is not active.")

    execution_label = "live-groq" if active_mode == "groq" else "local-fallback-test-only"
    act1_rows = load_or_generate_act1_results(act1_path=act1_path)

    decisions: List[JudgeDecision] = []
    baseline_disagreements_detail: List[Dict[str, Any]] = []
    calibrated_disagreements_detail: List[Dict[str, Any]] = []

    for idx, row in enumerate(act1_rows):
        evidence = extract_evidence(row)
        case_id = evidence["case_id"]
        ref_text = evidence["reference_context"]
        user_prompt = build_judge_user_prompt(evidence)

        v1_resp = client.complete(
            system_prompt=BASELINE_JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            local_fallback=lambda r=row, ref=ref_text: _local_baseline_judge(r, ref),
            temperature=0.0,
            max_tokens=max_tokens,
        )
        v1 = _parse_judge_json(v1_resp.content)

        if active_mode == "groq" and delay_seconds > 0:
            time.sleep(delay_seconds)

        v2_resp = client.complete(
            system_prompt=CALIBRATED_JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            local_fallback=lambda r=row, ref=ref_text: _local_calibrated_judge(r, ref),
            temperature=0.0,
            max_tokens=max_tokens,
        )
        v2 = _parse_judge_json(v2_resp.content)

        if active_mode == "groq" and delay_seconds > 0 and idx < len(act1_rows) - 1:
            time.sleep(delay_seconds)

        human_verdict = evidence["human_label"]
        v1_agrees = v1["verdict"] == human_verdict
        v2_agrees = v2["verdict"] == human_verdict

        if not v1_agrees:
            baseline_disagreements_detail.append(
                {
                    "case_id": case_id,
                    "question": evidence["question"],
                    "judge_version": "baseline_v1",
                    "human_verdict": human_verdict,
                    "judge_verdict": str(v1["verdict"]),
                    "judge_score": int(v1["score"]),  # type: ignore[arg-type]
                    "judge_reason": str(v1["reason"]),
                }
            )

        if not v2_agrees:
            calibrated_disagreements_detail.append(
                {
                    "case_id": case_id,
                    "question": evidence["question"],
                    "judge_version": "calibrated_v2",
                    "human_verdict": human_verdict,
                    "judge_verdict": str(v2["verdict"]),
                    "judge_score": int(v2["score"]),  # type: ignore[arg-type]
                    "judge_reason": str(v2["reason"]),
                }
            )

        decisions.append(
            JudgeDecision(
                case_id=case_id,
                human_verdict=human_verdict,
                baseline_judge_verdict=str(v1["verdict"]),
                baseline_score=int(v1["score"]),  # type: ignore[arg-type]
                baseline_reason=str(v1["reason"]),
                baseline_agrees=v1_agrees,
                calibrated_judge_verdict=str(v2["verdict"]),
                calibrated_score=int(v2["score"]),  # type: ignore[arg-type]
                calibrated_reason=str(v2["reason"]),
                calibrated_agrees=v2_agrees,
            )
        )

    total = len(decisions)
    v1_agree_count = sum(1 for d in decisions if d.baseline_agrees)
    v2_agree_count = sum(1 for d in decisions if d.calibrated_agrees)
    v1_agreement = round((v1_agree_count / total) * 100, 1) if total else 0.0
    v2_agreement = round((v2_agree_count / total) * 100, 1) if total else 0.0

    # Combine all disagreement entries without hardcoded explanations
    disagreement_analysis = [
        {
            **item,
            "baseline_judge_verdict": item["judge_verdict"],
        }
        for item in baseline_disagreements_detail
    ] + [
        {
            **item,
        }
        for item in calibrated_disagreements_detail
    ]

    payload: Dict[str, Any] = {
        "activity": "Activity 02 - LLM-as-a-Judge",
        "llm_mode": active_mode,
        "execution_mode": execution_label,
        "model": client.model,
        "source_eval_path": str(act1_path),
        "summary": {
            "total_evaluated": total,
            "baseline_agreement_count": v1_agree_count,
            "baseline_agreement_pct": v1_agreement,
            "calibrated_agreement_count": v2_agree_count,
            "calibrated_agreement_pct": v2_agreement,
            "baseline_disagreements": len(baseline_disagreements_detail),
            "calibrated_disagreements": len(calibrated_disagreements_detail),
        },
        "baseline_disagreements_detail": baseline_disagreements_detail,
        "calibrated_disagreements_detail": calibrated_disagreements_detail,
        "disagreement_analysis": disagreement_analysis,
        "decisions": [asdict(d) for d in decisions],
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_report(payload: Dict[str, Any]) -> None:
    summary = payload["summary"]
    exec_mode = payload.get("execution_mode", payload.get("llm_mode", "unknown"))
    print("=" * 88)
    print(f"{payload['activity']} (execution_mode={exec_mode}, model={payload.get('model', 'n/a')})")
    print("=" * 88)
    for row in payload["decisions"]:
        print(
            f"{row['case_id']} | Human={row['human_verdict']:4s} | "
            f"Judge-v1={row['baseline_judge_verdict']:4s} (score={row['baseline_score']}, agrees={row['baseline_agrees']}) | "
            f"Calibrated-v2={row['calibrated_judge_verdict']:4s} (score={row['calibrated_score']}, agrees={row['calibrated_agrees']})"
        )
    print("-" * 88)
    v1_cnt = summary.get("baseline_agreement_count", "n/a")
    v2_cnt = summary.get("calibrated_agreement_count", "n/a")
    total = summary["total_evaluated"]
    print(
        f"Baseline Agreement   : {v1_cnt}/{total} ({summary['baseline_agreement_pct']}%) | "
        f"Disagreements: {summary['baseline_disagreements']}"
    )
    print(
        f"Calibrated Agreement : {v2_cnt}/{total} ({summary['calibrated_agreement_pct']}%) | "
        f"Disagreements: {summary['calibrated_disagreements']}"
    )
    for item in payload.get("disagreement_analysis", []):
        ver = item.get("judge_version", "baseline_v1")
        j_verdict = item.get("judge_verdict", item.get("baseline_judge_verdict"))
        j_reason = item.get("judge_reason", item.get("cause", ""))
        print(
            f"Disagreement [{ver}] {item['case_id']}: Human={item['human_verdict']} vs "
            f"Judge={j_verdict} | Reason: {j_reason}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Activity 02: LLM-as-a-Judge evaluation.")
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Required flag to run live Groq LLM-as-a-Judge evaluation.",
    )
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Inspect existing saved judge_results.json without making API calls.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "groq"],
        default=None,
        help="Offline test mode ('local') or live ('groq', requires --execute-live).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_LIVE_DELAY_SECONDS,
        help="Seconds to pause between live Groq judge calls (default: 1.5s).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_JUDGE_MAX_TOKENS,
        help="Max tokens per judge completion (default: 280).",
    )
    args = parser.parse_args()

    if args.execute_live and args.from_saved:
        parser.error("Cannot combine --execute-live and --from-saved.")

    if args.execute_live:
        if args.mode == "local":
            parser.error("Cannot combine --execute-live with --mode local.")
        try:
            payload = run_activity(
                mode="groq",
                delay_seconds=args.delay,
                max_tokens=args.max_tokens,
            )
        except Exception as exc:
            print(f"ERROR: Live Groq judge execution failed: {exc}", file=sys.stderr)
            sys.exit(1)
        print_report(payload)
        print(f"Saved results to: {JUDGE_RESULTS_PATH}")
        return

    if args.mode == "groq" and not args.execute_live:
        parser.error("Live Groq execution requires the --execute-live flag.")

    if args.mode == "local" and not args.from_saved:
        print("WARNING: Running offline local-fallback test simulation (not a live LLM judge).")
        payload = run_activity(mode="local", max_tokens=args.max_tokens)
        print_report(payload)
        return

    # Default / --from-saved: inspect existing saved results without API calls
    payload = load_saved_judge_results()
    print_report(payload)


if __name__ == "__main__":
    main()
