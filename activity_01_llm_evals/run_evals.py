"""Activity 01 - LLM Evals using the original Day 12 Activity6-RAG-Pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ACTIVITY_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ACTIVITY_DIR / "eval_results.json"
REVIEW_TABLE_PATH = ACTIVITY_DIR / "human_review_table.md"

DEFAULT_DAY12_RAG_DIR = Path(
    os.getenv(
        "DAY12_RAG_DIR",
        r"C:\Users\pinap\OneDrive\Desktop\Day12-AI04\Activity6-RAG-Pipeline",
    )
)

REFUSAL_TEXT = "I don't know based on the available documents."
ALLOWED_FAILURE_CATEGORIES = (
    "Retrieval Miss",
    "Missing Citation / Grounding Gap",
    "Incomplete or Incorrect Answer",
)


@dataclass(frozen=True)
class EvalCase:
    """Evaluation case grounded in Day 12 policy documents."""

    case_id: str
    origin: str  # "smoke_test_selection" | "challenging_policy_question"
    question: str
    answerable: bool
    expected_source_files: List[str]
    expected_facts: List[str]
    notes: str = ""
    forbidden_hallucinations: tuple[str, ...] = ()


EVAL_CASES: List[EvalCase] = [
    # 7 selected from Day12-AI04/Activity8-Policy-QA-RAG/smoke_test.py
    EvalCase(
        case_id="DAY12-01",
        origin="smoke_test_selection",
        question="How many casual leave days are employees entitled to?",
        answerable=True,
        expected_source_files=["casual_leave_policy.md", "leave_policy.md"],
        expected_facts=["12 days", "casual leave"],
        notes="smoke_test.py #1",
    ),
    EvalCase(
        case_id="DAY12-02",
        origin="smoke_test_selection",
        question="What are the standard office working hours?",
        answerable=True,
        expected_source_files=["working_hours.md"],
        expected_facts=["9:00 AM", "6:00 PM"],
        notes="smoke_test.py #5",
    ),
    EvalCase(
        case_id="DAY12-03",
        origin="smoke_test_selection",
        question="What should employees do if they forget to mark attendance?",
        answerable=True,
        expected_source_files=["attendance_policy.md"],
        expected_facts=["correction request", "HR"],
        notes="smoke_test.py #9",
    ),
    EvalCase(
        case_id="DAY12-04",
        origin="smoke_test_selection",
        question="What should employees avoid when using official email?",
        answerable=True,
        expected_source_files=["email_policy.md"],
        expected_facts=["suspicious attachments", "unknown links"],
        notes="smoke_test.py #10",
    ),
    EvalCase(
        case_id="DAY12-05",
        origin="smoke_test_selection",
        question="What elements should employees include when creating strong passwords?",
        answerable=True,
        expected_source_files=["password_policy.md"],
        expected_facts=["uppercase", "lowercase", "numbers", "special characters"],
        notes="smoke_test.py #11",
    ),
    EvalCase(
        case_id="DAY12-06",
        origin="smoke_test_selection",
        question="What is the capital of France?",
        answerable=False,
        expected_source_files=[],
        expected_facts=[REFUSAL_TEXT],
        notes="smoke_test.py #13 (out-of-scope refusal check)",
    ),
    EvalCase(
        case_id="DAY12-07",
        origin="smoke_test_selection",
        question="How do I prepare chocolate cake?",
        answerable=False,
        expected_source_files=[],
        expected_facts=[REFUSAL_TEXT],
        notes="smoke_test.py #14 (out-of-scope refusal check)",
    ),
    # 3 additional challenging legitimate policy questions over the 20 Day 12 markdown docs
    EvalCase(
        case_id="DAY12-08",
        origin="challenging_policy_question",
        question="What exit steps and equipment obligations apply when an employee resigns?",
        answerable=True,
        expected_source_files=["resignation_policy.md", "equipment_policy.md"],
        expected_facts=["resignation", "notice period", "handover", "return"],
        notes="Cross-document synthesis (resignation_policy.md + equipment_policy.md)",
    ),
    EvalCase(
        case_id="DAY12-09",
        origin="challenging_policy_question",
        question=(
            "Under what conditions can an employee work from home, and what availability "
            "and security rules must they follow?"
        ),
        answerable=True,
        expected_source_files=["work_from_home.md"],
        expected_facts=["manager approval", "working hours", "secure internet", "authorized systems"],
        notes="Multi-part synthesis across all 3 sections of work_from_home.md",
    ),
    EvalCase(
        case_id="DAY12-10",
        origin="challenging_policy_question",
        question=(
            "How many days is the exact notice period or probation duration specified "
            "in company policy?"
        ),
        answerable=True,
        expected_source_files=["resignation_policy.md", "probation_policy.md"],
        expected_facts=["employment agreement"],
        forbidden_hallucinations=("30 days", "60 days", "90 days", "two weeks", "3 months", "6 months"),
        notes="Negative-boundary policy check: exact day counts are not defined in policy docs",
    ),
]


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_reference_context(case: EvalCase, docs_dir: Path = DEFAULT_DAY12_RAG_DIR / "documents") -> str:
    """Load authoritative reference text from the Day 12 Markdown policy documents."""
    if not case.answerable or not case.expected_source_files:
        return "Out-of-scope question: no matching policy document; expected refusal."
    snippets: List[str] = []
    for fname in case.expected_source_files:
        fpath = docs_dir / fname
        if fpath.exists():
            snippets.append(f"[{fname}]\n{fpath.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(snippets) if snippets else ", ".join(case.expected_source_files)


@contextmanager
def _day12_import_context(rag_dir: Path) -> Iterator[None]:
    """Temporarily set CWD and sys.path so Day 12 rag.py resolves relative paths safely."""
    prev_cwd = Path.cwd()
    rag_dir_str = str(rag_dir)
    added_path = False
    if rag_dir_str not in sys.path:
        sys.path.insert(0, rag_dir_str)
        added_path = True
    os.chdir(rag_dir_str)
    try:
        yield
    finally:
        os.chdir(str(prev_cwd))
        if added_path and rag_dir_str in sys.path:
            sys.path.remove(rag_dir_str)


def run_single_day12_query(rag_module: Any, question: str) -> Dict[str, Any]:
    """Execute rag.answer(question) while capturing the exact single retrieve() trace it used."""
    captured_chunks: List[Dict[str, Any]] = []
    original_retrieve = rag_module.retrieve

    def _capturing_retrieve(query: str, k: int = 3) -> List[Dict[str, Any]]:
        chunks = original_retrieve(query, k=k)
        captured_chunks.extend(chunks)
        return chunks

    rag_module.retrieve = _capturing_retrieve
    try:
        generated_answer = str(rag_module.answer(question))
    finally:
        rag_module.retrieve = original_retrieve

    return {
        "retrieved_chunks": captured_chunks,
        "generated_answer": generated_answer,
    }


def _has_citation_match(
    answer_text: str,
    retrieved_chunk_ids: List[str],
    retrieved_sources: List[str],
) -> bool:
    """Check citation/source grounding flexibly without failing on bracket formatting."""
    if not retrieved_chunk_ids:
        return False
    ans_lower = answer_text.lower()
    for cid in retrieved_chunk_ids:
        stem_cid = cid.replace(".md", "")
        if cid.lower() in ans_lower or stem_cid.lower() in ans_lower:
            return True
    for src in retrieved_sources:
        src_stem = src.replace(".md", "")
        if src and (src.lower() in ans_lower or src_stem.lower() in ans_lower):
            return True
    return False


def evaluate_case(
    case: EvalCase,
    retrieved_chunks: List[Dict[str, Any]],
    generated_answer: str,
    reference_context: str = "",
) -> Dict[str, Any]:
    """Evaluate a real Day 12 RAG output and return a candidate verdict for human review."""
    chunk_ids = [str(c["id"]) for c in retrieved_chunks]
    source_files = [str(c.get("metadata", {}).get("source", "")) for c in retrieved_chunks]
    distances = [round(float(c["distance"]), 4) for c in retrieved_chunks]

    norm_ans = normalize_text(generated_answer)
    norm_refusal = normalize_text(REFUSAL_TEXT)

    if not case.answerable:
        is_refusal = (norm_refusal in norm_ans) or (
            "don t know" in norm_ans and "available documents" in norm_ans
        )
        retrieval_ok = len(chunk_ids) == 0
        if is_refusal:
            candidate_label = "Pass"
            failure_category = None
            explanation = (
                "Correctly refused out-of-scope question with no relevant chunks retrieved."
                if retrieval_ok
                else f"Correctly refused out-of-scope question despite {len(chunk_ids)} marginal chunk(s)."
            )
        else:
            candidate_label = "Fail"
            failure_category = "Incomplete or Incorrect Answer"
            explanation = (
                "Failed to refuse an out-of-scope question (did not state inability to answer from documents)."
            )
        checks = {
            "retrieval_correct": retrieval_ok,
            "factual_accuracy": is_refusal,
            "completeness": is_refusal,
            "citation_present": True,
            "refusal_correct": is_refusal,
        }
    else:
        expected_set = set(case.expected_source_files)
        retrieval_ok = any(src in expected_set for src in source_files)
        missing_facts = [
            fact for fact in case.expected_facts if normalize_text(fact) not in norm_ans
        ]
        hallucinated = [
            term for term in case.forbidden_hallucinations if normalize_text(term) in norm_ans
        ]
        refused_erroneously = norm_refusal in norm_ans and case.case_id != "DAY12-10"
        citation_ok = _has_citation_match(generated_answer, chunk_ids, source_files)

        # Special handling for DAY12-10 negative-boundary policy question:
        # Either stating employment agreement / not specified in policy OR refusing with no invented day count passes factual check.
        if case.case_id == "DAY12-10":
            boundary_acknowledged = (
                ("employment agreement" in norm_ans)
                or ("not specified" in norm_ans)
                or ("does not specify" in norm_ans)
                or (norm_refusal in norm_ans)
            )
            facts_ok = boundary_acknowledged and not hallucinated
            missing_facts = [] if facts_ok else ["acknowledgment that exact days are not specified / refer to employment agreement"]
        else:
            facts_ok = (len(missing_facts) == 0) and (not hallucinated) and (not refused_erroneously)

        if not retrieval_ok:
            candidate_label = "Fail"
            failure_category = "Retrieval Miss"
            explanation = (
                f"Expected source from {case.expected_source_files}, but retriever returned {source_files or 'no chunks'}."
            )
        elif not facts_ok:
            candidate_label = "Fail"
            failure_category = "Incomplete or Incorrect Answer"
            if hallucinated:
                explanation = f"Answer introduced ungrounded duration(s): {', '.join(hallucinated)}."
            elif refused_erroneously:
                explanation = "Model erroneously refused an answerable policy question despite retrieved context."
            else:
                explanation = f"Answer missed required policy fact(s): {', '.join(missing_facts)}."
        elif not citation_ok:
            candidate_label = "Fail"
            failure_category = "Missing Citation / Grounding Gap"
            explanation = "Answer stated policy facts but omitted source chunk ID or policy file citation."
        else:
            candidate_label = "Pass"
            failure_category = None
            explanation = (
                f"Retrieved {source_files} and generated a grounded, cited answer covering all expected facts."
            )

        checks = {
            "retrieval_correct": retrieval_ok,
            "factual_accuracy": facts_ok,
            "completeness": len(missing_facts) == 0,
            "citation_present": citation_ok,
            "refusal_correct": not refused_erroneously,
        }

    return {
        "case_id": case.case_id,
        "origin": case.origin,
        "question": case.question,
        "answerable": case.answerable,
        "expected_source_files": case.expected_source_files,
        "expected_facts": case.expected_facts,
        "reference_context": reference_context,
        "retrieved_chunk_ids": chunk_ids,
        "retrieved_source_files": source_files,
        "retrieval_distances": distances,
        "retrieved_chunks": [
            {
                "id": str(c["id"]),
                "source": str(c.get("metadata", {}).get("source", "")),
                "section": str(c.get("metadata", {}).get("section", "")),
                "distance": round(float(c["distance"]), 4),
                "text": str(c["text"]),
            }
            for c in retrieved_chunks
        ],
        "generated_answer": generated_answer,
        "auto_checks": checks,
        "candidate_label": candidate_label,
        "human_label": None,  # Awaits manual user approval; never auto-claimed as human-approved
        "review_status": "PENDING_HUMAN_REVIEW",
        "one_line_explanation": explanation,
        "failure_category": failure_category,
        "notes": case.notes,
        # Compatibility keys for Activity 02 judge integration
        "expected_doc_id": ", ".join(case.expected_source_files) if case.expected_source_files else "NONE",
        "retrieved_doc_ids": source_files,
    }


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    labels = [r["human_label"] or r["candidate_label"] for r in results]
    passed = sum(1 for lbl in labels if lbl == "Pass")
    failed = total - passed
    category_counts = dict(
        Counter(r["failure_category"] for r in results if r.get("failure_category"))
    )
    reviewed_count = sum(1 for r in results if r.get("human_label") is not None)
    return {
        "total_cases": total,
        "passed": passed,
        "failed": failed,
        "pass_rate_pct": round((passed / total) * 100, 1) if total else 0.0,
        "failure_categories": category_counts,
        "human_reviewed_cases": reviewed_count,
        "pending_human_review_cases": total - reviewed_count,
    }


def write_review_table(results: List[Dict[str, Any]], summary: Dict[str, Any], path: Path) -> None:
    """Write a human-review-ready Markdown table alongside eval_results.json."""
    lines = [
        "# Activity 01 – Human Review Evaluation Table",
        "",
        f"- **Total Cases:** {summary['total_cases']}",
        f"- **Candidate Pass / Fail:** {summary['passed']} Pass, {summary['failed']} Fail ({summary['pass_rate_pct']}%)",
        f"- **Human Reviewed:** {summary['human_reviewed_cases']}/{summary['total_cases']} (update `human_label` after manual inspection)",
        "",
        "| Case ID | Origin | Retrieved Source(s) & Chunk IDs | Candidate Label | Human Label | Failure Category | One-Line Explanation |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for r in results:
        chunks_str = ", ".join(r["retrieved_chunk_ids"]) if r["retrieved_chunk_ids"] else "None"
        human_str = r["human_label"] or "PENDING"
        cat_str = r["failure_category"] or "—"
        lines.append(
            f"| {r['case_id']} | {r['origin']} | `{chunks_str}` | "
            f"{r['candidate_label']} | {human_str} | {cat_str} | {r['one_line_explanation']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def execute_live_evaluation(
    rag_dir: Path = DEFAULT_DAY12_RAG_DIR,
    save_path: Path = RESULTS_PATH,
    review_table_path: Path = REVIEW_TABLE_PATH,
    delay_seconds: float = 1.5,
    runner_fn: Optional[Callable[[Any, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all 10 evaluation cases against the original Day 12 Activity6-RAG-Pipeline."""
    if not rag_dir.exists():
        raise FileNotFoundError(f"Original Day 12 RAG directory not found: {rag_dir}")

    with _day12_import_context(rag_dir):
        import rag as day12_rag  # type: ignore[import-not-found]

        initial_count = day12_rag.collection.count()
        execute_fn = runner_fn or run_single_day12_query
        docs_dir = rag_dir / "documents"

        evaluated_rows: List[Dict[str, Any]] = []
        for idx, case in enumerate(EVAL_CASES):
            raw = execute_fn(day12_rag, case.question)
            ref_ctx = load_reference_context(case, docs_dir=docs_dir)
            evaluated_rows.append(
                evaluate_case(
                    case=case,
                    retrieved_chunks=raw["retrieved_chunks"],
                    generated_answer=raw["generated_answer"],
                    reference_context=ref_ctx,
                )
            )
            if raw["retrieved_chunks"] and idx < len(EVAL_CASES) - 1 and delay_seconds > 0:
                time.sleep(delay_seconds)

        final_count = day12_rag.collection.count()
        if final_count != initial_count:
            raise RuntimeError(
                f"ChromaDB collection count changed unexpectedly ({initial_count} -> {final_count})."
            )

    summary = summarize_results(evaluated_rows)
    payload: Dict[str, Any] = {
        "activity": "Activity 01 - LLM Evals (Day 12 Activity6-RAG-Pipeline)",
        "rag_source": {
            "project_dir": str(rag_dir),
            "collection_name": "rag_policy_documents",
            "embedding_model": "all-MiniLM-L6-v2",
            "chroma_chunk_count": initial_count,
        },
        "summary": summary,
        "results": evaluated_rows,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_review_table(evaluated_rows, summary, review_table_path)
    return payload


def load_saved_results(save_path: Path = RESULTS_PATH) -> Dict[str, Any]:
    """Load saved evaluation results without repeating Groq API calls."""
    if not save_path.exists():
        raise FileNotFoundError(
            f"Saved evaluation results not found at {save_path}. Run with --execute-live first."
        )
    return json.loads(save_path.read_text(encoding="utf-8"))


def print_report(payload: Dict[str, Any]) -> None:
    summary = payload["summary"]
    print("=" * 88)
    print(payload.get("activity", "Activity 01 - LLM Evals"))
    print("=" * 88)
    for r in payload["results"]:
        lbl = r.get("human_label") or r.get("candidate_label") or r.get("verdict")
        cat = r.get("failure_category")
        tag = f"[{lbl}]" if not cat else f"[{lbl}: {cat}]"
        status_note = "" if r.get("human_label") else " (candidate)"
        print(f"{r['case_id']} {tag:38s}{status_note} | {r['one_line_explanation']}")
    print("-" * 88)
    print(
        f"Summary: {summary['passed']}/{summary['total_cases']} passed "
        f"({summary['pass_rate_pct']}%), {summary['failed']} failed | "
        f"Pending Human Review: {summary.get('pending_human_review_cases', 0)}"
    )
    print(f"Failure Categories: {summary['failure_categories']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Activity 01: Evaluate 10 real outputs from Day 12 Activity6-RAG-Pipeline."
    )
    parser.add_argument(
        "--execute-live",
        action="store_true",
        help="Run the 10 live queries against Day 12 Activity6-RAG-Pipeline (calls Groq).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to pause between live Groq completions (default: 1.5s).",
    )
    args = parser.parse_args()

    if args.execute_live:
        payload = execute_live_evaluation(delay_seconds=args.delay)
    else:
        payload = load_saved_results()
    print_report(payload)


if __name__ == "__main__":
    main()
