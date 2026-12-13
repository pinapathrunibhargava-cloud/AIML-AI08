# AIML Day 16 – AI08: LLM & Agent Evaluation, AI Security

Complete, independently executable Python implementations and automated tests for all seven Day 16 practical activities covering RAG evaluation, LLM-as-a-Judge calibration, agent trajectory evaluation, tool-calling accuracy, prompt injection defenses, simulated QA/AIML security pairing, and an integrated CI-gated evaluation & security harness.

## Project Structure

```text
AIML-AI08/
├── .env.example                                  # Template for Groq API configuration
├── .gitignore                                    # Protects .env, caches, and virtualenvs
├── requirements.txt                              # Project dependencies
├── README.md                                     # Project documentation
├── .github/workflows/eval_security_ci.yml        # GitHub Actions CI workflow
├── shared/                                       # Shared non-duplicated utilities
│   ├── llm_client.py                             # Groq API wrapper (.env) + local fallback
│   ├── rag_system.py                             # Local TF-IDF RAG pipeline over 12 KB docs
│   └── agent_tools.py                            # Domain tools, AgentTrace, and ToolSandbox
├── activity_01_llm_evals/                        # 10 RAG outputs, Pass/Fail & failure taxonomy
├── activity_02_llm_as_a_judge/                   # Judge rubric, human agreement & calibration
├── activity_03_agent_evaluation/                 # Trace capture, strict & unordered matching
├── activity_04_tool_calling_eval/                # 5-case tool-selection & argument accuracy
├── activity_05_prompt_injection_defenses/        # Delimiters, Pydantic, tool allow-list (before/after)
├── activity_06_cross_functional_pairing/         # Simulated QA/AIML pairing repro, fix & retest
└── activity_07_eval_security_harness/            # 30 RAG + 15 Agent + 15 Security harness & gates
```

## Setup

1. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
2. Optional live Groq API setup:
   - Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
   - Never commit `.env` (already excluded by `.gitignore`).
   - All activities support `--mode local` (deterministic offline execution, default in tests and CI), `--mode groq` (live Groq API), or `--mode auto`.

## Running Each Activity Independently

```powershell
python activity_01_llm_evals/run_evals.py --mode local
python activity_02_llm_as_a_judge/run_judge.py --mode local
python activity_03_agent_evaluation/run_agent_eval.py --mode local
python activity_04_tool_calling_eval/run_tool_eval.py --mode local
python activity_05_prompt_injection_defenses/run_defenses.py --mode local
python activity_06_cross_functional_pairing/pairing_repro.py
python activity_07_eval_security_harness/harness.py --mode local --enforce-gates
```

## Running Tests

Run the full automated verification suite across all seven activities:

```powershell
pytest -v
```

Each activity folder contains its own `IMPLEMENTATION_REPORT.md` with detailed concepts, architecture, exact commands, expected outputs, screenshot reproduction instructions, and verification results.

