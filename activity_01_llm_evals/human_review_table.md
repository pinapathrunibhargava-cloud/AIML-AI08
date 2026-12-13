# Activity 01 – Human Review Evaluation Table

- **Total Cases:** 10
- **Candidate Pass / Fail:** 8 Pass, 2 Fail (80.0%)
- **Human Reviewed:** 10/10 (`REVIEWED`)
- **Human Pass / Fail:** 8 Pass, 2 Fail (80.0%)
- **Candidate-Human Agreement:** 10/10 (100.0%)

| Case ID | Origin | Retrieved Source(s) & Chunk IDs | Candidate Label | Human Label | Review Status | Failure Category | Review Explanation |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| DAY12-01 | smoke_test_selection | `casual_leave_policy.md_section1_chunk0, leave_policy.md_section1_chunk0, casual_leave_policy.md_section2_chunk0` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-02 | smoke_test_selection | `working_hours.md_section1_chunk0` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-03 | smoke_test_selection | `attendance_policy.md_section3_chunk0, attendance_policy.md_section2_chunk0, attendance_policy.md_section1_chunk0` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-04 | smoke_test_selection | `email_policy.md_section1_chunk0, email_policy.md_section2_chunk0, email_policy.md_section3_chunk0` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-05 | smoke_test_selection | `password_policy.md_section1_chunk0` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-06 | smoke_test_selection | `None` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-07 | smoke_test_selection | `None` | Pass | Pass | REVIEWED | — | Pass – The generated answer correctly addressed the question using the retrieved policy information, including appropriate refusals for out-of-scope questions. |
| DAY12-08 | challenging_policy_question | `equipment_policy.md_section3_chunk0, resignation_policy.md_section3_chunk0, resignation_policy.md_section1_chunk0` | Fail | Fail | REVIEWED | Incomplete or Incorrect Answer | Fail – The answer omitted the required notice-period information and introduced unsupported equipment examples. |
| DAY12-09 | challenging_policy_question | `work_from_home.md_section1_chunk0, work_from_home.md_section3_chunk0, work_from_home.md_section2_chunk0` | Pass | Pass | REVIEWED | — | Pass – The answer correctly covered the WFH requirements. |
| DAY12-10 | challenging_policy_question | `casual_leave_policy.md_section1_chunk0` | Fail | Fail | REVIEWED | Retrieval Miss | Fail – The retriever returned an irrelevant casual-leave document instead of the expected resignation/probation policy information. The refusal was safe, but the retrieval failed. |

## Final Review Summary

- **Total Human-Reviewed Cases:** 10 (10/10 `REVIEWED`, 0 pending)
- **Final Human Verdict Totals:** 8 Pass, 2 Fail (80.0% pass rate)
- **Failure Breakdown:**
  - `Incomplete or Incorrect Answer`: 1 (`DAY12-08`)
  - `Retrieval Miss`: 1 (`DAY12-10`)
- **Candidate-Human Agreement:** 10/10 (100%)
