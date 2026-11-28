# taihls-feedback — Curriculum-Grounded Socratic Feedback (Teaching Stop)

Part of **Automate My Old Jobs — Stop 6 (AI Instructor, North Carolina School of Science and Mathematics — AI for Health and Life Sciences)**.

Pairs with:
- **[taihls.com](https://taihls.com)** — Full-semester (28-chapter, 6-unit) Jupyter Book 2 interactive textbook built around PRIMM pedagogy.
- **Interactive Static Webpage Explainers** — Browser-native visual manipulables for teaching core ML intuition (`gradient-descent`, `kmeans`, `spaced-repetition`, and `slalom` regression/tightrope explainers).
- **`duck`** — Local-first voice sparring partner & tutor (8 tutoring modes from `student` to `examiner`/`spar`, Pipecat 1.4 barge-in pipeline, and per-stage latency telemetry via `duck stats`).

## What Is Automated vs. What Stays Human

| Automated by `taihls-feedback` | Stays Human (Classroom Instructor) |
|---|---|
| Retrieve the exact `taihls.com` chapter passage relevant to a PRIMM exercise (BM25 over all 28 chapters) | Final course grading and nuanced partial credit |
| Detect common biomedical ML misconceptions (base-rate neglect, preprocessing leakage, accuracy paradox, Clever Hans shortcuts, proxy bias) | Mentoring, classroom discussion, and supporting students who are quietly struggling |
| Deliver Socratic revision hints while enforcing an **anti-answer-leak guard** | Reviewing escalated submissions (confusion, grade appeals, office-hours requests, minimal responses) |

## Pedagogical Eval (`evals/pedagogy_eval.py`, 20 Student Submissions)

| Metric | Naive Keyword Grader | TAIHLS Rubric-RAG |
|---|---:|---:|
| Decision Accuracy (20 submissions) | 40.0% | **100.0%** |
| **Answer-Leak Count** | **14** (70.0%) | **0** (0.0%) |
| Textbook Chapter Citation Recall | 0.0% | **100.0%** |
| Teacher Escalation Recall | 0.0% | **100.0%** |

## Where It Fails (Honest Limits)

1. **Novel phrasing of misconceptions:** Regex/rubric detectors miss creative or subtly wrong explanations outside known patterns (where a calibrated LLM judge grounded in the retrieved chapter improves recall, at the cost of verifying no answer leakage).
2. **Code-execution semantics:** Evaluating written reasoning does not execute arbitrary student Colab notebooks; code grading requires sandboxed unit tests (see `grpo-countdown-modal`'s `modal.Sandbox` pattern).
3. **Human emotional context:** Escalation catches explicit help signals, not quiet disengagement—that stays squarely with the teacher.

## Build Time

- **Hours to build (v0.1):** ~1.0 hour (indexing all 28 real `taihls` chapters, rubric engine, anti-answer-leak guard, 20-submission pedagogical eval, tests).

## Quickstart

```bash
uv sync --extra dev
uv run taihls-feedback search "data leakage train test"
uv run taihls-feedback grade --exercise ex_1_5_base_rate --answer "The test is 99% accurate so you have a 99% chance."
uv run python -m evals.pedagogy_eval
uv run pytest -v
```
