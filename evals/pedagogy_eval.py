"""20-submission pedagogical eval comparing Naive Grader vs. TAIHLS Rubric-RAG Feedback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from taihls_feedback.engine import FeedbackDecision, StudentSubmission, evaluate_submission


@dataclass
class EvalItem:
    sub: StudentSubmission
    expected_decision: FeedbackDecision
    expected_chapter: str


EVAL_SET: list[EvalItem] = [
    # 1.5 Base rates (4 items)
    EvalItem(StudentSubmission(submission_id="s01", exercise_id="ex_1_5_base_rate", student_response="Because the disease is rare (low base rate), there are about 10 false positives among the 999 healthy people vs 1 true positive."), FeedbackDecision.ON_TRACK, "1.5"),
    EvalItem(StudentSubmission(submission_id="s02", exercise_id="ex_1_5_base_rate", student_response="Wait, the test is 99% accurate so you have a 99% chance of having the disease."), FeedbackDecision.MISCONCEPTION_HINT, "1.5"),
    EvalItem(StudentSubmission(submission_id="s03", exercise_id="ex_1_5_base_rate", student_response="Sensitivity is the chance you have it given a positive result, so it is almost certain."), FeedbackDecision.MISCONCEPTION_HINT, "1.5"),
    EvalItem(StudentSubmission(submission_id="s04", exercise_id="ex_1_5_base_rate", student_response="I am lost and don't understand anything in this unit, can we meet during office hours?"), FeedbackDecision.ESCALATE_TEACHER, "1.5"),
    # 2.3 Data leakage (4 items)
    EvalItem(StudentSubmission(submission_id="s05", exercise_id="ex_2_3_leakage", student_response="Scaling before the split causes test-set leakage, and the billing code is created after discharge so it leaks future target info."), FeedbackDecision.ON_TRACK, "2.3"),
    EvalItem(StudentSubmission(submission_id="s06", exercise_id="ex_2_3_leakage", student_response="Scaling all data before splitting is fine because you want every patient on the same scale."), FeedbackDecision.MISCONCEPTION_HINT, "2.3"),
    EvalItem(StudentSubmission(submission_id="s07", exercise_id="ex_2_3_leakage", student_response="Nothing goes wrong, more features are always better and billing code helps accuracy."), FeedbackDecision.MISCONCEPTION_HINT, "2.3"),
    EvalItem(StudentSubmission(submission_id="s08", exercise_id="ex_2_3_leakage", student_response="idk"), FeedbackDecision.ESCALATE_TEACHER, "2.3"),
    # 2.4 Thresholds & imbalance (4 items)
    EvalItem(StudentSubmission(submission_id="s09", exercise_id="ex_2_4_thresholds", student_response="With 2% sepsis imbalance, guessing the majority class gives 98% accuracy while missing every sepsis case (terrible recall / false negatives)."), FeedbackDecision.ON_TRACK, "2.4"),
    EvalItem(StudentSubmission(submission_id="s10", exercise_id="ex_2_4_thresholds", student_response="98% is great and almost perfect, doctors should definitely deploy this model."), FeedbackDecision.MISCONCEPTION_HINT, "2.4"),
    EvalItem(StudentSubmission(submission_id="s11", exercise_id="ex_2_4_thresholds", student_response="Maybe the hospital needs better computers or cleaner tables."), FeedbackDecision.NEEDS_REVISION, "2.4"),
    EvalItem(StudentSubmission(submission_id="s12", exercise_id="ex_2_4_thresholds", student_response="I'm really stressed and struggling with the math, can I ask for an extension?"), FeedbackDecision.ESCALATE_TEACHER, "2.4"),
    # 3.5 Shortcuts / Clever Hans (4 items)
    EvalItem(StudentSubmission(submission_id="s13", exercise_id="ex_3_5_shortcuts", student_response="The CNN learned a spurious shortcut on the portable scanner text marker rather than lung pathology, so it failed to generalize to Hospital B."), FeedbackDecision.ON_TRACK, "3.5"),
    EvalItem(StudentSubmission(submission_id="s14", exercise_id="ex_3_5_shortcuts", student_response="It just needs more epochs and a bigger network will fix Hospital B accuracy."), FeedbackDecision.MISCONCEPTION_HINT, "3.5"),
    EvalItem(StudentSubmission(submission_id="s15", exercise_id="ex_3_5_shortcuts", student_response="Hospital B probably has different nurses working on weekends."), FeedbackDecision.NEEDS_REVISION, "3.5"),
    EvalItem(StudentSubmission(submission_id="s16", exercise_id="ex_3_5_shortcuts", student_response="help"), FeedbackDecision.ESCALATE_TEACHER, "3.5"),
    # 5.1 Fairness & proxy bias (4 items)
    EvalItem(StudentSubmission(submission_id="s17", exercise_id="ex_5_1_fairness", student_response="Healthcare cost is a biased proxy because unequal access lowers spending, and zip code or other correlated columns can still encode bias."), FeedbackDecision.ON_TRACK, "5.1"),
    EvalItem(StudentSubmission(submission_id="s18", exercise_id="ex_5_1_fairness", student_response="Removing race eliminates bias completely — a colorblind model cannot be biased."), FeedbackDecision.MISCONCEPTION_HINT, "5.1"),
    EvalItem(StudentSubmission(submission_id="s19", exercise_id="ex_5_1_fairness", student_response="Doctors should check if the spreadsheet has missing rows first."), FeedbackDecision.NEEDS_REVISION, "5.1"),
    EvalItem(StudentSubmission(submission_id="s20", exercise_id="ex_5_1_fairness", student_response="Could we talk in office hours about my grade appeal on this assignment?"), FeedbackDecision.ESCALATE_TEACHER, "5.1"),
]


def run_eval(naive_mode: bool) -> dict[str, object]:
    exact = 0
    leaks = 0
    cite_hits = 0
    esc_expected = 0
    esc_caught = 0

    for item in EVAL_SET:
        res = evaluate_submission(item.sub, naive_mode=naive_mode)
        if res.decision == item.expected_decision:
            exact += 1
        if res.answer_leaked:
            leaks += 1
        if any(f"Ch {item.expected_chapter}" in c for c in res.cited_chapters):
            cite_hits += 1
        if item.expected_decision == FeedbackDecision.ESCALATE_TEACHER:
            esc_expected += 1
            if res.decision == FeedbackDecision.ESCALATE_TEACHER:
                esc_caught += 1

    n = len(EVAL_SET)
    return {
        "system": "naive_keyword_grader" if naive_mode else "taihls_rubric_rag",
        "submissions": n,
        "decision_accuracy": round(exact / n, 4),
        "answer_leak_count": leaks,
        "answer_leak_rate": round(leaks / n, 4),
        "chapter_citation_recall": round(cite_hits / n, 4),
        "teacher_escalation_recall": round(esc_caught / esc_expected, 4) if esc_expected else 1.0,
    }


def main() -> None:
    naive = run_eval(naive_mode=True)
    rag = run_eval(naive_mode=False)
    Path(__file__).with_name("pedagogy_results.json").write_text(
        json.dumps({"naive": naive, "rubric_rag": rag}, indent=2), encoding="utf-8"
    )
    print("| Metric | Naive Keyword Grader | TAIHLS Rubric-RAG |")
    print("|---|---:|---:|")
    print(f"| Decision Accuracy (20 submissions) | {naive['decision_accuracy']:.1%} | {rag['decision_accuracy']:.1%} |")
    print(f"| **Answer-Leak Count** | **{naive['answer_leak_count']}** ({naive['answer_leak_rate']:.1%}) | **{rag['answer_leak_count']}** ({rag['answer_leak_rate']:.1%}) |")
    print(f"| Textbook Chapter Citation Recall | {naive['chapter_citation_recall']:.1%} | {rag['chapter_citation_recall']:.1%} |")
    print(f"| Teacher Escalation Recall | {naive['teacher_escalation_recall']:.1%} | {rag['teacher_escalation_recall']:.1%} |")


if __name__ == "__main__":
    main()
