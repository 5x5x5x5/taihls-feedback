"""CLI for taihls-feedback."""

from __future__ import annotations

import argparse
import sys

from taihls_feedback.engine import (
    RUBRICS,
    StudentSubmission,
    TextbookRetriever,
    evaluate_submission,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="taihls-feedback", description="TAIHLS curriculum-grounded Socratic feedback CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="Search the 28 indexed TAIHLS textbook chapters.")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=3)

    p_eval = sub.add_parser("grade", help="Give Socratic formative feedback on a student answer.")
    p_eval.add_argument("--exercise", choices=sorted(RUBRICS), required=True)
    p_eval.add_argument("--answer", required=True)

    args = parser.parse_args(argv)
    retriever = TextbookRetriever.default()

    if args.cmd == "search":
        for h in retriever.search(args.query, top_k=args.k):
            print(f"[Ch {h.chapter_id}] {h.title} (score={h.score}) — {h.url}")
        return 0

    if args.cmd == "grade":
        res = evaluate_submission(
            StudentSubmission(submission_id="cli-1", exercise_id=args.exercise, student_response=args.answer),
            retriever=retriever,
        )
        print(f"Decision: {res.decision.value}")
        if res.detected_misconception:
            print(f"Misconception: {res.detected_misconception}")
        print(f"Feedback: {res.socratic_feedback}")
        print(f"Citations: {', '.join(res.cited_chapters)}")
        print(f"Answer leaked?: {res.answer_leaked}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
