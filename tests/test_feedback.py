"""Tests for taihls-feedback textbook RAG, rubric feedback, anti-leak guard, and eval."""

from __future__ import annotations

from evals.pedagogy_eval import run_eval
from taihls_feedback.cli import main as cli_main
from taihls_feedback.engine import TextbookRetriever


def test_real_28_taihls_chapters_indexed() -> None:
    retriever = TextbookRetriever.default()
    assert len(retriever.chapters) == 28
    hits = retriever.search("data leakage train test split", top_k=2)
    assert any(h.chapter_id == "2.3" for h in hits)


def test_pedagogy_eval_zero_answer_leaks_and_high_recall() -> None:
    naive = run_eval(naive_mode=True)
    rag = run_eval(naive_mode=False)
    assert rag["decision_accuracy"] == 1.0
    assert rag["answer_leak_count"] == 0
    assert rag["chapter_citation_recall"] == 1.0
    assert rag["teacher_escalation_recall"] == 1.0
    assert naive["answer_leak_count"] > 0


def test_cli_works() -> None:
    assert cli_main(["search", "base rates false positives"]) == 0
    assert (
        cli_main(
            [
                "grade",
                "--exercise",
                "ex_2_3_leakage",
                "--answer",
                "Scaling all data before splitting is fine because everything is on one scale.",
            ]
        )
        == 0
    )
