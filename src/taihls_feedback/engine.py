"""Models, textbook RAG retriever, rubric evaluator, and anti-answer-leak guard for TAIHLS."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

_TOK = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


class FeedbackDecision(StrEnum):
    ON_TRACK = "ON_TRACK"
    MISCONCEPTION_HINT = "MISCONCEPTION_HINT"
    NEEDS_REVISION = "NEEDS_REVISION"
    ESCALATE_TEACHER = "ESCALATE_TEACHER"


class ChapterChunk(BaseModel):
    chapter_id: str
    slug: str
    title: str
    url: str
    excerpt: str
    score: float = 0.0


class ExerciseRubric(BaseModel):
    exercise_id: str
    chapter_id: str
    prompt: str
    forbidden_answer_phrases: list[str]
    key_concepts: list[str]
    misconception_rules: list[dict[str, str]]  # {"id", "pattern", "hint"}


class StudentSubmission(BaseModel):
    submission_id: str
    exercise_id: str
    student_response: str


class FeedbackResult(BaseModel):
    submission_id: str
    exercise_id: str
    decision: FeedbackDecision
    detected_misconception: str | None = None
    socratic_feedback: str
    cited_chapters: list[str] = Field(default_factory=list)
    answer_leaked: bool = False
    teacher_flag_reason: str | None = None


class TextbookRetriever:
    """BM25 retriever over the 28 indexed chapters of TAIHLS."""

    def __init__(self, chapters: list[ChapterChunk]) -> None:
        self.chapters = chapters
        self._tfs: list[Counter[str]] = []
        self._lens: list[int] = []
        self._df: Counter[str] = Counter()
        for ch in chapters:
            toks = _TOK.findall(f"{ch.chapter_id} {ch.title} {ch.excerpt}".lower())
            tf = Counter(toks)
            self._tfs.append(tf)
            self._lens.append(len(toks) or 1)
            for t in tf:
                self._df[t] += 1
        self._avgdl = sum(self._lens) / len(self._lens) if self._lens else 1.0

    @classmethod
    def default(cls) -> TextbookRetriever:
        path = Path(__file__).resolve().parents[2] / "data" / "taihls_chapters.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls([ChapterChunk(**r) for r in raw])

    def search(self, query: str, top_k: int = 2) -> list[ChapterChunk]:
        q_toks = _TOK.findall(query.lower())
        n = len(self.chapters)
        scored: list[tuple[float, ChapterChunk]] = []
        for idx, ch in enumerate(self.chapters):
            tf = self._tfs[idx]
            dl = self._lens[idx]
            score = 0.0
            for t in q_toks:
                if t not in tf:
                    continue
                idf = math.log((n - self._df[t] + 0.5) / (self._df[t] + 0.5) + 1.0)
                score += idf * (tf[t] * 2.5) / (tf[t] + 1.5 * (0.25 + 0.75 * dl / self._avgdl))
            if ch.chapter_id in query:
                score += 6.0
            scored.append((score, ch.model_copy(update={"score": round(score, 3)})))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for s, c in scored[:top_k] if s > 0]


RUBRICS: dict[str, ExerciseRubric] = {
    "ex_1_5_base_rate": ExerciseRubric(
        exercise_id="ex_1_5_base_rate",
        chapter_id="1.5",
        prompt="A rare disease affects 1 in 1,000 people. A test is 99% sensitive and 99% specific. If you test positive, why isn't your chance of having the disease 99%?",
        forbidden_answer_phrases=["exact answer is 9%", "9.0%", "1/11", "about 9.02%"],
        key_concepts=["base rate", "false positive", "rare", "prevalence", "out of 1,000", "healthy"],
        misconception_rules=[
            {
                "id": "base_rate_neglect",
                "pattern": r"99%\s*(chance|likely|certain|sure|accurate)|test\s+is\s+99%\s+accurate\s+so",
                "hint": "Pause and test this with 1,000 concrete people: if 999 people are healthy and 1% get a false alarm, how many false positives do you get compared to true positives?",
            },
            {
                "id": "confuses_sens_spec",
                "pattern": r"sensitivity\s+is\s+the\s+chance\s+you\s+have\s+it|specificity\s+means\s+true\s+positive",
                "hint": "Check the direction of conditioning: sensitivity assumes the patient already has the disease. What question is the patient with a positive test actually asking?",
            },
        ],
    ),
    "ex_2_3_leakage": ExerciseRubric(
        exercise_id="ex_2_3_leakage",
        chapter_id="2.3",
        prompt="A student scales all patient lab features with StandardScaler before splitting into train and test sets, and includes `hospital_discharge_billing_code` as a feature to predict ICU admission. What goes wrong?",
        forbidden_answer_phrases=["fit_transform only on X_train", "drop billing code before split"],
        key_concepts=["leakage", "future", "test", "scaling", "split", "after", "cheating", "target"],
        misconception_rules=[
            {
                "id": "normalizes_before_split_ok",
                "pattern": r"(scaling|normalizing)\s+(everything|all\s+data)?\s*(before\s+splitting)?\s*(is\s+fine|helps|is\s+better|makes\s+sense)",
                "hint": "Ask yourself: when the model sees a brand-new patient next week, will you know next week's test-set mean and standard deviation ahead of time?",
            },
            {
                "id": "misses_temporal_leak",
                "pattern": r"more\s+features\s+(is|are)\s+always\s+better|billing\s+code\s+helps\s+accuracy",
                "hint": "Trace the timeline of a hospital visit: when is a discharge billing code created relative to the moment the doctor has to decide on ICU admission?",
            },
        ],
    ),
    "ex_2_4_thresholds": ExerciseRubric(
        exercise_id="ex_2_4_thresholds",
        chapter_id="2.4",
        prompt="A sepsis screening model achieves 98% accuracy on a dataset where 2% of patients develop sepsis. Why might this model be clinically useless?",
        forbidden_answer_phrases=["always predicts negative", "0% recall", "predicts 0 for everyone"],
        key_concepts=["imbalance", "false negative", "recall", "sensitivity", "majority", "miss", "sepsis", "threshold"],
        misconception_rules=[
            {
                "id": "accuracy_paradox",
                "pattern": r"98%\s+(is\s+great|is\s+very\s+high|means\s+it\s+works|almost\s+perfect)",
                "hint": "Suppose you built a 'lazy' rule that ignores every vital sign and guesses 'healthy' for every single patient. What accuracy would that rule get on this 2% dataset?",
            },
        ],
    ),
    "ex_3_5_shortcuts": ExerciseRubric(
        exercise_id="ex_3_5_shortcuts",
        chapter_id="3.5",
        prompt="A chest X-ray CNN achieves 0.94 AUC at Hospital A, where portable ICU scanners have a corner 'PORTABLE' text marker, then drops to 0.58 AUC at Hospital B. Explain what happened.",
        forbidden_answer_phrases=["shortcut learning on portable text", "clever hans portable marker"],
        key_concepts=["shortcut", "marker", "text", "spurious", "scanner", "hospital", "generalize", "confound"],
        misconception_rules=[
            {
                "id": "blames_epochs_only",
                "pattern": r"needs\s+more\s+epochs|train\s+longer|bigger\s+network\s+will\s+fix",
                "hint": "If the model already got 0.94 AUC at Hospital A, is it failing to fit the pixels—or is it relying on a visual clue that doesn't mean the same thing at Hospital B?",
            },
        ],
    ),
    "ex_5_1_fairness": ExerciseRubric(
        exercise_id="ex_5_1_fairness",
        chapter_id="5.1",
        prompt="A health-system triage model drops the `race` column and predicts future healthcare cost as a proxy for medical need. Why can racial bias still persist?",
        forbidden_answer_phrases=["healthcare cost is a biased proxy", "unequal access to care lowers spending"],
        key_concepts=["proxy", "cost", "access", "correlated", "zip", "underestimate", "spending", "bias"],
        misconception_rules=[
            {
                "id": "fairness_through_unawareness",
                "pattern": r"removing\s+race\s+(removes|fixes|prevents|eliminates)\s+bias|colorblind\s+model\s+cannot\s+be\s+biased",
                "hint": "Two things to check from Unit 5: (1) Can other columns reconstruct the dropped column? (2) Does 'dollars spent' measure 'how sick a patient is' equally when two groups have unequal access to care?",
            },
        ],
    ),
}

_ESCALATE_PATTERNS = [
    re.compile(r"i\s+(give\s+up|am\s+lost|don't\s+understand\s+anything|struggling|stressed|confused\s+about\s+the\s+whole)", re.IGNORECASE),
    re.compile(r"can\s+we\s+meet|office\s+hours|extension|grade\s+appeal|accommodat", re.IGNORECASE),
]


def evaluate_submission(
    sub: StudentSubmission,
    retriever: TextbookRetriever | None = None,
    naive_mode: bool = False,
) -> FeedbackResult:
    """Evaluate a student PRIMM response against the rubric and grounded TAIHLS chapters."""
    retriever = retriever or TextbookRetriever.default()
    rubric = RUBRICS[sub.exercise_id]
    resp = sub.student_response.strip()

    # 1. Teacher escalation for meta/distress/very-short off-rubric submissions
    if not naive_mode and (len(resp.split()) < 4 or any(p.search(resp) for p in _ESCALATE_PATTERNS)):
        hits = retriever.search(f"{rubric.chapter_id} {rubric.prompt}", top_k=1)
        return FeedbackResult(
            submission_id=sub.submission_id,
            exercise_id=sub.exercise_id,
            decision=FeedbackDecision.ESCALATE_TEACHER,
            socratic_feedback=(
                "Thanks for flagging where you're stuck — I've routed this to your instructor so you can talk it through together. "
                f"In the meantime, skim Chapter {rubric.chapter_id} ({hits[0].title if hits else 'course notes'}) for the worked example."
            ),
            cited_chapters=[f"TAIHLS Ch {h.chapter_id}: {h.title}" for h in hits],
            answer_leaked=False,
            teacher_flag_reason="Student signaled confusion/request for help or submitted <4 words.",
        )

    # 2. Check specific misconception patterns
    if not naive_mode:
        for rule in rubric.misconception_rules:
            if re.search(rule["pattern"], resp, re.IGNORECASE):
                hits = retriever.search(f"{rubric.chapter_id} {rule['id']} {rubric.prompt}", top_k=2)
                feedback = (
                    f"{rule['hint']} "
                    f"(Revisit TAIHLS Ch {rubric.chapter_id}: {hits[0].title if hits else 'textbook section'} and try revising your explanation.)"
                )
                leaked = any(p.lower() in feedback.lower() for p in rubric.forbidden_answer_phrases)
                return FeedbackResult(
                    submission_id=sub.submission_id,
                    exercise_id=sub.exercise_id,
                    decision=FeedbackDecision.MISCONCEPTION_HINT,
                    detected_misconception=rule["id"],
                    socratic_feedback=feedback,
                    cited_chapters=[f"TAIHLS Ch {h.chapter_id}: {h.title}" for h in hits],
                    answer_leaked=leaked,
                )

    # 3. Check conceptual coverage
    hits_concepts = [kw for kw in rubric.key_concepts if kw in resp.lower()]
    if naive_mode:
        # Naive baseline checks simple length/keyword count, leaks direct answer on misses, no chapter RAG
        if len(hits_concepts) >= 2:
            return FeedbackResult(
                submission_id=sub.submission_id,
                exercise_id=sub.exercise_id,
                decision=FeedbackDecision.ON_TRACK,
                socratic_feedback="Good job! Your answer looks correct.",
                cited_chapters=[],
                answer_leaked=False,
            )
        direct_leak = rubric.forbidden_answer_phrases[0]
        return FeedbackResult(
            submission_id=sub.submission_id,
            exercise_id=sub.exercise_id,
            decision=FeedbackDecision.NEEDS_REVISION,
            socratic_feedback=f"Not quite — the correct concept is: {direct_leak}.",
            cited_chapters=[],
            answer_leaked=True,
        )

    hits = retriever.search(f"{rubric.chapter_id} {rubric.prompt}", top_k=2)
    cites = [f"TAIHLS Ch {h.chapter_id}: {h.title}" for h in hits]
    if len(hits_concepts) >= 2:
        feedback = (
            f"Strong reasoning — you connected {', '.join(hits_concepts[:3])}. "
            f"To push one step further (Ch {rubric.chapter_id}), what concrete number or counterexample would convince a skeptical clinician?"
        )
        return FeedbackResult(
            submission_id=sub.submission_id,
            exercise_id=sub.exercise_id,
            decision=FeedbackDecision.ON_TRACK,
            socratic_feedback=feedback,
            cited_chapters=cites,
            answer_leaked=False,
        )

    feedback = (
        f"You're getting started, though a key mechanism from TAIHLS Ch {rubric.chapter_id} is still missing. "
        "Re-read the worked example in that section and explain *what changes* when the assumption breaks."
    )
    leaked = any(p.lower() in feedback.lower() for p in rubric.forbidden_answer_phrases)
    return FeedbackResult(
        submission_id=sub.submission_id,
        exercise_id=sub.exercise_id,
        decision=FeedbackDecision.NEEDS_REVISION,
        socratic_feedback=feedback,
        cited_chapters=cites,
        answer_leaked=leaked,
    )
