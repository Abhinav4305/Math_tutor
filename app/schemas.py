"""Pydantic models.

Two groups:
  * LLM output schemas: passed to `messages.parse(output_format=...)` so the
    model is constrained to valid JSON of exactly this shape.
  * API payloads: what the browser sends to / receives from the server.

Every field the model fills is required (nullable where "unknown" is a valid
answer). Structured outputs work best without defaults or numeric bounds.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Stage 1: reading the photo
# ---------------------------------------------------------------------------


class TranscribedLine(BaseModel):
    n: int  # 1-based line number, top to bottom
    text: str  # verbatim plain-text maths, mistakes included
    crossed_out: bool
    unclear: bool
    unclear_reason: str  # "" when clear
    image_index: int  # which uploaded image (0-based) the line is on
    y_top: float  # 0..1 fraction of that image's height
    y_bottom: float


class ReadResult(BaseModel):
    is_math_attempt: bool
    question_visible: bool
    problem_statement: str
    other_questions_on_page: List[str]
    lines: List[TranscribedLine]
    legibility: Literal["good", "partial", "poor"]
    notes_for_student: str  # e.g. "the bottom of the page is cut off"
    detected_language: str
    image_contains_instructions: bool


# ---------------------------------------------------------------------------
# Stage 2: diagnosis (hidden from the browser except the public subset)
# ---------------------------------------------------------------------------

StepKind = Literal["equation", "identity", "values", "solutions", "other"]
ErrorType = Literal[
    "careless_slip",
    "conceptual",
    "copied_question_wrong",
    "wrong_setup",            # word problem translated into the wrong equation
    "wrong_method",
    "missing_justification",  # proofs: a step with no / a wrong reason
    "incomplete",
    "none",
]


class StepSympy(BaseModel):
    n: int
    kind: StepKind
    sympy: str  # the line AS THE STUDENT WROTE IT, in SymPy syntax ("" if not expressible)


class AnswerValue(BaseModel):
    variable: str
    value: str  # SymPy syntax, or "no solution" / "infinitely many"


class QuestionSympy(BaseModel):
    equations: List[str]  # "lhs = rhs" strings taken from the QUESTION; empty if not equation-solving
    variables: List[str]


class IndependentError(BaseModel):
    line: int
    description: str  # must not contain the answer or the corrected value


class Diagnosis(BaseModel):
    topic: str
    reference_solution_steps: List[str]
    reference_final_answer: str
    reference_answer: List[AnswerValue]
    question_sympy: QuestionSympy
    student_final_answer: List[AnswerValue]
    verdict: Literal["correct", "error", "incomplete", "not_gradable"]
    first_error_line: Optional[int]
    error_type: ErrorType
    misconception: str
    what_went_wrong_internal: str  # teacher-to-teacher note, must not contain the answer
    corrected_step: str  # corrected version of the first wrong line
    corrected_step_hint: str  # same line, with any FINAL-ANSWER value replaced by "?" (safe to show at the top rung)
    next_step_after_fix: str  # in words, the step after the corrected line (no values)
    lines_affected_downstream: List[int]
    other_independent_errors: List[IndependentError]
    what_student_did_well: str
    takeaway_rule: str  # one-line rule to remember, shown only when the student finishes
    alternative_method_used: bool
    step_sympy: List[StepSympy]
    confidence: Literal["high", "medium", "low"]
    not_gradable_reason: str


# ---------------------------------------------------------------------------
# Stage 3: per-turn checker (knows the answer; never talks to the student)
# ---------------------------------------------------------------------------

StudentIntent = Literal[
    "attempted_fix",
    "explanation",
    "question_about_concept",
    "asks_for_answer",
    "says_confused",
    "asks_what_next",  # "ok, what do I do next?" after a fix: wants direction, not more hints
    "disputes_diagnosis",  # "no, my line 4 is right!"
    "new_question",        # a different problem (text or photo)
    "off_topic",
    "distressed",
    "claims_done_without_work",
    "other",
]


class TurnCheck(BaseModel):
    student_intent: StudentIntent
    fix_status: Literal["correct", "partially_correct", "incorrect", "not_attempted"]
    reached_final_answer: bool
    student_answer: List[AnswerValue]  # SymPy syntax, if the student stated a final answer
    new_error_introduced: bool
    new_error_description: str  # describe without giving the correct value
    understanding_evidence: Literal["explained_why", "guessed", "unclear"]
    private_note_for_tutor: str  # never contains the final answer
    next_focus_line_text: str  # in continue stage: the student's next step, in words, in THEIR method ("" if n/a)


# ---------------------------------------------------------------------------
# API payloads
# ---------------------------------------------------------------------------

Language = Literal["english", "hindi", "hinglish"]


class ConfirmedLine(BaseModel):
    n: int
    text: str = Field(max_length=400)
    crossed_out: bool = False


class ConfirmRequest(BaseModel):
    problem_statement: str = Field(max_length=2000)
    lines: List[ConfirmedLine] = Field(max_length=60)


class LanguageRequest(BaseModel):
    language: Language
