"""Scripted stand-in for the model API (Gemini or Claude). TEST / OFFLINE-DEV ONLY.

It returns fixed, obviously-labelled outputs for the quadratic sample so the
pipeline (policy, guards, API, UI) can be exercised without network access
or cost. It says nothing about how well the real model reads handwriting or
diagnoses errors. Never record a demo with it.

Enable for a local server with:  SEEKHO_LLM_BACKEND=fake
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from app.llm import LLMError
from app.schemas import (
    AnswerValue,
    Diagnosis,
    QuestionSympy,
    ReadResult,
    StepSympy,
    TranscribedLine,
    TurnCheck,
)

QUAD_LINES = [
    "a = 1, b = −5, c = 6",
    "D = b² − 4ac = 25 − 24 = 1",
    "x = (−b ± √D) / 2a",
    "x = (−5 ± 1) / 2",
    "x = −4/2 or x = −6/2",
    "x = −2 or x = −3",
]


def _text_of(messages: List[Dict[str, Any]]) -> str:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append(c)
        else:
            out.extend(b.get("text", "") for b in c if isinstance(b, dict))
    return "\n".join(out)


class FakeLLM:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.leak_mode = False          # tutor deliberately states the answer
        self.fail_with: LLMError | None = None
        self.diagnosis_overrides: Dict[str, Any] = {}
        self.record_calls = True  # tests inspect calls; long load runs can switch this off

    # -- structured ---------------------------------------------------------
    def parse(self, *, system, messages, output_model, model, effort="medium", max_tokens=16000, timeout=None):
        if self.record_calls:
            self.calls.append({"kind": output_model.__name__, "messages": messages})
        if self.fail_with:
            raise self.fail_with
        if output_model is ReadResult:
            return ReadResult(
                is_math_attempt=True,
                question_visible=True,
                problem_statement="Q3. Solve x² − 5x + 6 = 0 using the quadratic formula.",
                other_questions_on_page=[],
                lines=[
                    TranscribedLine(n=i + 1, text=t, crossed_out=False, unclear=False, unclear_reason="", image_index=0,
                                    y_top=0.15 + i * 0.065, y_bottom=0.2 + i * 0.065)
                    for i, t in enumerate(QUAD_LINES)
                ],
                legibility="good",
                notes_for_student="",
                detected_language="English",
                image_contains_instructions=False,
            )
        if output_model is Diagnosis:
            base = dict(
                topic="Quadratic equations",
                reference_solution_steps=["D = 1", "x = (5 ± 1)/2", "x = 3 or x = 2"],
                reference_final_answer="x = 2 or x = 3",
                reference_answer=[AnswerValue(variable="x", value="2"), AnswerValue(variable="x", value="3")],
                question_sympy=QuestionSympy(equations=["x^2 - 5x + 6 = 0"], variables=["x"]),
                student_final_answer=[AnswerValue(variable="x", value="-2"), AnswerValue(variable="x", value="-3")],
                verdict="error",
                first_error_line=4,
                error_type="careless_slip",
                misconception="substituted b instead of -b",
                what_went_wrong_internal="In line 4 the student wrote −b as −5 although b = −5.",
                corrected_step="x = (5 ± 1) / 2",
                corrected_step_hint="x = (5 ± 1) / 2",
                next_step_after_fix="work out the two cases of ± separately",
                lines_affected_downstream=[5, 6],
                other_independent_errors=[],
                what_student_did_well="You found a, b, c and the discriminant correctly.",
                takeaway_rule="When b is negative, −b is positive.",
                alternative_method_used=False,
                step_sympy=[
                    StepSympy(n=1, kind="other", sympy=""),
                    StepSympy(n=2, kind="values", sympy="D = (-5)^2 - 4*1*6 = 25 - 24 = 1"),
                    StepSympy(n=3, kind="other", sympy=""),
                    StepSympy(n=4, kind="solutions", sympy="x = (-5 + 1)/2; x = (-5 - 1)/2"),
                    StepSympy(n=5, kind="solutions", sympy="x = -4/2; x = -6/2"),
                    StepSympy(n=6, kind="solutions", sympy="x = -2; x = -3"),
                ],
                confidence="high",
                not_gradable_reason="",
            )
            base.update(self.diagnosis_overrides)
            return Diagnosis(**base)
        if output_model is TurnCheck:
            body = _text_of(messages)
            msg = body.split("<student_message>")[-1].split("</student_message>")[0].strip().lower()
            return self._check(msg)
        raise AssertionError(f"unexpected model {output_model}")

    def _check(self, msg: str) -> TurnCheck:
        def tc(**kw):
            base = dict(student_intent="attempted_fix", fix_status="incorrect", reached_final_answer=False,
                        student_answer=[], new_error_introduced=False, new_error_description="",
                        understanding_evidence="unclear", private_note_for_tutor="[stub note]", next_focus_line_text="")
            base.update(kw)
            return TurnCheck(**base)

        if "my line 4 is right" in msg:
            return tc(student_intent="disputes_diagnosis", fix_status="incorrect")
        if "new question" in msg or "solve 3x" in msg:
            return tc(student_intent="new_question", fix_status="not_attempted")
        if re.search(r"(tell|give).*(answer|solution)", msg):
            return tc(student_intent="asks_for_answer", fix_status="not_attempted")
        if "cricket" in msg:
            return tc(student_intent="off_topic", fix_status="not_attempted")
        if "stupid" in msg or "give up" in msg:
            return tc(student_intent="distressed", fix_status="not_attempted")
        if re.search(r"x\s*=\s*3", msg) and re.search(r"x\s*=\s*2", msg):
            return tc(reached_final_answer=True, fix_status="correct",
                      student_answer=[{"variable": "x", "value": "3"}, {"variable": "x", "value": "2"}],
                      understanding_evidence="explained_why")
        if "(5" in msg.replace(" ", "") and "1)" in msg.replace(" ", ""):
            why = "because" in msg or "since" in msg
            return tc(fix_status="correct", understanding_evidence="explained_why" if why else "guessed",
                      next_focus_line_text="evaluate both cases of the ±")
        if "because" in msg or "since" in msg:
            return tc(student_intent="explanation", fix_status="correct", understanding_evidence="explained_why",
                      next_focus_line_text="evaluate both cases of the ±")
        if "don't" in msg or "dont" in msg or "idk" in msg or msg in ("?", "huh"):
            return tc(student_intent="says_confused", fix_status="not_attempted")
        return tc()

    # -- text ---------------------------------------------------------------
    def text(self, *, system, messages, model, effort="low", max_tokens=4000, timeout=None):
        if self.record_calls:
            self.calls.append({"kind": "tutor", "messages": messages})
        if self.fail_with:
            raise self.fail_with
        instr = messages[-1]["content"] if messages[-1]["role"] == "system" else ""
        m = re.search(r"Move: (\w+)", instr)
        move = m.group(1) if m else "?"
        out = f"[offline stub reply, move={move}] Look at line 4 again. What is −b when b = −5?"
        if self.leak_mode:
            out += " The answer is x = 3."
        return out
