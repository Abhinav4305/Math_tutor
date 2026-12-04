"""The tutoring pipeline.

  read_photos()            photo(s) -> verbatim transcript              [READER, vision]
  confirm_and_diagnose()   confirmed transcript -> diagnosis            [DIAGNOSER]
                           + SymPy cross-check, one re-diagnosis on conflict,
                           + SymPy overrules what it can prove (answer, false "correct")
  handle_student_message() each chat turn:
        CHECKER assesses the reply      (knows the answer, structured output)
        SymPy compares any stated final answer
        decide()  deterministic policy picks the next teaching move
        TUTOR writes the message        (never sees the final answer)
        leak guard, then one regeneration, then a safe template
        The turn is atomic: if any model call fails, state is rolled back.

The hint ladder (LOCATE -> FOCUS -> CONCEPT -> PARALLEL_EXAMPLE -> SHOW_STEP)
is decided by plain Python in `decide()`, not by the model, so behaviour is
predictable, testable and explainable.
"""

from __future__ import annotations

import base64
import copy
import html
import json
import logging
import re
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .config import settings
from .guard import contains_answer_literally, find_leak
from .images import ProcessedImage
from .llm import LLMError, get_llm
from .prompts import CHECKER_SYSTEM, DIAGNOSER_SYSTEM, READER_SYSTEM, TUTOR_SYSTEM, language_label
from .schemas import AnswerValue, ConfirmRequest, Diagnosis, ReadResult, TurnCheck
from .store import Session, TutorState
from .verifier import budget_for, run_check

log = logging.getLogger("seekho.tutor")

RUNG_MOVES = ["LOCATE", "FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_STEP"]
CONTINUE_MOVES = ["CONTINUE", "FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_NEXT_STEP"]
# Moves where the final answer may appear in the tutor's message.
ANSWER_ALLOWED_MOVES = {"DONE", "CORRECT", "FOLLOWUP", "WORKED_SOLUTION"}

ERROR_TYPE_LABELS = {
    "careless_slip": "Small slip",
    "conceptual": "Concept to revisit",
    "copied_question_wrong": "Question copied differently",
    "wrong_setup": "Equation set up differently",
    "wrong_method": "Method needs a rethink",
    "missing_justification": "Reason missing",
    "incomplete": "Not finished yet",
    "none": "",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _esc(text: str) -> str:
    """Student-written text goes into prompts HTML-escaped, so it can never close a tag."""
    return html.escape(text or "", quote=False)


def _image_block(img: ProcessedImage) -> Dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(img.jpeg_bytes).decode()},
    }


def _transcript(lines: List[Dict[str, Any]]) -> str:
    out = []
    for ln in lines:
        mark = "  [crossed out]" if ln.get("crossed_out") else ""
        out.append(f"Line {ln['n']}: {_esc(ln['text'])}{mark}")
    return "\n".join(out) if out else "(no working written)"


def _line_text(session: Session, n: Optional[int]) -> str:
    for ln in session.lines:
        if ln["n"] == n:
            return ln["text"]
    return ""


def _answers(session: Session) -> List[Dict[str, str]]:
    d = session.diagnosis
    return [a.model_dump() for a in d.reference_answer] if d else []


def _answer_numbers(session: Session) -> List[float]:
    """Plain numeric forms of the answer, for cheap in-process redaction."""
    out = []
    for v in (session.verification or {}).get("answer_values", []) or [a["value"] for a in _answers(session)]:
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?\s*", str(v))
        if m:
            out.append(float(m.group(1)) / (float(m.group(2)) if m.group(2) else 1.0))
    return out


def _redact(session: Session, text: str) -> str:
    """Remove answer values from notes that are forwarded to the tutor (defence in depth)."""
    nums = _answer_numbers(session)
    if not text or not nums:
        return text or ""

    def repl(m: re.Match) -> str:
        try:
            val = float(m.group(1)) / (float(m.group(2)) if m.group(2) else 1.0)
        except ValueError:
            return m.group(0)
        return "[value]" if any(abs(val - n) < 1e-9 and abs(n) not in (0.0, 1.0) for n in nums) else m.group(0)

    return re.sub(r"(?<![\w.^_])(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?(?![\w.])", repl, text)


def _photo_context(session: Session) -> List[str]:
    texts = [session.problem_statement] + [ln["text"] for ln in session.lines]
    d = session.diagnosis
    if d and session.state.step_shown_ever:
        texts.append(d.corrected_step_hint or d.corrected_step)  # already shown to the student
    return texts


def _student_texts(session: Session) -> List[str]:
    return [h["text"] for h in session.history if h["role"] == "student"]


# ---------------------------------------------------------------------------
# Stage 1: read
# ---------------------------------------------------------------------------


def _normalise_positions(result: ReadResult, images: List[ProcessedImage]) -> None:
    """Line positions must be fractions (0 = top of the photo, 1 = bottom). Vision models
    sometimes answer on another scale (Gemini often uses 0-1000, sometimes pixels or
    percentages); clamping those to 1 put every highlight below the photo."""
    ys = [v for ln in result.lines for v in (ln.y_top, ln.y_bottom)]
    if not ys or max(ys) <= 1.0:
        return
    biggest = max(ys)
    for ln in result.lines:
        if biggest > 1000:  # pixels of the photo that was sent
            idx = min(max(ln.image_index, 0), max(len(images) - 1, 0))
            scale = float(images[idx].height) if images else biggest
        elif biggest > 100:  # 0-1000, the usual Gemini box scale
            scale = 1000.0
        else:  # percentages
            scale = 100.0
        ln.y_top, ln.y_bottom = ln.y_top / scale, ln.y_bottom / scale


def read_photos(session: Session) -> ReadResult:
    content: List[Dict[str, Any]] = []
    for i, img in enumerate(session.images):
        content.append({"type": "text", "text": f"Photo {i} (image_index={i}):"})
        content.append(_image_block(img))
    content.append({"type": "text", "text": "Transcribe the question and the student's working exactly as written."})
    result = get_llm().parse(
        system=READER_SYSTEM,
        messages=[{"role": "user", "content": content}],
        output_model=ReadResult,
        model=settings.model,
        effort=settings.read_effort,
        timeout=150.0,
    )
    # Sanitise model output: unique sequential line numbers (photo highlights map by number),
    # positions as fractions of the photo height, and geometry that never draws outside the photo.
    _normalise_positions(result, session.images)
    for i, ln in enumerate(result.lines):
        ln.n = i + 1
        ln.image_index = min(max(ln.image_index, 0), max(len(session.images) - 1, 0))
        top, bottom = sorted((min(max(ln.y_top, 0.0), 1.0), min(max(ln.y_bottom, 0.0), 1.0)))
        if bottom - top < 0.01:
            bottom = min(1.0, top + 0.03)
        ln.y_top, ln.y_bottom = top, bottom
    session.read = result
    return result


def public_read(result: ReadResult) -> Dict[str, Any]:
    return {
        "is_math_attempt": result.is_math_attempt,
        "question_visible": result.question_visible,
        "problem_statement": result.problem_statement,
        "other_questions_on_page": result.other_questions_on_page,
        "lines": [ln.model_dump() for ln in result.lines],
        "legibility": result.legibility,
        "notes_for_student": result.notes_for_student,
        "image_contains_instructions": result.image_contains_instructions,
    }


# ---------------------------------------------------------------------------
# Stage 2: diagnose + verify
# ---------------------------------------------------------------------------


def _diagnose(session: Session, extra_note: str = "") -> Diagnosis:
    body = (
        f"<question>\n{_esc(session.problem_statement) or '(no question provided)'}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>"
    )
    if extra_note:
        body += (
            "\n\nAn independent symbolic (SymPy) check of your previous diagnosis raised these points. "
            "Re-examine the work carefully. The symbolic check can be wrong if a line was mis-labelled or "
            "written in an unusual way, so decide on the mathematics, not on the check alone:\n" + extra_note
        )
    return get_llm().parse(
        system=DIAGNOSER_SYSTEM,
        messages=[{"role": "user", "content": body}],
        output_model=Diagnosis,
        model=settings.model,
        effort=settings.diagnose_effort,
        timeout=180.0,
    )


def _verify(session: Session, diag: Diagnosis) -> Dict[str, Any]:
    payload = {
        "question_sympy": diag.question_sympy.model_dump(),
        "reference_answer": [a.model_dump() for a in diag.reference_answer],
        "student_final_answer": [a.model_dump() for a in diag.student_final_answer],
        "step_sympy": [s.model_dump() for s in diag.step_sympy],
        "crossed_out_lines": [ln["n"] for ln in session.lines if ln.get("crossed_out")],
    }
    res = run_check("verify_diagnosis", payload, timeout=budget_for(payload))
    if not res.get("ok"):
        return {"unavailable": res.get("error", "unknown")}
    out = res["result"]
    out["partial"] = bool(res.get("partial"))
    return out


def _line_status(ver: Dict[str, Any], n: Optional[int]) -> Optional[str]:
    return next((c.get("status") for c in ver.get("line_checks", []) if c.get("n") == n), None)


def _conflicts(diag: Diagnosis, ver: Dict[str, Any], line_numbers: List[int]) -> List[str]:
    if not ver or "unavailable" in ver:
        return []
    out = []
    if ver.get("reference_verified") is False:
        out.append(f"- Your reference answer does not solve the question. SymPy's solution: {ver.get('question_solution_set')}.")
    ref_ok = ver.get("reference_verified") is not False
    sym_first = ver.get("sympy_first_error_line")
    detail = next((c["detail"] for c in ver.get("line_checks", []) if c.get("n") == sym_first), "")
    if diag.verdict == "correct":
        if ref_ok and ver.get("student_matches_reference") is False:
            out.append("- You marked the attempt correct, but the student's final answer does not match the verified answer.")
        if sym_first is not None:
            out.append(f"- You marked the attempt correct, but SymPy found line {sym_first} inconsistent: {detail}.")
    if diag.verdict == "incomplete" and sym_first is not None:
        out.append(f"- You marked the attempt incomplete (no error yet), but SymPy found line {sym_first} inconsistent: {detail}.")
    if diag.verdict == "error":
        if diag.first_error_line is None or diag.first_error_line not in line_numbers:
            out.append(f"- first_error_line must be one of the student's line numbers {line_numbers}.")
        if sym_first is not None and diag.first_error_line is not None and sym_first < diag.first_error_line:
            out.append(f"- SymPy found an earlier inconsistent line: line {sym_first} ({detail}). Is the first error earlier than line {diag.first_error_line}?")
        if (
            ref_ok and ver.get("student_matches_reference") is True
            and _line_status(ver, diag.first_error_line) == "ok"
        ):
            out.append(
                f"- SymPy checked line {diag.first_error_line} and found it mathematically consistent, and the final answer is correct. "
                "Make sure the error you found is real and not a different valid method."
            )
    return out


def _apply_overrides(session: Session, diag: Diagnosis, ver: Dict[str, Any], line_numbers: List[int]) -> Diagnosis:
    """After the one re-diagnosis, SymPy overrules what it can PROVE."""
    if not ver or "unavailable" in ver:
        return diag
    d = diag.model_copy(deep=True)
    # 1. A reference answer that SymPy proved wrong is replaced by SymPy's own solution.
    if ver.get("reference_verified") is False and ver.get("sympy_reference_answer"):
        d.reference_answer = [AnswerValue(**a) for a in ver["sympy_reference_answer"]]
        d.reference_final_answer = ", ".join(f"{a['variable']} = {a['value']}" for a in ver["sympy_reference_answer"])
        session.overrides.append("reference answer replaced by SymPy's solution")
    ref_trusted = ver.get("reference_verified") is not False or bool(ver.get("sympy_reference_answer"))
    sym_first = ver.get("sympy_first_error_line")
    wrong_answer = ref_trusted and ver.get("student_matches_reference") is False
    # 2. "Correct" or "incomplete" while SymPy proves a line or the answer wrong -> error.
    if d.verdict in ("correct", "incomplete") and (sym_first is not None or (d.verdict == "correct" and wrong_answer)):
        target = sym_first if sym_first in line_numbers else line_numbers[-1]
        session.overrides.append(f"verdict '{d.verdict}' overruled: SymPy found a problem at line {target}")
        d.verdict = "error"
        d.first_error_line = target
        d.error_type = "careless_slip" if d.error_type in ("none", "incomplete") else d.error_type
        d.confidence = "low"
        d.what_went_wrong_internal = (
            f"An independent algebra check found line {target} inconsistent"
            + (" and the final answer does not match the correct answer" if wrong_answer else "")
            + ". Ask the student to re-check that line carefully."
        )
        if not d.corrected_step_hint:
            d.corrected_step_hint = ""
    # 3. Error line must exist.
    if d.verdict in ("error", "incomplete") and d.first_error_line not in line_numbers:
        d.first_error_line = sym_first if sym_first in line_numbers else line_numbers[-1]
        d.confidence = "low"
    return d


def _public_checks(ver: Dict[str, Any], diag: Diagnosis, overrides: List[str]) -> Dict[str, Any]:
    if not ver or "unavailable" in ver:
        return {"symbolic_check": "unavailable"}
    checked = [c for c in ver.get("line_checks", []) if c.get("status") in ("ok", "error")]
    errors = [c["n"] for c in ver.get("line_checks", []) if c.get("status") == "error"]
    if overrides:
        status = "overruled"
    elif not checked and ver.get("reference_verified") is None:
        status = "not_applicable"
    elif diag.verdict == "correct":
        status = "agrees" if not errors and ver.get("student_matches_reference") is not False else "disagrees"
    elif diag.verdict == "error":
        consistent = not errors or errors[0] == diag.first_error_line
        status = "agrees" if consistent and ver.get("reference_verified") is not False else "partly_agrees"
    else:
        status = "agrees" if not errors else "partly_agrees"
    return {
        "symbolic_check": status,
        "lines_checked": len(checked),
        "answer_verified": ver.get("reference_verified"),
        "partial": bool(ver.get("partial")),
    }


def _normalise_lines(req: ConfirmRequest) -> List[Dict[str, Any]]:
    """Keep every non-empty line; a duplicate number gets the next free number (no line is dropped)."""
    used, out = set(), []
    for ln in req.lines:
        text = ln.text.strip()
        if not text:
            continue
        n = ln.n
        if n in used or n < 1:
            n = max(used | {0}) + 1
        used.add(n)
        out.append({"n": n, "text": text, "crossed_out": ln.crossed_out})
    return sorted(out, key=lambda x: x["n"])


def confirm_and_diagnose(session: Session, req: ConfirmRequest) -> Dict[str, Any]:
    session.problem_statement = req.problem_statement.strip()
    session.lines = _normalise_lines(req)
    session.history = []
    session.turns = 0
    session.state = TutorState()
    session.diagnosis_attempts = []
    session.overrides = []
    lines = session.lines

    if not session.problem_statement and not lines:
        return _not_gradable(session, "I couldn't find a question or any working. Please upload a photo that shows both.")
    if not lines:
        return _not_gradable(
            session,
            "I can see the question but no working yet. Try the first step on paper, then upload a photo. I'll help from wherever you get stuck.",
        )

    line_numbers = [ln["n"] for ln in lines]
    diag = _diagnose(session)
    ver = _verify(session, diag)
    session.diagnosis_attempts.append({"diagnosis": diag.model_dump(), "verification": ver})
    conflicts = _conflicts(diag, ver, line_numbers)
    if conflicts:
        log.info("diagnosis conflicts, re-diagnosing: %s", conflicts)
        diag = _diagnose(session, extra_note="\n".join(conflicts))
        ver = _verify(session, diag)
        session.diagnosis_attempts.append({"diagnosis": diag.model_dump(), "verification": ver, "after_conflicts": conflicts})

    diag = _apply_overrides(session, diag, ver, line_numbers)
    session.diagnosis = diag
    session.verification = ver

    if diag.verdict == "not_gradable":
        return _not_gradable(session, diag.not_gradable_reason or "I couldn't grade this one. Please check the question and try again.")

    st = session.state
    st.next_step_hint = _redact(session, diag.next_step_after_fix)
    if diag.verdict == "correct":
        st.stage, move = "correct", "CORRECT"
    elif diag.verdict == "incomplete":
        st.stage = "continue"
        st.focus_line = diag.first_error_line
        st.focus_text = _line_text(session, st.focus_line)
        move = "CONTINUE"
    else:
        st.stage, st.rung = "fixing", 0
        st.focus_line = diag.first_error_line
        st.focus_text = _line_text(session, st.focus_line)
        st.pending_errors = [
            {"line": e.line, "description": _redact(session, e.description)}
            for e in diag.other_independent_errors
            if e.line in line_numbers and e.line != diag.first_error_line
        ]
        move = "CONCEPT" if diag.error_type == "wrong_method" else "LOCATE"
        if move == "CONCEPT":
            st.rung = 2
    st.last_move = move
    reply = _tutor_turn(session, move, note="This is your opening message: the student has just seen the highlighted line.")
    session.history.append({"role": "tutor", "text": reply, "move": move})
    return {"diagnosis": public_diagnosis(session), "message": reply, "state": public_state(session)}


def _not_gradable(session: Session, reason: str) -> Dict[str, Any]:
    session.state.stage = "not_gradable"
    session.history.append({"role": "tutor", "text": reason, "move": ""})
    return {"diagnosis": {"verdict": "not_gradable", "reason": reason}, "message": reason, "state": public_state(session)}


def public_diagnosis(session: Session) -> Dict[str, Any]:
    """What the browser may see. Never includes the answer or the corrected step
    (a student could read the network tab)."""
    d = session.diagnosis
    if d is None:
        return {"verdict": "not_gradable"} if session.state.stage == "not_gradable" else {}
    highlight = None
    if session.read and d.first_error_line is not None:
        src = next((ln for ln in session.read.lines if ln.n == d.first_error_line), None)
        if src:
            highlight = {"image_index": src.image_index, "y_top": src.y_top, "y_bottom": src.y_bottom}
    out = {
        "verdict": d.verdict,
        "topic": d.topic,
        "first_error_line": d.first_error_line,
        "error_type": d.error_type,
        "error_type_label": ERROR_TYPE_LABELS.get(d.error_type, ""),
        "downstream_lines": d.lines_affected_downstream,
        "what_student_did_well": d.what_student_did_well,
        "confidence": d.confidence,
        "alternative_method_used": d.alternative_method_used,
        "highlight": highlight,
        "checks": _public_checks(session.verification, d, session.overrides),
        "rediagnosed": len(session.diagnosis_attempts) > 1,
    }
    if session.state.stage in ("done", "correct"):
        out["takeaway_rule"] = d.takeaway_rule
    return out


def public_state(session: Session) -> Dict[str, Any]:
    st = session.state
    d = session.diagnosis
    return {
        "stage": st.stage,
        "rung": st.rung,
        "continue_rung": st.continue_rung,
        "move": st.last_move,
        "step_revealed": st.step_revealed,
        "stuck_turns": st.stuck_turns,
        "turns": session.turns,
        "language": session.language,
        "solved_by_student": st.solved_by_student,
        "takeaway_rule": d.takeaway_rule if d and st.stage in ("done", "correct") else None,
    }


def resume_payload(session: Session) -> Dict[str, Any]:
    """Everything the browser needs to rebuild the screen after a refresh."""
    return {
        "session_id": session.id,
        "images": [
            {"url": f"/api/sessions/{session.id}/images/{i}", "width": im.width, "height": im.height}
            for i, im in enumerate(session.images)
        ],
        "read": public_read(session.read) if session.read else None,
        "confirmed_lines": session.lines,
        "problem_statement": session.problem_statement,
        "diagnosis": public_diagnosis(session),
        "state": public_state(session),
        "history": [{"role": h["role"], "text": h["text"], "move": h.get("move", "")} for h in session.history],
    }


# ---------------------------------------------------------------------------
# Stage 3: chat turns
# ---------------------------------------------------------------------------


def _check_turn(session: Session, text: str, image: Optional[ProcessedImage]) -> TurnCheck:
    d = session.diagnosis
    st = session.state
    recent = session.history[-8:]
    convo = "\n".join(
        f"TUTOR: {h['text']}" if h["role"] == "tutor" else f"STUDENT: {_esc(h['text'])}" for h in recent
    )
    if st.stage == "fixing":
        focus = f"Fixing line {st.focus_line}: \"{_esc(st.focus_text)}\"" if st.focus_line else f"Fixing a new mistake: {_esc(st.focus_text)}"
    elif st.stage == "explain_back":
        focus = "Explaining why their fix of the line is right"
    elif st.stage == "continue":
        focus = f"Continuing the solution after line {st.focus_line}. Next step: {st.next_step_hint or 'the step after the fixed line'}"
    else:
        focus = "Discussing their finished solution"
    body = (
        f"<question>\n{_esc(session.problem_statement)}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>\n\n"
        f"Diagnosis (private): first broken line {d.first_error_line}; error type {d.error_type}; "
        f"misconception: {d.misconception}\nWhat went wrong: {d.what_went_wrong_internal}\n"
        f"Corrected version of that line: {d.corrected_step}\n"
        f"Reference solution: {json.dumps(d.reference_solution_steps, ensure_ascii=False)}\n"
        f"Final answer: {d.reference_final_answer}\n\n"
        f"Current stage: {st.stage}. CURRENT FOCUS: {focus}\n\n"
        f"Recent conversation:\n{convo}\n\n"
        f"<student_message>\n{_esc(text) or '(no text)'}\n</student_message>"
    )
    content: List[Dict[str, Any]] = [{"type": "text", "text": body}]
    if image is not None:
        content.append({"type": "text", "text": "The student also attached this photo of their new working:"})
        content.append(_image_block(image))
    return get_llm().parse(
        system=CHECKER_SYSTEM,
        messages=[{"role": "user", "content": content}],
        output_model=TurnCheck,
        model=settings.chat_model,
        effort=settings.checker_effort,
        timeout=60.0,
    )


def _new_error(st: TutorState, description: str, note: str) -> Tuple[TutorState, str, str]:
    st.stage, st.rung, st.focus_line = "fixing", 0, None
    st.focus_text = description
    st.step_revealed = False
    st.partial_count = 0
    st.stuck_turns += 1
    st.last_move = "LOCATE"
    return st, "LOCATE", note + " This is a NEW mistake in the student's latest reply (not in the photo). Point at it in their message."


def _after_fix(st: TutorState, check: TurnCheck, note: str) -> Tuple[TutorState, str, str]:
    """The current error is fixed: next pending error from the photo, else carry on."""
    st.partial_count = 0
    if st.pending_errors:
        nxt = st.pending_errors.pop(0)
        st.stage, st.rung = "fixing", 0
        st.focus_line, st.focus_text = nxt["line"], nxt.get("text", "") or nxt["description"]
        st.step_revealed = False
        st.last_move = "LOCATE"
        return st, "LOCATE", note + f" That mistake is fixed. There is one more separate mistake in line {nxt['line']} of the photo: {nxt['description']}"
    st.stage, st.continue_rung, st.max_rung_turns = "continue", 0, 0
    if check.next_focus_line_text:
        st.next_step_hint = check.next_focus_line_text
    st.last_move = "CONTINUE"
    return st, "CONTINUE", note


def decide(st: TutorState, check: TurnCheck, answer_match: Optional[bool]) -> Tuple[TutorState, str, str]:
    """Pure policy: (state, assessment) -> (new state, move, note for the tutor).

    Escalate one rung per non-progress turn. Never skip rungs. Never escalate
    for off-topic chatter, a genuine concept question or a dispute. Ask "why"
    when a fix looks like a guess. Only SymPy, or the checker with a correct
    fix when SymPy cannot judge, can end the problem. A student who is still
    stuck after the whole ladder gets a worked solution and a practice question.
    """
    st = copy.deepcopy(st)
    intent = check.student_intent
    note = check.private_note_for_tutor

    if st.stage in ("done", "correct"):
        st.last_move = "FOLLOWUP"
        return st, "FOLLOWUP", note
    if intent == "new_question":
        st.last_move = "NEW_QUESTION"
        return st, "NEW_QUESTION", note
    if intent == "off_topic":
        st.off_topic_count += 1
        st.last_move = "REDIRECT"
        return st, "REDIRECT", note + (" Keep it to one short sentence." if st.off_topic_count >= 3 else "")
    st.off_topic_count = 0

    finished = answer_match is True or (
        answer_match is None and check.reached_final_answer and check.fix_status == "correct" and not check.new_error_introduced
    )
    if finished:
        if st.stage == "fixing" and not st.answer_reached and check.understanding_evidence != "explained_why" and check.fix_status != "correct":
            # Right answer typed (e.g. from the answer key) without fixing the flagged line.
            st.stage, st.answer_reached = "explain_back", True
            st.last_move = "EXPLAIN_BACK"
            return st, "EXPLAIN_BACK", note + (
                f" The student stated the correct final answer but has not shown how line {st.focus_line} should be fixed. "
                "Say the answer is right, then ask them to show the corrected line or explain why it works."
            )
        st.stage, st.solved_by_student = "done", True
        st.last_move = "DONE"
        return st, "DONE", note

    if intent == "disputes_diagnosis" and st.stage == "fixing":
        st.dispute_count += 1
        if check.fix_status == "correct":
            st.stage, st.continue_rung = "continue", 0
            st.last_move = "ACKNOWLEDGE"
            return st, "ACKNOWLEDGE", note
        if st.dispute_count <= 1:
            st.last_move = "DISCUSS_DISPUTE"
            return st, "DISCUSS_DISPUTE", note

    if st.stage == "fixing":
        if intent == "question_about_concept" and check.fix_status != "correct":
            st.rung = max(st.rung, 2)
            st.last_move = "CONCEPT"
            return st, "CONCEPT", note + " The student asked a concept question: answer it directly and briefly first."
        if check.fix_status == "correct":
            if check.understanding_evidence == "explained_why":
                return _after_fix(st, check, note)
            st.stage = "explain_back"
            st.last_move = "EXPLAIN_BACK"
            return st, "EXPLAIN_BACK", note
        if check.fix_status == "partially_correct":
            st.partial_count += 1
            if st.partial_count >= 2:
                st.partial_count = 0
                st.rung = min(st.rung + 1, 4)
        else:
            st.partial_count = 0
            st.rung = min(st.rung + 1, 4)
        st.stuck_turns += 1
        move = RUNG_MOVES[st.rung]
        if move == "SHOW_STEP":
            st.step_revealed = True
            if st.focus_line is not None:
                st.step_shown_ever = True
            st.stage, st.continue_rung, st.max_rung_turns = "continue", 0, 0
        st.last_move = move
        return st, move, note

    if st.stage == "explain_back":
        if check.new_error_introduced:
            return _new_error(st, check.new_error_description, note)
        if st.answer_reached:
            st.stage, st.solved_by_student = "done", True
            st.last_move = "DONE"
            return st, "DONE", note + " Include, in one sentence, why the corrected line is right."
        if check.understanding_evidence == "explained_why":
            return _after_fix(st, check, note)
        st2, move, note2 = _after_fix(st, check, note)
        if move == "CONTINUE":
            st2.last_move = "CONCEPT"
            return st2, "CONCEPT", note + (
                " The student fixed the line but could not explain why. Explain the reason in two sentences, then ask them to carry on to the next step."
            )
        return st2, move, note2

    # stage == "continue"
    if check.new_error_introduced:
        return _new_error(st, check.new_error_description, note)
    if check.next_focus_line_text:
        st.next_step_hint = check.next_focus_line_text
    if intent == "disputes_diagnosis":
        st.last_move = "DISCUSS_DISPUTE"
        return st, "DISCUSS_DISPUTE", note
    if check.fix_status in ("correct", "partially_correct") and intent in ("attempted_fix", "explanation", "other"):
        st.continue_rung, st.max_rung_turns = 0, 0
        st.what_next_asked = False
        st.last_move = "CONTINUE"
        return st, "CONTINUE", note
    if intent == "asks_what_next" and not st.what_next_asked:
        # Asking for direction is not being stuck: say plainly what the next step is, once, without climbing.
        st.what_next_asked = True
        st.last_move = "CONTINUE"
        return st, "CONTINUE", note + (
            " The student asked what to do next. Tell them plainly, in words, which step comes next (no result), "
            "and ask them to write it."
        )
    if intent == "question_about_concept":
        st.last_move = "CONCEPT"
        return st, "CONCEPT", note + " Answer their concept question briefly, then return to the next step."
    st.stuck_turns += 1
    if st.continue_rung >= 4:
        st.max_rung_turns += 1
        if st.max_rung_turns >= 2:
            st.stage, st.solved_by_student = "done", False
            st.last_move = "WORKED_SOLUTION"
            return st, "WORKED_SOLUTION", note
    st.continue_rung = min(st.continue_rung + 1, 4)
    move = CONTINUE_MOVES[st.continue_rung]
    st.last_move = move
    return st, move, note


def _turn_instructions(session: Session, move: str, note: str) -> str:
    d = session.diagnosis
    st = session.state
    parts = [
        f"TURN INSTRUCTIONS (from the tutoring system, not the student). Move: {move}.",
        f"Reply language: {language_label(session.language)}.",
    ]
    if move in RUNG_MOVES or st.stage == "fixing":
        if st.focus_line is not None and st.stage in ("fixing",) or (move == "SHOW_STEP" and st.focus_line is not None):
            parts.append(f"Target: line {st.focus_line}, where the student wrote: {_esc(_line_text(session, st.focus_line) or st.focus_text)}")
        elif st.focus_text:
            parts.append(f"Target: the mistake in the student's latest message: {_esc(_redact(session, st.focus_text))}")
    if move == "SHOW_STEP":
        if st.focus_line is not None and st.focus_line == d.first_error_line and (d.corrected_step_hint or d.corrected_step):
            parts.append(
                f"Corrected line to show (line {st.focus_line}), exactly as given (a '?' is for the student to fill in): "
                f"{d.corrected_step_hint or d.corrected_step}"
            )
        else:
            parts.append(
                "No corrected line is given to you for this mistake. Walk through that step with the student one operation "
                "at a time, and leave the final arithmetic to them."
            )
    if st.stage == "continue" and move not in ("DONE", "FOLLOWUP", "WORKED_SOLUTION"):
        if st.step_shown_ever or st.step_revealed:
            parts.append(f"Line {d.first_error_line} is now fixed as: {d.corrected_step_hint or d.corrected_step}")
        elif st.focus_line:
            parts.append(f"The student's last line to build on: line {st.focus_line}: {_esc(_line_text(session, st.focus_line))}")
        parts.append(f"Target: the NEXT step for the student (in words): {st.next_step_hint or 'the step after the fixed line'}")
    if move == "SHOW_NEXT_STEP":
        parts.append("Show how to set up that next step, but let the student compute the result themselves.")
    if move == "DONE":
        parts.append(f"Takeaway rule to end with: {d.takeaway_rule}")
    if move == "WORKED_SOLUTION":
        parts.append(
            "The student is still stuck after every hint. Reference steps (you may show these now): "
            + json.dumps(d.reference_solution_steps, ensure_ascii=False)
            + f". End with ONE similar practice question (different numbers) and the takeaway: {d.takeaway_rule}"
        )
    if move == "CORRECT":
        parts.append(
            "The student's attempt is fully correct. Say so clearly in the first sentence and name one specific thing they did well. "
            "Then offer ONE optional quick challenge (e.g. check by substitution, or why a step works). Do not invent a mistake."
        )
    if move == "FOLLOWUP":
        parts.append("The problem is finished. Answer the student's follow-up briefly and kindly; you may now discuss the answer.")
    if move == "ACKNOWLEDGE":
        parts.append("The student was right: the flagged line is correct and the diagnosis was mistaken.")
    if d is not None and move == "LOCATE":
        if d.error_type == "careless_slip":
            parts.append("This is a careless slip: a light nudge is enough; do not lecture.")
        elif d.error_type == "copied_question_wrong":
            parts.append("The student copied the question differently from how it was given; ask them to compare line 1 with the question.")
        elif d.error_type == "wrong_setup":
            parts.append("The equation was set up differently from what the words say; ask them to re-read the question and check what each letter stands for.")
        elif d.error_type == "missing_justification":
            parts.append("In a proof, ask which theorem or reason justifies that line.")
    if move == "CONCEPT" and d is not None and d.error_type == "wrong_method" and st.rung <= 2:
        parts.append("The whole approach cannot reach the answer. Ask what the question is really asking for, and which tool fits.")
    if note:
        parts.append(f"Assessment of the student's last reply (private): {_redact(session, note)}")
    return "\n".join(parts)


def _tutor_context(session: Session) -> str:
    d = session.diagnosis
    later = "; ".join(f"line {e['line']}: {e['description']}" for e in session.state.pending_errors) or "none"
    return (
        "Here is the student's work and the diagnosis. The final answer is deliberately not given to you.\n\n"
        f"<question>\n{_esc(session.problem_statement)}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>\n\n"
        f"Diagnosis: verdict {d.verdict}; first broken line {d.first_error_line}; error type {d.error_type}; "
        f"misconception: {d.misconception or 'n/a'}.\n"
        f"What went wrong (teacher note): {_redact(session, d.what_went_wrong_internal)}\n"
        f"Lines that inherit the mistake: {d.lines_affected_downstream}\n"
        f"Separate later mistakes (deal with these only after the first is fixed): {later}\n"
        f"What the student did well: {d.what_student_did_well}"
    )


_TEMPLATES = {
    "english": {
        "LOCATE": "Let's look closely at {line}. Read it again slowly: does every sign and number follow from the line before it?",
        "FOCUS": "In {line}, which rule or operation did you use? Write it out in words.",
        "CONCEPT": "Let's test the rule you used in {line} with small numbers, like 1 and 2. Does it still work?",
        "PARALLEL_EXAMPLE": "Try the same kind of step on a smaller example first, then redo {line}.",
        "SHOW_STEP": "Here is {line} done correctly: {step}  Can you finish it and do the next step?",
        "SHOW_NEXT_STEP": "Now take the next small step after {line}. What operation comes next? Write just that one line.",
        "EXPLAIN_BACK": "That looks right! Can you explain in your own words why it works?",
        "CONTINUE": "Good. What is the next step? Write just one line.",
        "REDIRECT": "Let's get back to the question. What would you write next?",
        "ACKNOWLEDGE": "You're right, and thank you for checking. Let's carry on: what is the next step?",
        "DISCUSS_DISPUTE": "Let's check {line} together. Try putting small numbers into it: does it still hold?",
        "NEW_QUESTION": "That looks like a new question. Tap \"New question\" to upload it, or let's finish this one first.",
        "_": "Let's take the next small step. What would you write next?",
    },
    "hinglish": {
        "LOCATE": "Chalo {line} ko dhyaan se dobara dekhte hain. Kya har sign aur number pichhli line se match karta hai?",
        "FOCUS": "{line} mein tumne kaunsa rule ya operation use kiya? Words mein likho.",
        "CONCEPT": "Jo rule tumne {line} mein use kiya, use chhote numbers (jaise 1 aur 2) se test karo. Kya woh sahi aata hai?",
        "PARALLEL_EXAMPLE": "Pehle isi tarah ka ek chhota example try karo, phir {line} dobara karo.",
        "SHOW_STEP": "Yeh raha {line} sahi tarah se: {step}  Ab ise complete karo aur agla step likho?",
        "SHOW_NEXT_STEP": "{line} ke baad agla chhota step kya hoga? Sirf woh ek line likho.",
        "EXPLAIN_BACK": "Yeh sahi lag raha hai! Apne words mein batao, yeh kyun kaam karta hai?",
        "CONTINUE": "Badhiya. Agla step kya hai? Sirf ek line likho.",
        "REDIRECT": "Chalo question par wapas aate hain. Agla step kya likhoge?",
        "ACKNOWLEDGE": "Tum sahi ho, check karne ke liye thanks. Chalo aage badhte hain: agla step kya hai?",
        "DISCUSS_DISPUTE": "Chalo {line} ko saath mein check karte hain. Chhote numbers daal ke dekho: kya yeh sahi rehta hai?",
        "NEW_QUESTION": "Yeh naya question lag raha hai. \"New question\" dabao aur upload karo, ya pehle yeh wala khatam karein.",
        "_": "Chalo agla chhota step lete hain. Tum aage kya likhoge?",
    },
    "hindi": {
        "LOCATE": "चलो {line} को ध्यान से फिर से देखते हैं। क्या हर चिह्न और संख्या पिछली लाइन से मेल खाती है?",
        "FOCUS": "{line} में आपने कौन-सा नियम या operation इस्तेमाल किया? उसे शब्दों में लिखिए।",
        "CONCEPT": "{line} वाले नियम को छोटी संख्याओं (जैसे 1 और 2) से जाँचिए। क्या वह सही बैठता है?",
        "PARALLEL_EXAMPLE": "पहले इसी तरह का एक छोटा उदाहरण हल कीजिए, फिर {line} दोबारा कीजिए।",
        "SHOW_STEP": "यह रहा {line} सही रूप में: {step}  क्या आप इसे पूरा करके अगला step लिख सकते हैं?",
        "SHOW_NEXT_STEP": "{line} के बाद अगला छोटा step क्या होगा? सिर्फ़ वही एक लाइन लिखिए।",
        "EXPLAIN_BACK": "यह सही लग रहा है! अपने शब्दों में बताइए, यह क्यों काम करता है?",
        "CONTINUE": "बहुत अच्छे। अगला step क्या है? सिर्फ़ एक लाइन लिखिए।",
        "REDIRECT": "चलिए सवाल पर वापस आते हैं। आप आगे क्या लिखेंगे?",
        "ACKNOWLEDGE": "आप सही हैं, जाँचने के लिए धन्यवाद। चलिए आगे बढ़ते हैं: अगला step क्या है?",
        "DISCUSS_DISPUTE": "चलिए {line} को साथ में जाँचते हैं। छोटी संख्याएँ रखकर देखिए: क्या यह सही रहता है?",
        "NEW_QUESTION": "यह नया सवाल लगता है। \"New question\" दबाकर इसे अपलोड कीजिए, या पहले यह वाला पूरा करें।",
        "_": "चलिए अगला छोटा step लेते हैं। आप आगे क्या लिखेंगे?",
    },
}


def _template(session: Session, move: str) -> str:
    """Safe fallback if the model keeps leaking. Plain, never gives the answer away, but
    SHOW_STEP still shows the (answer-free) corrected line so the top rung is never empty."""
    st = session.state
    d = session.diagnosis
    lang = session.language if session.language in _TEMPLATES else "english"
    line = {"english": f"line {st.focus_line}", "hinglish": f"line {st.focus_line}", "hindi": f"लाइन {st.focus_line}"}[lang] if st.focus_line else (
        {"english": "your last step", "hinglish": "tumhara last step", "hindi": "आपका पिछला step"}[lang]
    )
    step = ""
    if move == "SHOW_STEP" and d is not None and d.corrected_step_hint:
        # Show the hint only if it provably does not contain the final answer.
        if not contains_answer_literally(d.corrected_step_hint, _answers(session)):
            step = f"${d.corrected_step_hint}$"
    tpl = _TEMPLATES[lang].get(move)
    if move == "SHOW_STEP" and not step:
        tpl = _TEMPLATES[lang]["SHOW_NEXT_STEP"]
    return (tpl or _TEMPLATES[lang]["_"]).format(line=line, step=step)


def _tutor_turn(session: Session, move: str, note: str = "") -> str:
    """Generate the tutor's message for `move` (state already updated). Does not touch history."""
    messages: List[Dict[str, Any]] = [{"role": "user", "content": _tutor_context(session)}]
    for h in session.history:
        if h["role"] == "tutor":
            messages.append({"role": "assistant", "content": h["text"]})
        else:
            messages.append({"role": "user", "content": f"<student_message>\n{_esc(h['text'])}\n</student_message>"})
    if messages[-1]["role"] == "assistant":
        messages.append({"role": "user", "content": "(The student is waiting for your next message.)"})
    instructions = _turn_instructions(session, move, note)
    llm = get_llm()

    st = session.state
    answer_may_be_shown = st.stage in ("done", "correct") or move in ANSWER_ALLOWED_MOVES
    step_may_be_shown = st.step_shown_ever or st.step_revealed or move == "SHOW_STEP"
    answers = [] if answer_may_be_shown else _answers(session)
    corrected = "" if step_may_be_shown else (session.diagnosis.corrected_step if session.diagnosis else "")
    photo_ctx = _photo_context(session)
    if move == "SHOW_STEP" and session.diagnosis and session.diagnosis.corrected_step_hint:
        photo_ctx.append(session.diagnosis.corrected_step_hint)  # the hint itself is allowed

    leak = None
    for attempt in range(2):
        extra = "" if attempt == 0 else (
            f"\nYour previous draft was rejected because it {leak}. "
            "Rewrite the message for the same move. Do not work out, evaluate or split into cases anything the student has "
            "not written yet, and do not state any value it would give: ask the student to do that step. If you used an "
            "example, choose different numbers that do not appear in the student's question or work."
        )
        reply = llm.text(
            system=TUTOR_SYSTEM,
            messages=messages + [{"role": "system", "content": instructions + extra}],
            model=settings.chat_model,
            effort=settings.tutor_effort,
            timeout=60.0,
        )
        if answer_may_be_shown and not corrected:
            return reply
        leak = find_leak(reply, answers, photo_ctx, _student_texts(session), corrected, step_may_be_shown)
        if not leak:
            return reply
        log.warning("leak guard tripped (%s), attempt %d", leak, attempt + 1)
    return _template(session, move)


def handle_student_message(session: Session, text: str, image: Optional[ProcessedImage]) -> Dict[str, Any]:
    st = session.state
    if st.stage in ("awaiting_confirm", "not_gradable"):
        raise LLMError("Please confirm your work first (or upload a new photo).", 409)
    if session.turns >= settings.max_turns_per_session:
        msg = (
            "We've been at this for a while. Take a short break, then try the question again from the start. "
            "If you're still stuck, show this line to your teacher."
        )
        return {"message": msg, "state": public_state(session), "diagnosis": public_diagnosis(session), "move": ""}

    # The whole turn is atomic: snapshot, and roll back if a model call fails,
    # so a retry does not skip a rung or lose a turn.
    saved_state = copy.deepcopy(session.state)
    saved_history_len = len(session.history)
    try:
        check = _check_turn(session, text, image)
        answer_match = None
        if check.student_answer and session.diagnosis and session.diagnosis.reference_answer:
            res = run_check(
                "compare_answers",
                {"student_answer": [a.model_dump() for a in check.student_answer], "reference_answer": _answers(session)},
            )
            if res.get("ok"):
                answer_match = res["result"].get("matches")
        session.history.append({"role": "student", "text": text if text else "(sent a photo)", "move": ""})
        new_state, move, note = decide(st, check, answer_match)
        session.state = new_state
        reply = _tutor_turn(session, move, note)
    except Exception:
        session.state = saved_state
        del session.history[saved_history_len:]
        raise
    session.history.append({"role": "tutor", "text": reply, "move": move})
    session.turns += 1
    return {"message": reply, "state": public_state(session), "diagnosis": public_diagnosis(session)}


def change_language(session: Session, language: str) -> None:
    session.language = language
