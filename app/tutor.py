"""The tutoring pipeline.

  read_photos()     photo(s) -> verbatim transcript              [READER, vision]
  confirm_and_diagnose()  confirmed transcript -> diagnosis       [DIAGNOSER]
                          + SymPy cross-check, one re-diagnosis on conflict
  handle_student_message()  each chat turn:
        CHECKER assesses the reply      (knows the answer, structured output)
        SymPy compares any stated final answer
        decide()  deterministic policy picks the next teaching move
        TUTOR writes the message        (never sees the final answer)
        leak guard, then one regeneration or a safe template

The hint ladder (LOCATE -> FOCUS -> CONCEPT -> PARALLEL_EXAMPLE -> SHOW_STEP)
is decided by plain Python in `decide()`, not by the model, so behaviour is
predictable, testable and explainable.
"""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .config import settings
from .guard import find_leak
from .images import ProcessedImage
from .llm import LLMError, get_llm
from .prompts import CHECKER_SYSTEM, DIAGNOSER_SYSTEM, READER_SYSTEM, TUTOR_SYSTEM, language_label
from .schemas import ConfirmRequest, Diagnosis, ReadResult, TurnCheck
from .store import Session, TutorState
from .verifier import run_check

log = logging.getLogger("seekho.tutor")

RUNG_MOVES = ["LOCATE", "FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_STEP"]
CONTINUE_MOVES = ["CONTINUE", "FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_NEXT_STEP"]

ERROR_TYPE_LABELS = {
    "careless_slip": "Small slip",
    "conceptual": "Concept to revisit",
    "copied_question_wrong": "Question copied differently",
    "wrong_method": "Method needs a rethink",
    "incomplete": "Not finished yet",
    "none": "",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _image_block(img: ProcessedImage) -> Dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(img.jpeg_bytes).decode()},
    }


def _transcript(lines: List[Dict[str, Any]]) -> str:
    out = []
    for ln in lines:
        mark = "  [crossed out]" if ln.get("crossed_out") else ""
        out.append(f"Line {ln['n']}: {ln['text']}{mark}")
    return "\n".join(out) if out else "(no working written)"


def _line_text(session: Session, n: Optional[int]) -> str:
    for ln in session.lines:
        if ln["n"] == n:
            return ln["text"]
    return ""


def _student_context_texts(session: Session) -> List[str]:
    texts = [session.problem_statement] + [ln["text"] for ln in session.lines]
    texts += [h["text"] for h in session.history if h["role"] == "student"]
    return texts


# ---------------------------------------------------------------------------
# Stage 1: read
# ---------------------------------------------------------------------------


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
        effort="medium",
    )
    # Sanitise model-supplied geometry so the UI never draws outside the photo.
    for ln in result.lines:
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
        f"<question>\n{session.problem_statement or '(no question provided)'}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>"
    )
    if extra_note:
        body += (
            "\n\nAn independent symbolic (SymPy) check of your previous diagnosis raised these points. "
            "Re-examine the work carefully. The symbolic check can be wrong if a line was mis-labelled, "
            "so decide on the mathematics, not on the check alone:\n" + extra_note
        )
    return get_llm().parse(
        system=DIAGNOSER_SYSTEM,
        messages=[{"role": "user", "content": body}],
        output_model=Diagnosis,
        model=settings.model,
        effort="high",
    )


def _verify(diag: Diagnosis) -> Dict[str, Any]:
    payload = {
        "question_sympy": diag.question_sympy.model_dump(),
        "reference_answer": [a.model_dump() for a in diag.reference_answer],
        "student_final_answer": [a.model_dump() for a in diag.student_final_answer],
        "step_sympy": [s.model_dump() for s in diag.step_sympy],
    }
    res = run_check("verify_diagnosis", payload)
    return res.get("result", {}) if res.get("ok") else {"unavailable": res.get("error", "unknown")}


def _conflicts(diag: Diagnosis, ver: Dict[str, Any], line_numbers: List[int]) -> List[str]:
    if not ver or "unavailable" in ver:
        return []
    out = []
    if ver.get("reference_verified") is False:
        out.append(
            f"- Your reference answer does not satisfy the question's equation(s). SymPy's solution set: {ver.get('question_solution_set')}."
        )
    ref_ok = ver.get("reference_verified") is True
    sym_first = ver.get("sympy_first_error_line")
    detail = next((c["detail"] for c in ver.get("line_checks", []) if c.get("n") == sym_first), "")
    if diag.verdict == "correct":
        if ref_ok and ver.get("student_matches_reference") is False:
            out.append("- You marked the attempt correct, but the student's final answer does not match the verified answer.")
        if sym_first is not None:
            out.append(f"- You marked the attempt correct, but SymPy found line {sym_first} inconsistent: {detail}.")
    if diag.verdict == "error":
        if diag.first_error_line is not None and diag.first_error_line not in line_numbers:
            out.append(f"- first_error_line {diag.first_error_line} is not one of the student's line numbers {line_numbers}.")
        if sym_first is not None and diag.first_error_line is not None and sym_first < diag.first_error_line:
            out.append(f"- SymPy found an earlier inconsistent line: line {sym_first} ({detail}). Is the first error earlier than line {diag.first_error_line}?")
        no_line_errors = all(c.get("status") != "error" for c in ver.get("line_checks", []))
        checked = sum(1 for c in ver.get("line_checks", []) if c.get("status") == "ok")
        if ref_ok and ver.get("student_matches_reference") is True and no_line_errors and checked >= 2 and diag.confidence != "high":
            out.append("- SymPy found every checkable line consistent and the final answer correct. Make sure the error you found is real and not a different valid method.")
    return out


def _public_checks(ver: Dict[str, Any], diag: Diagnosis) -> Dict[str, Any]:
    if not ver or "unavailable" in ver:
        return {"symbolic_check": "unavailable"}
    checked = [c for c in ver.get("line_checks", []) if c.get("status") in ("ok", "error")]
    sym_first = ver.get("sympy_first_error_line")
    if not checked and ver.get("reference_verified") is None:
        status = "not_applicable"
    elif diag.verdict == "error" and sym_first is not None and sym_first != diag.first_error_line:
        status = "partly_agrees"
    elif diag.verdict == "correct" and (sym_first is not None or ver.get("student_matches_reference") is False):
        status = "disagrees"
    else:
        status = "agrees"
    return {
        "symbolic_check": status,
        "lines_checked": len(checked),
        "answer_verified": ver.get("reference_verified"),
    }


def confirm_and_diagnose(session: Session, req: ConfirmRequest) -> Dict[str, Any]:
    session.problem_statement = req.problem_statement.strip()
    seen = set()
    lines = []
    for ln in sorted(req.lines, key=lambda x: x.n):
        text = ln.text.strip()
        if not text or ln.n in seen:
            continue
        seen.add(ln.n)
        lines.append({"n": ln.n, "text": text, "crossed_out": ln.crossed_out})
    session.lines = lines
    session.history = []
    session.state = TutorState()

    if not session.problem_statement and not lines:
        return _not_gradable(session, "I couldn't find a question or any working. Please upload a photo that shows both.")
    if not lines:
        # A question with no attempt: nothing to diagnose; nudge the student to try first.
        return _not_gradable(
            session,
            "I can see the question but no working yet. Try the first step on paper, then upload a photo. I'll help from wherever you get stuck.",
        )

    diag = _diagnose(session)
    ver = _verify(diag)
    session.diagnosis_attempts.append({"diagnosis": diag.model_dump(), "verification": ver})
    conflicts = _conflicts(diag, ver, [ln["n"] for ln in lines])
    if conflicts:
        log.info("diagnosis conflicts, re-diagnosing: %s", conflicts)
        diag = _diagnose(session, extra_note="\n".join(conflicts))
        ver = _verify(diag)
        session.diagnosis_attempts.append({"diagnosis": diag.model_dump(), "verification": ver, "after_conflicts": conflicts})

    # Guard against an out-of-range line number from the model.
    line_numbers = [ln["n"] for ln in lines]
    if diag.verdict in ("error", "incomplete") and diag.first_error_line not in line_numbers:
        sym_first = ver.get("sympy_first_error_line") if isinstance(ver, dict) else None
        diag.first_error_line = sym_first if sym_first in line_numbers else line_numbers[-1]

    session.diagnosis = diag
    session.verification = ver

    if diag.verdict == "not_gradable":
        return _not_gradable(session, diag.not_gradable_reason or "I couldn't grade this one. Please check the question and try again.")

    st = session.state
    if diag.verdict == "correct":
        st.stage = "correct"
        move = "CORRECT"
    elif diag.verdict == "incomplete":
        st.stage = "continue"
        st.focus_line = diag.first_error_line
        st.focus_text = _line_text(session, st.focus_line)
        move = "CONTINUE"
    else:
        st.stage = "fixing"
        st.rung = 0
        st.focus_line = diag.first_error_line
        st.focus_text = _line_text(session, st.focus_line)
        move = "LOCATE"

    reply = _tutor_turn(session, move, note="This is your opening message: the student has just seen the highlighted line.")
    return {"diagnosis": public_diagnosis(session), "message": reply, "state": public_state(session)}


def _not_gradable(session: Session, reason: str) -> Dict[str, Any]:
    session.state.stage = "not_gradable"
    session.history.append({"role": "tutor", "text": reason})
    return {
        "diagnosis": {"verdict": "not_gradable", "reason": reason},
        "message": reason,
        "state": public_state(session),
    }


def public_diagnosis(session: Session) -> Dict[str, Any]:
    """What the browser may see. Never includes the answer or the corrected step
    (a student could read the network tab)."""
    d = session.diagnosis
    if d is None:
        return {}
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
        "checks": _public_checks(session.verification, d),
        "rediagnosed": len(session.diagnosis_attempts) > 1,
    }
    if session.state.stage in ("done", "correct"):
        out["takeaway_rule"] = d.takeaway_rule
    return out


def public_state(session: Session) -> Dict[str, Any]:
    st = session.state
    return {
        "stage": st.stage,
        "rung": st.rung,
        "move": st.last_move,
        "step_revealed": st.step_revealed,
        "stuck_turns": st.stuck_turns,
        "turns": session.turns,
        "language": session.language,
        "takeaway_rule": session.diagnosis.takeaway_rule if session.diagnosis and st.stage in ("done", "correct") else None,
    }


# ---------------------------------------------------------------------------
# Stage 3: chat turns
# ---------------------------------------------------------------------------


def _check_turn(session: Session, text: str, image: Optional[ProcessedImage]) -> TurnCheck:
    d = session.diagnosis
    st = session.state
    recent = session.history[-8:]
    convo = "\n".join(f"{'TUTOR' if h['role'] == 'tutor' else 'STUDENT'}: {h['text']}" for h in recent)
    focus = (
        f"Fixing line {st.focus_line}: \"{st.focus_text}\"" if st.stage == "fixing"
        else "Explaining why their fix of the line is right" if st.stage == "explain_back"
        else "Continuing the solution after the fixed line" if st.stage == "continue"
        else "Discussing their finished solution"
    )
    body = (
        f"<question>\n{session.problem_statement}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>\n\n"
        f"Diagnosis (private): first broken line {d.first_error_line}; error type {d.error_type}; "
        f"misconception: {d.misconception}\nWhat went wrong: {d.what_went_wrong_internal}\n"
        f"Corrected version of that line: {d.corrected_step}\n"
        f"Reference solution: {json.dumps(d.reference_solution_steps, ensure_ascii=False)}\n"
        f"Final answer: {d.reference_final_answer}\n\n"
        f"Current stage: {st.stage}. CURRENT FOCUS: {focus}\n\n"
        f"Recent conversation:\n{convo}\n\n"
        f"<student_message>\n{text or '(no text)'}\n</student_message>"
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
        effort="low",
    )


def decide(st: TutorState, check: TurnCheck, answer_match: Optional[bool]) -> Tuple[TutorState, str, str]:
    """Pure policy: (state, assessment) -> (new state, move, note for the tutor).

    Escalate one rung per non-progress turn. Never skip rungs. Never escalate
    for off-topic chatter or a genuine concept question. Ask "why" when a
    fix looks like a guess.
    """
    st = TutorState(**asdict(st))
    intent = check.student_intent
    note = check.private_note_for_tutor

    finished = answer_match is True or (check.reached_final_answer and answer_match is not False)
    if st.stage in ("done", "correct"):
        st.last_move = "FOLLOWUP"
        return st, "FOLLOWUP", note
    if finished and not check.new_error_introduced:
        st.stage = "done"
        st.last_move = "DONE"
        return st, "DONE", note

    if intent == "off_topic":
        st.off_topic_count += 1
        st.last_move = "REDIRECT"
        return st, "REDIRECT", note

    if st.stage == "fixing":
        if intent == "question_about_concept" and check.fix_status != "correct":
            st.rung = max(st.rung, 2)
            move = RUNG_MOVES[st.rung] if st.rung < 4 else "CONCEPT"
            st.last_move = move
            return st, move, note + " The student asked a concept question: answer it directly and briefly first."
        if check.fix_status == "correct":
            st.partial_count = 0
            if check.understanding_evidence == "explained_why":
                st.stage, st.continue_rung = "continue", 0
                st.next_step_hint = check.next_focus_line_text
                st.last_move = "CONTINUE"
                return st, "CONTINUE", note
            st.stage = "explain_back"
            st.last_move = "EXPLAIN_BACK"
            return st, "EXPLAIN_BACK", note
        if check.fix_status == "partially_correct":
            st.partial_count += 1
            if st.partial_count >= 2:
                st.partial_count = 0
                st.rung = min(st.rung + 1, 4)
            st.stuck_turns += 1
        else:
            st.rung = min(st.rung + 1, 4)
            st.stuck_turns += 1
        move = RUNG_MOVES[st.rung]
        if move == "SHOW_STEP":
            if st.step_revealed:
                # Already shown and still stuck: move on to the next step with maximum support.
                st.stage, st.continue_rung = "continue", 1
                move = "FOCUS"
                note += " The corrected line has already been shown; help them take the NEXT step with a concrete hint."
            else:
                st.step_revealed = True
                st.stage, st.continue_rung = "continue", 0
                st.next_step_hint = ""
        st.last_move = move
        return st, move, note

    if st.stage == "explain_back":
        st.stage, st.continue_rung = "continue", 0
        st.next_step_hint = check.next_focus_line_text
        if check.understanding_evidence == "explained_why":
            st.last_move = "CONTINUE"
            return st, "CONTINUE", note
        st.last_move = "CONCEPT"
        return st, "CONCEPT", note + " The student fixed the line but could not explain why. Explain the reason in two sentences, then ask them to carry on to the next step."

    # stage == "continue"
    if check.new_error_introduced:
        st.stage, st.rung, st.focus_line = "fixing", 0, None
        st.focus_text = check.new_error_description
        st.step_revealed = False
        st.stuck_turns += 1
        st.last_move = "LOCATE"
        return st, "LOCATE", note + " This is a NEW mistake in the student's latest reply (not in the photo). Point at it in their message."
    st.next_step_hint = check.next_focus_line_text or st.next_step_hint
    if check.fix_status in ("correct", "partially_correct") and intent in ("attempted_fix", "explanation", "other"):
        st.continue_rung = 0
        st.last_move = "CONTINUE"
        return st, "CONTINUE", note
    if intent == "question_about_concept":
        st.last_move = "CONCEPT"
        return st, "CONCEPT", note + " Answer their concept question briefly, then return to the next step."
    st.continue_rung = min(st.continue_rung + 1, 4)
    st.stuck_turns += 1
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
    if st.stage in ("fixing",) and st.focus_line is not None:
        parts.append(f"Focus: line {st.focus_line}, where the student wrote: {st.focus_text}")
    elif st.stage == "fixing" and st.focus_text:
        parts.append(f"Focus: the new mistake: {st.focus_text}")
    if move == "SHOW_STEP":
        if st.focus_line is not None:
            parts.append(f"Corrected line to show (line {st.focus_line}): {d.corrected_step}")
        else:
            parts.append(
                "The mistake is in the student's latest message, so no corrected line is given to you. "
                "Walk through that step with them one operation at a time, and leave the final arithmetic to them."
            )
    if move == "SHOW_NEXT_STEP":
        parts.append(
            f"Show the student how to set up the next step ({st.next_step_hint or 'the step after their last line'}), "
            "but let them compute the result themselves."
        )
    if st.stage == "continue" and move not in ("DONE", "FOLLOWUP"):
        last = session.lines[-1]["text"] if session.lines else ""
        parts.append(f"The student's last written line in the photo: {last}")
        if st.next_step_hint:
            parts.append(f"Next step for the student (in words): {st.next_step_hint}")
    if move == "DONE":
        parts.append(f"Takeaway rule to end with: {d.takeaway_rule}")
    if move == "CORRECT":
        parts.append(
            "The student's attempt is fully correct. Say so clearly in the first sentence and name one specific thing they did well. "
            "Then offer ONE optional quick challenge (e.g. check by substitution, or why a step works). Do not invent a mistake."
        )
    if move == "FOLLOWUP":
        parts.append("The problem is finished. Answer the student's follow-up briefly and kindly; you may now discuss the answer.")
    if d is not None and d.error_type == "careless_slip" and move == "LOCATE":
        parts.append("This is a careless slip: a light nudge is enough; do not lecture.")
    if d is not None and d.error_type == "copied_question_wrong" and move == "LOCATE":
        parts.append("The student copied the question differently from how it was given; ask them to compare line 1 with the question.")
    if note:
        parts.append(f"Assessment of the student's last reply (private): {note}")
    return "\n".join(parts)


def _tutor_context(session: Session) -> str:
    d = session.diagnosis
    later = "; ".join(f"line {e.line}: {e.description}" for e in d.other_independent_errors) or "none"
    return (
        "Here is the student's work and the diagnosis. The final answer is deliberately not given to you.\n\n"
        f"<question>\n{session.problem_statement}\n</question>\n\n"
        f"<student_work>\n{_transcript(session.lines)}\n</student_work>\n\n"
        f"Diagnosis: verdict {d.verdict}; first broken line {d.first_error_line}; error type {d.error_type}; "
        f"misconception: {d.misconception or 'n/a'}.\n"
        f"What went wrong (teacher note): {d.what_went_wrong_internal}\n"
        f"Lines that inherit the mistake: {d.lines_affected_downstream}\n"
        f"Separate later mistakes (deal with these only after the first is fixed): {later}\n"
        f"What the student did well: {d.what_student_did_well}"
    )


def _template(session: Session, move: str) -> str:
    """Safe fallback if the model keeps leaking. Plain, but never gives the answer away."""
    st = session.state
    line = f"line {st.focus_line}" if st.focus_line else "your last step"
    en = {
        "LOCATE": f"Let's look closely at {line}. Read it again slowly: does every sign and number match the line before it?",
        "FOCUS": f"In {line}, which rule or operation did you use? Write it out in words.",
        "CONCEPT": f"Let's check the rule you used in {line} with small numbers, like 1 and 2. Does it still work?",
        "PARALLEL_EXAMPLE": f"Try the same kind of step on a smaller example first, then redo {line}.",
        "SHOW_STEP": f"Let's redo {line} together, one operation at a time. What is the first thing you would write?",
    }
    hi = {
        "LOCATE": f"चलो {line} को ध्यान से फिर से देखते हैं। क्या हर चिह्न और संख्या पिछली लाइन से मेल खाती है?",
    }
    hing = {
        "LOCATE": f"Chalo {line} ko dhyaan se dobara dekhte hain. Kya har sign aur number pichhli line se match karta hai?",
    }
    table = {"hindi": hi, "hinglish": hing}.get(session.language, {})
    return table.get(move) or en.get(move) or "Let's take the next small step. What would you write next?"


def _tutor_turn(session: Session, move: str, note: str = "") -> str:
    messages: List[Dict[str, Any]] = [{"role": "user", "content": _tutor_context(session)}]
    for h in session.history:
        if h["role"] == "tutor":
            messages.append({"role": "assistant", "content": h["text"]})
        else:
            messages.append({"role": "user", "content": f"<student_message>\n{h['text']}\n</student_message>"})
    if messages[-1]["role"] == "assistant":
        # The API needs a user turn before the turn instructions.
        messages.append({"role": "user", "content": "(The student is waiting for your next message.)"})
    instructions = _turn_instructions(session, move, note)
    llm = get_llm()

    answer_may_be_shown = session.state.stage in ("done", "correct") or move in ("DONE", "CORRECT", "FOLLOWUP")
    step_may_be_shown = session.state.step_revealed or move == "SHOW_STEP"
    forms: List[str] = []
    if not answer_may_be_shown and session.diagnosis:
        forms = (session.verification or {}).get("answer_forms") or [a.value for a in session.diagnosis.reference_answer]
    corrected = "" if step_may_be_shown else (session.diagnosis.corrected_step if session.diagnosis else "")
    context = _student_context_texts(session)

    reply = ""
    for attempt in range(2):
        extra = "" if attempt == 0 else (
            f"\nYour previous draft {leak}. That gives the work away. Rewrite the message for the same move without it."
        )
        reply = llm.text(
            system=TUTOR_SYSTEM,
            messages=messages + [{"role": "system", "content": instructions + extra}],
            model=settings.chat_model,
            effort="low",
        )
        leak = find_leak(reply, forms, context, corrected, step_may_be_shown)
        if not leak:
            break
        log.warning("leak guard tripped (%s), attempt %d", leak, attempt + 1)
    else:
        reply = _template(session, move)

    session.state.last_move = move
    session.history.append({"role": "tutor", "text": reply})
    return reply


def handle_student_message(session: Session, text: str, image: Optional[ProcessedImage]) -> Dict[str, Any]:
    st = session.state
    if st.stage in ("awaiting_confirm", "not_gradable"):
        raise LLMError("Please confirm your work first (or upload a new photo).", 409)
    if session.turns >= settings.max_turns_per_session:
        msg = (
            "We've been at this for a while. Take a short break, then try the question again from the start. "
            "If you're still stuck, show this line to your teacher."
        )
        return {"message": msg, "state": public_state(session), "diagnosis": public_diagnosis(session)}

    session.turns += 1
    check = _check_turn(session, text, image)

    answer_match = None
    if check.student_answer and session.diagnosis and session.diagnosis.reference_answer:
        res = run_check(
            "compare_answers",
            {
                "student_answer": [a.model_dump() for a in check.student_answer],
                "reference_answer": [a.model_dump() for a in session.diagnosis.reference_answer],
            },
        )
        if res.get("ok"):
            answer_match = res["result"].get("matches")

    session.history.append({"role": "student", "text": text if text else "(sent a photo)"})
    new_state, move, note = decide(st, check, answer_match)
    session.state = new_state
    reply = _tutor_turn(session, move, note)
    return {"message": reply, "state": public_state(session), "diagnosis": public_diagnosis(session)}


def change_language(session: Session, language: str) -> None:
    session.language = language
