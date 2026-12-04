from app.schemas import TurnCheck
from app.store import TutorState
from app.tutor import decide


def chk(**kw):
    base = dict(student_intent="attempted_fix", fix_status="incorrect", reached_final_answer=False, student_answer=[],
                new_error_introduced=False, new_error_description="", understanding_evidence="unclear",
                private_note_for_tutor="", next_focus_line_text="")
    base.update(kw)
    return TurnCheck(**base)


def fixing():
    return TutorState(stage="fixing", rung=0, focus_line=4, focus_text="x = (−5 ± 1)/2")


def test_confused_student_climbs_one_rung_at_a_time_and_never_past_show_step():
    st = fixing()
    moves = []
    for _ in range(6):
        st, move, _ = decide(st, chk(student_intent="says_confused", fix_status="not_attempted"), None)
        moves.append(move)
    assert moves[:4] == ["FOCUS", "CONCEPT", "PARALLEL_EXAMPLE", "SHOW_STEP"]
    assert st.step_revealed is True
    assert "SHOW_STEP" not in moves[4:]  # never re-shown; moves on to next-step help


def test_quick_student_fix_with_reason_goes_to_continue():
    st, move, _ = decide(fixing(), chk(fix_status="correct", understanding_evidence="explained_why"), None)
    assert (st.stage, move) == ("continue", "CONTINUE")


def test_guess_triggers_explain_back():
    st, move, _ = decide(fixing(), chk(fix_status="correct", understanding_evidence="guessed"), None)
    assert (st.stage, move) == ("explain_back", "EXPLAIN_BACK")


def test_answer_match_finishes_even_if_checker_unsure():
    st, move, _ = decide(fixing(), chk(fix_status="correct"), True)
    assert (st.stage, move) == ("done", "DONE")


def test_sympy_veto_on_false_finish():
    st, move, _ = decide(fixing(), chk(fix_status="correct", reached_final_answer=True), False)
    assert st.stage != "done"


def test_off_topic_does_not_escalate():
    st, move, _ = decide(fixing(), chk(student_intent="off_topic", fix_status="not_attempted"), None)
    assert (st.rung, move) == (0, "REDIRECT")


def test_asking_for_answer_escalates_but_does_not_skip():
    st, move, _ = decide(fixing(), chk(student_intent="asks_for_answer", fix_status="not_attempted"), None)
    assert (st.rung, move) == (1, "FOCUS")


def test_concept_question_jumps_to_concept():
    st, move, _ = decide(fixing(), chk(student_intent="question_about_concept", fix_status="not_attempted"), None)
    assert (st.rung, move) == (2, "CONCEPT")


def test_partial_needs_two_tries_to_escalate():
    st, _, _ = decide(fixing(), chk(fix_status="partially_correct"), None)
    assert st.rung == 0
    st, _, _ = decide(st, chk(fix_status="partially_correct"), None)
    assert st.rung == 1


def test_new_error_in_continue_restarts_ladder():
    st = TutorState(stage="continue", rung=3, focus_line=4)
    st, move, _ = decide(st, chk(new_error_introduced=True, new_error_description="sign of 6/2"), None)
    assert (st.stage, st.rung, move) == ("fixing", 0, "LOCATE")


def test_done_stage_is_terminal():
    st = TutorState(stage="done")
    st, move, _ = decide(st, chk(), None)
    assert move == "FOLLOWUP"


# ---- regressions from the stress test -------------------------------------


def test_textbook_answer_alone_does_not_finish_the_problem():
    # F11: typing the final answer without fixing the flagged line -> explain back first
    st, move, _ = decide(fixing(), chk(fix_status="not_attempted", reached_final_answer=True), True)
    assert (st.stage, move) == ("explain_back", "EXPLAIN_BACK")
    st, move, _ = decide(st, chk(student_intent="explanation", fix_status="correct", understanding_evidence="explained_why"), None)
    assert (st.stage, move) == ("done", "DONE")


def test_checker_alone_cannot_finish_with_a_wrong_fix():
    # F12: reached_final_answer from the checker but SymPy unsure and fix incorrect -> not done
    st, move, _ = decide(fixing(), chk(fix_status="incorrect", reached_final_answer=True), None)
    assert st.stage != "done"


def test_confused_student_eventually_gets_a_worked_solution():
    # F13: no infinite SHOW_NEXT_STEP loop
    st = fixing()
    moves = []
    for _ in range(14):
        st, move, _ = decide(st, chk(student_intent="says_confused", fix_status="not_attempted"), None)
        moves.append(move)
        if st.stage == "done":
            break
    assert moves[-1] == "WORKED_SOLUTION" and st.stage == "done" and st.solved_by_student is False
    assert moves.count("SHOW_NEXT_STEP") <= 2


def test_explain_back_notices_a_new_error():
    # F22
    st = TutorState(stage="explain_back", focus_line=4)
    st, move, _ = decide(st, chk(new_error_introduced=True, new_error_description="sign"), None)
    assert (st.stage, move) == ("fixing", "LOCATE")


def test_step_shown_ever_survives_a_new_error():
    # F15: re-quoting the already revealed line must stay allowed
    st = fixing()
    for _ in range(4):
        st, move, _ = decide(st, chk(student_intent="says_confused", fix_status="not_attempted"), None)
    assert move == "SHOW_STEP" and st.step_shown_ever
    st, move, _ = decide(st, chk(new_error_introduced=True, new_error_description="arithmetic"), None)
    assert st.step_shown_ever and not st.step_revealed


def test_concept_question_at_high_rung_gets_concept():
    # F23
    st = fixing()
    st.rung = 3
    st, move, _ = decide(st, chk(student_intent="question_about_concept", fix_status="not_attempted"), None)
    assert move == "CONCEPT"


def test_dispute_is_discussed_not_escalated_and_acknowledged_when_right():
    st, move, _ = decide(fixing(), chk(student_intent="disputes_diagnosis", fix_status="incorrect"), None)
    assert (move, st.rung) == ("DISCUSS_DISPUTE", 0)
    st, move, _ = decide(fixing(), chk(student_intent="disputes_diagnosis", fix_status="correct"), None)
    assert (move, st.stage) == ("ACKNOWLEDGE", "continue")


def test_new_question_does_not_escalate():
    st, move, _ = decide(fixing(), chk(student_intent="new_question", fix_status="not_attempted"), None)
    assert (move, st.rung) == ("NEW_QUESTION", 0)


def test_pending_independent_error_is_handled_after_the_first():
    st = fixing()
    st.pending_errors = [{"line": 6, "description": "arithmetic slip"}]
    st, move, _ = decide(st, chk(fix_status="correct", understanding_evidence="explained_why"), None)
    assert (st.stage, st.focus_line, move) == ("fixing", 6, "LOCATE")


def test_partial_count_resets_on_incorrect():
    st, _, _ = decide(fixing(), chk(fix_status="partially_correct"), None)
    st, _, _ = decide(st, chk(fix_status="incorrect"), None)
    assert st.partial_count == 0


def test_what_next_after_a_fix_explains_the_next_step_once_then_escalates():
    st, move, _ = decide(fixing(), chk(student_intent="attempted_fix", fix_status="correct", understanding_evidence="explained_why"), None)
    assert (st.stage, move) == ("continue", "CONTINUE")
    st, move, note = decide(st, chk(student_intent="asks_what_next", fix_status="not_attempted"), None)
    assert move == "CONTINUE" and st.continue_rung == 0 and "what to do next" in note
    st, move, _ = decide(st, chk(student_intent="asks_what_next", fix_status="not_attempted"), None)
    assert move == "FOCUS" and st.continue_rung == 1  # asking again without trying: help more
    st, move, _ = decide(st, chk(student_intent="attempted_fix", fix_status="correct"), None)
    assert move == "CONTINUE" and not st.what_next_asked  # progress resets it for the next step
