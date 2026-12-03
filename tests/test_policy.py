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
