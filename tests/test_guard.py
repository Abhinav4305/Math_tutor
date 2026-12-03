from app.guard import find_leak

CTX = ["Solve x² − 5x + 6 = 0", "a = 1, b = −5, c = 6", "x = −2 or x = −3"]


def test_states_answer():
    assert find_leak("So $x = 3$ is one root.", ["2", "3"], CTX)


def test_latex_frac_answer():
    assert find_leak("You get $x=\\frac{5}{2}$", ["5/2"], ["Solve 2x = 5 + 0"] )


def test_quoting_student_is_not_a_leak():
    assert find_leak("In line 6 you wrote x = −3. Check the sign.", ["2", "3"], CTX) is None


def test_number_in_question_is_not_a_leak():
    # 6 is in the question, so mentioning it is fine even if 6 were the answer
    assert find_leak("What is 6 divided by 2?", ["6"], CTX) is None


def test_bare_new_number_is_a_leak():
    assert find_leak("The term you want is 39.", ["39"], ["Find the 10th term of 3, 7, 11"])


def test_corrected_step_hidden_until_allowed():
    step = "x = (5 ± 1) / 2"
    msg = "It should be $x = (5 ± 1) / 2$."
    assert find_leak(msg, [], CTX, corrected_step=step, step_may_be_shown=False)
    assert find_leak(msg, [], CTX, corrected_step=step, step_may_be_shown=True) is None
