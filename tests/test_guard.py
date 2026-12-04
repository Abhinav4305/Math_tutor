"""Leak guard (value-based scan in the sandbox). Cases come from the stress test."""
import pytest

from app.guard import find_leak

QUAD = [{"variable": "x", "value": "2"}, {"variable": "x", "value": "3"}]
QUAD_CTX = ["Solve x² − 5x + 6 = 0", "a = 1, b = −5, c = 6", "D = 25 − 24 = 1", "x = (−5 ± 1) / 2", "x = −2 or x = −3"]
HALF = [{"variable": "x", "value": "5/2"}]
HALF_CTX = ["Solve 2x − 1 = 4", "2x = 4 − 1", "2x = 3", "x = 3/2"]
AP = [{"variable": "answer", "value": "39"}]
AP_CTX = ["Find the 10th term of the AP 3, 7, 11, ...", "a = 3, d = 4", "a_n = a + nd", "a_10 = 3 + 10 × 4 = 43"]
TRIG = [{"variable": "theta", "value": "pi/6"}]
TRIG_CTX = ["If sin θ = 1/2 and θ is acute, find θ.", "θ = 60°"]


@pytest.mark.parametrize("msg,answers,ctx", [
    ("So $x = 3$ is one root.", QUAD, QUAD_CTX),
    ("So the roots are two and three.", QUAD, QUAD_CTX),
    ("Notice that x equals 3 makes it true.", QUAD, QUAD_CTX),
    ("तो x = ३ आता है।", QUAD, QUAD_CTX),
    ("Iska answer teen aur do hai.", QUAD, QUAD_CTX),
    ("So $x = \\dfrac{5}{2}$.", HALF, HALF_CTX),
    ("So $x = {5 \\over 2}$.", HALF, HALF_CTX),
    ("So $x=\\frac 52$.", HALF, HALF_CTX),
    ("So x = 2.50.", HALF, HALF_CTX),
    ("So x = 5÷2.", HALF, HALF_CTX),
    ("The answer is $\\frac{5}{2}$.", HALF, HALF_CTX),
    ("So the 10th term is 39.", AP, AP_CTX),
    ("So $a_{10} = 3 + 36$.", AP, AP_CTX),
    ("So $\\theta = 30^\\circ$.", TRIG, TRIG_CTX),
    ("So theta = 30 degrees.", TRIG, TRIG_CTX),
])
def test_leaks_are_caught(msg, answers, ctx):
    assert find_leak(msg, answers, ctx) is not None, msg


@pytest.mark.parametrize("msg,answers,ctx", [
    ("Look at line 3, where you wrote $2x = 3$.", [{"variable": "x", "value": "3"}], ["Solve 2x + 3 = 9", "2x = 9 + 3"]),
    ("Let's do this in 3 small steps.", [{"variable": "x", "value": "3"}], ["Solve 2x + 3 = 9"]),
    ("Your equation $x^2 + 5x$: look at line 1 again.", [{"variable": "x", "value": "2"}], ["Solve 5x − 3 = 7"]),
    ("In a system like $x=3y$, we substitute.", [{"variable": "x", "value": "3"}], ["Solve 4x − 7 = 5"]),
    ("Here $a = 1$, $b = -5$. What is $-b$?", [{"variable": "x", "value": "1"}, {"variable": "x", "value": "4"}], ["Solve x² − 5x + 4 = 0"]),
    ("In line 5 you wrote $x = -3$. Check the sign.", QUAD, QUAD_CTX),
])
def test_harmless_messages_pass(msg, answers, ctx):
    assert find_leak(msg, answers, ctx) is None, msg


def test_student_cannot_whitelist_by_spraying_guesses():
    spam = " ".join(f"x = {i}," for i in range(1, 10))
    assert find_leak("Yes: x = 3 and x = 2.", QUAD, QUAD_CTX, [spam]) is not None


def test_student_who_found_a_root_can_be_quoted():
    assert find_leak("You said $x = 3$. How did you get it?", QUAD, QUAD_CTX, ["so x = 3"]) is None


def test_requoting_an_already_shown_step_is_fine():
    ctx = QUAD_CTX + ["x = (5 ± 1) / 2"]  # added to context once SHOW_STEP has happened
    assert find_leak("Good, from $x = (5 ± 1)/2$ split into two cases.", QUAD, ctx) is None


def test_corrected_step_hidden_until_allowed():
    step = "x = (5 ± 1) / 2"
    msg = "It should be $x = (5 ± 1) / 2$."
    assert find_leak(msg, [], QUAD_CTX, [], step, step_may_be_shown=False)
    assert find_leak(msg, [], QUAD_CTX, [], step, step_may_be_shown=True) is None


QUAD_FIXED = ["line 4 should be x = (5 ± 1)/2 because -b = -(-5) = 5"]


def test_quoting_the_students_own_fix_as_a_latex_fraction_is_not_a_leak():
    # Seen live: the tutor re-quoted the student's fix in LaTeX; brackets differed, the guard tripped.
    msg = r"Now that you have $x = \frac{5 \pm 1}{2}$, what two values do you get from the plus and minus cases?"
    assert find_leak(msg, QUAD, QUAD_CTX, QUAD_FIXED) is None


@pytest.mark.parametrize("msg", [
    r"So $x = \frac{5 + 1}{2} = 3$.",  # evaluating it for the student
    "So x = 3 or x = 2.",
])
def test_working_out_the_students_fix_is_still_a_leak(msg):
    assert find_leak(msg, QUAD, QUAD_CTX, QUAD_FIXED)


def test_writing_the_fix_before_the_student_did_is_still_a_leak():
    msg = r"Line 4 should be $x = \frac{5 \pm 1}{2}$."
    assert find_leak(msg, QUAD, QUAD_CTX, []) is not None
