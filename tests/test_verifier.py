"""SymPy cross-checks, including hostile input. Runs the real sandboxed child process."""
import time

from app.verifier import run_check
from app.verifier_core import UnsafeExpression, safe_parse

import pytest


def verify(**payload):
    res = run_check("verify_diagnosis", payload, timeout=10)
    assert res["ok"], res
    return res["result"]


def test_quadratic_sign_slip_detected_and_reference_verified():
    r = verify(
        question_sympy={"equations": ["x^2 - 5x + 6 = 0"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "2"}, {"variable": "x", "value": "3"}],
        student_final_answer=[{"variable": "x", "value": "-2"}, {"variable": "x", "value": "-3"}],
        step_sympy=[
            {"n": 1, "kind": "equation", "sympy": "x^2 - 5x + 6 = 0"},
            {"n": 2, "kind": "values", "sympy": "D = (-5)^2 - 4*1*6 = 25 - 24 = 1"},
            {"n": 4, "kind": "solutions", "sympy": "x = (-5 + 1)/2; x = (-5 - 1)/2"},
        ],
    )
    assert r["reference_verified"] is True
    assert r["student_matches_reference"] is False
    assert r["sympy_first_error_line"] == 4
    assert set(r["answer_values"]) == {"2", "3"}


def test_wrong_reference_answer_is_caught():
    r = verify(
        question_sympy={"equations": ["x^2 - 5x + 6 = 0"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "-2"}, {"variable": "x", "value": "-3"}],
    )
    assert r["reference_verified"] is False


def test_binomial_misconception_identity_error():
    r = verify(step_sympy=[{"n": 2, "kind": "identity", "sympy": "(x + 3)^2 = x^2 + 9"}])
    assert r["sympy_first_error_line"] == 2


def test_arithmetic_slip_in_values_line():
    r = verify(step_sympy=[{"n": 3, "kind": "values", "sympy": "a_10 = 3 + 9*4 = 3 + 36 = 38"}])
    assert r["sympy_first_error_line"] == 3


def test_lost_root_is_caught_at_the_answer_not_the_line():
    # "x = 3" is a valid branch line (one root per line is normal), so the line passes;
    # the incomplete final answer {3} vs {0, 3} is what SymPy catches.
    r = verify(
        question_sympy={"equations": ["x^2 = 3x"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "0"}, {"variable": "x", "value": "3"}],
        student_final_answer=[{"variable": "x", "value": "3"}],
        step_sympy=[
            {"n": 1, "kind": "equation", "sympy": "x^2 = 3x"},
            {"n": 2, "kind": "equation", "sympy": "x = 3"},
        ],
    )
    assert r["reference_verified"] is True
    assert r["student_matches_reference"] is False


def test_wrong_equation_step_is_caught():
    r = verify(
        question_sympy={"equations": ["x^2 - 5x + 6 = 0"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "2"}, {"variable": "x", "value": "3"}],
        step_sympy=[{"n": 2, "kind": "equation", "sympy": "x^2 + 5x + 6 = 0"}],
    )
    assert r["sympy_first_error_line"] == 2


def test_wrong_reference_is_replaced_by_sympy():
    r = verify(
        question_sympy={"equations": ["x^2 - 5x + 6 = 0"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "-2"}, {"variable": "x", "value": "-3"}],
    )
    assert r["reference_verified"] is False
    assert {a["value"] for a in r["sympy_reference_answer"]} == {"2", "3"}


@pytest.mark.parametrize("kind,line", [
    ("solutions", "x = 3"),                                  # one root per line
    ("solutions", "x - 2 = 0; x - 3 = 0"),                   # factor branches as statements
    ("solutions", "so x = 3 or x = 2"),                      # words in the line
    ("values", "sin(30) = 1/2"),                             # degrees, as students write
    ("values", "tan(45) = 1"),
    ("values", "1/3 = 0.33"),                                # rounded decimal
    ("values", "sqrt(2) = 1.414"),
    ("values", "A = pi*7^2 = 154"),                          # pi = 22/7
    ("values", "C = 2*pi*10 = 62.8"),                        # pi = 3.14
    ("identity", "AB^2 = (4 - 1)^2 + (6 - 2)^2"),             # two-letter name
    ("identity", "154 cm^2 = 15400 mm^2"),                   # units conversion
    ("values", "√16 = 4"),                                   # unicode root
    ("identity", "sin^2 A + cos^2 A = 1"),
    ("values", "sqrt(50) = 5sqrt2"),
    ("values", "25% of 80 = 20"),
    ("identity", "sqrt(1 - sin(A)^2) = cos(A)"),            # true for acute angles (load-test F16)
])
def test_correct_school_lines_are_never_flagged(kind, line):
    r = verify(
        question_sympy={"equations": ["x^2 - 5x + 6 = 0"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "2"}, {"variable": "x", "value": "3"}],
        step_sympy=[{"n": 1, "kind": kind, "sympy": line}],
    )
    assert r["line_checks"][0]["status"] != "error", (line, r["line_checks"])


@pytest.mark.parametrize("line", ["D = b^2 - 4ac = 25 - 24 = 7", "P(E) = 3/6 = 1/3", "AB = sqrt(25) = 7", "Area = 22/7 * 7 * 7 = 144"])
def test_wrong_arithmetic_behind_a_label_is_caught(line):
    r = verify(step_sympy=[{"n": 1, "kind": "values", "sympy": line}])
    assert r["sympy_first_error_line"] == 1, r["line_checks"]


def test_continuation_line_is_checked():
    r = verify(step_sympy=[
        {"n": 1, "kind": "values", "sympy": "a_10 = 3 + 9*4"},
        {"n": 2, "kind": "values", "sympy": "= 38"},
    ])
    assert r["sympy_first_error_line"] == 2


def test_crossed_out_lines_are_ignored():
    r = verify(step_sympy=[{"n": 1, "kind": "values", "sympy": "2 + 2 = 5"}], crossed_out_lines=[1])
    assert r["sympy_first_error_line"] is None


def test_linear_system_elimination_checked():
    base = dict(question_sympy={"equations": ["x + y = 5", "x - y = 1"], "variables": ["x", "y"]},
                reference_answer=[{"variable": "x", "value": "3"}, {"variable": "y", "value": "2"}])
    assert verify(**base, step_sympy=[{"n": 1, "kind": "equation", "sympy": "2x = 6"}])["line_checks"][0]["status"] == "ok"
    assert verify(**base, step_sympy=[{"n": 1, "kind": "equation", "sympy": "2x = 4"}])["sympy_first_error_line"] == 1


@pytest.mark.parametrize("student,reference", [
    ([("theta", "30")], [("theta", "pi/6")]),
    ([("answer", "0.33")], [("answer", "1/3")]),
    ([("answer", "154")], [("answer", "49*pi")]),
    ([("x", "2, 3")], [("x", "2"), ("x", "3")]),
    ([("answer", "(3, 2)")], [("x", "3"), ("y", "2")]),
    ([("answer", "3 cm")], [("answer", "3")]),
    ([("l", "20"), ("b", "10")], [("length", "20"), ("breadth", "10")]),
    ([("x", "x = 3")], [("x", "3")]),
    ([("x", "no solution")], [("x", "no solution")]),
])
def test_correct_final_answers_are_accepted(student, reference):
    res = run_check("compare_answers", {
        "student_answer": [{"variable": v, "value": x} for v, x in student],
        "reference_answer": [{"variable": v, "value": x} for v, x in reference],
    })
    assert res["result"]["matches"] is True, (student, reference, res)


def test_partial_results_survive_a_timeout():
    steps = [{"n": 1, "kind": "values", "sympy": "2 + 2 = 5"}] + [
        {"n": i, "kind": "values", "sympy": "9^9^9^9 = 1"} for i in range(2, 6)
    ]
    res = run_check("verify_diagnosis", {"step_sympy": steps, "line_budget": 0.5}, timeout=6)
    assert res["ok"], res
    assert res["result"]["sympy_first_error_line"] == 1


def test_system_of_equations_by_substitution():
    r = verify(
        question_sympy={"equations": ["x + y = 5", "x - y = 1"], "variables": ["x", "y"]},
        reference_answer=[{"variable": "x", "value": "3"}, {"variable": "y", "value": "2"}],
        student_final_answer=[{"variable": "x", "value": "3"}, {"variable": "y", "value": "2"}],
    )
    assert r["reference_verified"] is True
    assert r["student_matches_reference"] is True


def test_equivalent_forms_match():
    res = run_check("compare_answers", {
        "student_answer": [{"variable": "x", "value": "0.5"}],
        "reference_answer": [{"variable": "x", "value": "1/2"}],
    })
    assert res["result"]["matches"] is True


def test_trig_values():
    r = verify(step_sympy=[{"n": 1, "kind": "values", "sympy": "sin(pi/6) + cos(pi/3) = 1"}])
    assert r["line_checks"][0]["status"] == "ok"


@pytest.mark.parametrize("evil", [
    '__import__("os").system("id")',
    "x.__class__",
    "pi.evalf()",
    "lambda: 1",
    "open('x')",
    "1" * 20,
    "5 +- 1",
])
def test_safe_parse_rejects(evil):
    with pytest.raises(UnsafeExpression):
        safe_parse(evil)


def test_short_unknown_words_become_harmless_symbol_products():
    # 'exec' is split into e*x*e*c, so the name never reaches eval().
    import sympy
    expr = safe_parse("exec(1)")
    assert isinstance(expr, sympy.Basic) and {str(s) for s in expr.free_symbols} <= {"e", "x", "c"}


def test_safe_parse_accepts_student_notation():
    for ok in ["2ab", "x^2 - 5x + 6", "sqrt(3)/2", "3(x+1)", "a_n", "S10", "cosec(pi/6)", "2×3", "−5"]:
        safe_parse(ok)


def test_exponent_bomb_is_killed_quickly():
    t = time.time()
    res = run_check("verify_diagnosis", {"step_sympy": [{"n": 1, "kind": "values", "sympy": "9^9^9^9 = 1"}]}, timeout=2)
    assert time.time() - t < 6
    assert res["ok"] is False or res["result"]["line_checks"][0]["status"] != "ok"


def test_garbage_payload_never_raises():
    res = run_check("verify_diagnosis", {"step_sympy": [{"n": None, "kind": "values", "sympy": "= = ="}], "reference_answer": [{"value": ""}]})
    assert "ok" in res
