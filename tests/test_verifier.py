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
    assert "2" in r["answer_forms"] and "3" in r["answer_forms"]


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


def test_lost_root_equation_diverges():
    r = verify(
        question_sympy={"equations": ["x^2 = 3x"], "variables": ["x"]},
        reference_answer=[{"variable": "x", "value": "0"}, {"variable": "x", "value": "3"}],
        step_sympy=[
            {"n": 1, "kind": "equation", "sympy": "x^2 = 3x"},
            {"n": 2, "kind": "equation", "sympy": "x = 3"},
        ],
    )
    assert r["reference_verified"] is True
    assert r["sympy_first_error_line"] == 2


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
