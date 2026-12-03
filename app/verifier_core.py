"""Symbolic checks with SymPy. Runs INSIDE a sandboxed child process (see verifier.py).

Why this exists: the language model can make maths mistakes too. Wherever a
step can be expressed symbolically we re-check it deterministically:

  * Is the model's reference answer really a solution of the question?
  * Does the student's final answer match the reference answer?
  * Which is the first student line that is mathematically broken?
      - "values"    lines: every '='-separated part must be the same number
      - "identity"  lines: every part must be the same expression (for all x)
      - "equation"  lines: the solution set must equal the question's solution set
      - "solutions" lines: the stated answers must equal the question's solutions

Safety: SymPy's parse_expr calls eval(). The strings come from the model,
which read them from a student's photo, so they are untrusted. `safe_parse`
only lets through a small allowlist of characters and identifiers before
anything reaches parse_expr, and the whole module runs in a child process
with a memory cap and a hard timeout.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

MAX_LEN = 300
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

_FUNCS = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "cosec": sp.csc,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "pi": sp.pi,
    "Rational": sp.Rational,
}

_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^()., \t\[\]]*$")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Variable-like names: x, a1, S10, a_n, S_10, theta, alpha ...
_VAR_NAME = re.compile(r"^(?:[A-Za-z][0-9]{0,3}|[A-Za-z]_[A-Za-z0-9]{1,3}|theta|alpha|beta|gamma)$")
_LONG_NUMBER = re.compile(r"\d{13,}")


class UnsafeExpression(ValueError):
    pass


def _expand_letter_runs(s: str) -> str:
    """'2ab' -> '2a*b'. Students write products of letters without '*'.

    Only short all-letter runs that are not known function names are split.
    """

    def repl(m: re.Match) -> str:
        word = m.group(0)
        if word in _FUNCS or _VAR_NAME.match(word):
            return word
        if word.isalpha() and len(word) <= 4:
            return "*".join(word)
        return word  # left alone; rejected by the allowlist check below

    return _IDENT.sub(repl, s)


def safe_parse(text: str) -> sp.Expr:
    if text is None:
        raise UnsafeExpression("empty")
    s = text.strip().replace("×", "*").replace("÷", "/").replace("−", "-").replace("**", "^")
    s = s.replace("[", "(").replace("]", ")")
    if not s or len(s) > MAX_LEN:
        raise UnsafeExpression("length")
    if not _ALLOWED_CHARS.match(s):
        raise UnsafeExpression("characters")
    if "__" in s:
        raise UnsafeExpression("dunder")
    # A '.' is only allowed as a decimal point (digit.digit), never attribute access.
    if re.search(r"(?<!\d)\.|\.(?!\d)", s):
        raise UnsafeExpression("dot")
    if _LONG_NUMBER.search(s):
        raise UnsafeExpression("number too long")
    # "5 +- 1" would silently parse as 5 + (-1). The prompt asks for two statements instead.
    if "±" in s or re.search(r"\+\s*-|\+/-", s):
        raise UnsafeExpression("plus-minus: write two statements")
    s = _expand_letter_runs(s)
    local: Dict[str, Any] = {}
    for name in set(_IDENT.findall(s)):
        if name in _FUNCS:
            local[name] = _FUNCS[name]
        elif _VAR_NAME.match(name):
            local[name] = sp.Symbol(name, real=True)
        else:
            raise UnsafeExpression(f"identifier {name!r}")
    try:
        return parse_expr(s, local_dict=local, transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:  # syntax errors etc.
        raise UnsafeExpression(f"parse: {type(exc).__name__}") from exc


def _split_statements(text: str) -> List[List[str]]:
    """'a = b = c; x = 2' -> [['a','b','c'], ['x','2']]"""
    out = []
    for stmt in text.replace("==", "=").split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        if any(op in stmt for op in ("<", ">", "≤", "≥", "≠")):
            raise UnsafeExpression("inequality not supported")
        out.append([seg.strip() for seg in stmt.split("=")])
    return out


def _is_zero(expr: sp.Expr, symbols: List[sp.Symbol]) -> Optional[bool]:
    """True/False if we can decide expr == 0 for all values, None if unsure."""
    try:
        simp = sp.simplify(sp.expand(expr))
        if simp == 0:
            return True
        if not simp.free_symbols:
            val = complex(sp.N(simp, 30))
            return abs(val) < 1e-9
    except Exception:
        pass
    # Numeric probe at random points (catches cases simplify cannot close).
    rng = random.Random(7)
    try:
        nonzero = 0
        for _ in range(5):
            subs = {s: sp.Rational(rng.randint(2, 40), rng.randint(1, 7)) for s in symbols}
            val = complex(sp.N(expr.subs(subs), 30))
            if abs(val) > 1e-7:
                nonzero += 1
        return nonzero == 0
    except Exception:
        return None


def _equal(a: sp.Expr, b: sp.Expr) -> Optional[bool]:
    return _is_zero(a - b, sorted((a - b).free_symbols, key=str))


def _solution_set(eq_text: str, var: sp.Symbol) -> Optional[set]:
    parts = _split_statements(eq_text)
    if len(parts) != 1 or len(parts[0]) < 2:
        return None
    lhs, rhs = safe_parse(parts[0][0]), safe_parse(parts[0][-1])
    sol = sp.solveset(sp.Eq(lhs, rhs), var, domain=sp.S.Reals)
    if isinstance(sol, sp.FiniteSet):
        return {sp.nsimplify(v) for v in sol}
    if sol == sp.S.EmptySet:
        return set()
    return None  # infinite / conditional sets: not comparable


def _sets_equal(a: set, b: set) -> bool:
    if len(a) != len(b):
        return False
    remaining = list(b)
    for x in a:
        match = next((y for y in remaining if _equal(x, y)), None)
        if match is None:
            return False
        remaining.remove(match)
    return True


def _answers_by_var(answers: List[Dict[str, str]]) -> Dict[str, set]:
    out: Dict[str, set] = {}
    for item in answers or []:
        var = (item.get("variable") or "answer").strip() or "answer"
        val = safe_parse(item.get("value", ""))
        out.setdefault(var, set()).add(val)
    return out


def _answer_maps_equal(a: Dict[str, set], b: Dict[str, set]) -> Optional[bool]:
    if not a or not b:
        return None
    if set(a) != set(b):
        # e.g. one side used 'answer', the other 'x': compare as single anonymous sets
        if len(a) == 1 and len(b) == 1:
            return _sets_equal(next(iter(a.values())), next(iter(b.values())))
        return False
    return all(_sets_equal(a[k], b[k]) for k in a)


def _answer_text_forms(values: Dict[str, set]) -> List[str]:
    """Strings the final answer could appear as in a tutor message (for the leak guard)."""
    forms = set()
    for vals in values.values():
        for v in vals:
            forms.add(sp.sstr(v))
            try:
                f = float(sp.N(v))
                if abs(f - round(f)) < 1e-12:
                    forms.add(str(int(round(f))))
                else:
                    forms.add(f"{f:.2f}".rstrip("0").rstrip("."))
                    forms.add(f"{f:.1f}")
            except Exception:
                pass
    return sorted(forms)


# ---------------------------------------------------------------------------
# Public entry points (called in the child process)
# ---------------------------------------------------------------------------


def verify_diagnosis(payload: Dict[str, Any]) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "reference_verified": None,
        "student_matches_reference": None,
        "question_solution_set": None,
        "line_checks": [],
        "sympy_first_error_line": None,
        "answer_forms": [],
        "notes": [],
    }
    q = payload.get("question_sympy") or {}
    q_eqs: List[str] = q.get("equations") or []
    q_vars: List[str] = q.get("variables") or []

    # 1. Parse the reference answer.
    ref_map: Dict[str, set] = {}
    try:
        ref_map = _answers_by_var(payload.get("reference_answer") or [])
        report["answer_forms"] = _answer_text_forms(ref_map)
    except UnsafeExpression as exc:
        report["notes"].append(f"reference answer not parseable: {exc}")

    # 2. Is the reference answer actually a solution of the question?
    question_set: Optional[set] = None
    var_sym: Optional[sp.Symbol] = None
    try:
        if len(q_eqs) == 1 and len(q_vars) == 1:
            var_sym = sp.Symbol(q_vars[0], real=True)
            question_set = _solution_set(q_eqs[0], var_sym)
            if question_set is not None:
                report["question_solution_set"] = sorted(sp.sstr(v) for v in question_set)
                ref_vals = ref_map.get(q_vars[0]) or (next(iter(ref_map.values())) if len(ref_map) == 1 else None)
                if ref_vals is not None:
                    report["reference_verified"] = _sets_equal(question_set, ref_vals)
        elif q_eqs and ref_map:
            # Systems: substitute the reference answer into every equation.
            subs = {}
            for var, vals in ref_map.items():
                if len(vals) == 1:
                    subs[sp.Symbol(var, real=True)] = next(iter(vals))
            ok = True
            for eq in q_eqs:
                parts = _split_statements(eq)
                lhs, rhs = safe_parse(parts[0][0]), safe_parse(parts[0][-1])
                res = _is_zero((lhs - rhs).subs(subs), [])
                if res is not True:
                    ok = False if res is False else None
                    break
            report["reference_verified"] = ok
    except UnsafeExpression as exc:
        report["notes"].append(f"question not parseable: {exc}")
    except Exception as exc:  # solveset can raise on exotic input
        report["notes"].append(f"question check failed: {type(exc).__name__}")

    # 3. Student's final answer vs reference.
    try:
        stu_map = _answers_by_var(payload.get("student_final_answer") or [])
        report["student_matches_reference"] = _answer_maps_equal(stu_map, ref_map)
    except UnsafeExpression as exc:
        report["notes"].append(f"student answer not parseable: {exc}")

    # 4. Line-by-line checks.
    first_error = None
    for step in payload.get("step_sympy") or []:
        n, kind, text = step.get("n"), step.get("kind"), (step.get("sympy") or "").strip()
        result = {"n": n, "kind": kind, "status": "skip", "detail": ""}
        if not text or kind == "other":
            report["line_checks"].append(result)
            continue
        try:
            statements = _split_statements(text)
            if kind in ("values", "identity"):
                for segs in statements:
                    exprs = [safe_parse(s) for s in segs if s]
                    # "D = 25 - 24 = 1" / "x = (5+1)/2": a leading bare name is a definition, not a claim.
                    if len(exprs) >= 2 and isinstance(exprs[0], sp.Symbol) and all(
                        exprs[0] not in e.free_symbols for e in exprs[1:]
                    ):
                        exprs = exprs[1:]
                    if len(exprs) < 2:
                        continue
                    if kind == "values" and any(e.free_symbols for e in exprs):
                        continue  # needs context we do not have
                    for a, b in zip(exprs, exprs[1:]):
                        eq = _equal(a, b)
                        if eq is False:
                            result.update(status="error", detail=f"{sp.sstr(a)} is not equal to {sp.sstr(b)}")
                            break
                        if eq is True and result["status"] != "error":
                            result["status"] = "ok"
                    if result["status"] == "error":
                        break
            elif kind == "equation" and var_sym is not None and question_set is not None:
                line_set = _solution_set(text, var_sym)
                if line_set is not None:
                    if _sets_equal(line_set, question_set):
                        result["status"] = "ok"
                    else:
                        result.update(status="error", detail="this equation no longer has the same solutions as the question")
            elif kind == "solutions":
                stated: Dict[str, set] = {}
                for segs in statements:
                    if len(segs) == 2:
                        stated.setdefault(segs[0].strip(), set()).add(safe_parse(segs[1]))
                target = ref_map if report.get("reference_verified") is not False else {}
                verdict = _answer_maps_equal(stated, target) if target else None
                if verdict is True:
                    result["status"] = "ok"
                elif verdict is False:
                    result.update(status="error", detail="stated answer does not match the verified answer")
        except UnsafeExpression as exc:
            result["detail"] = f"not checkable ({exc})"
        except Exception as exc:
            result["detail"] = f"not checkable ({type(exc).__name__})"
        if result["status"] == "error" and first_error is None:
            first_error = n
        report["line_checks"].append(result)
    report["sympy_first_error_line"] = first_error
    return report


def compare_answers(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Used each chat turn: does what the student just said match the reference answer?"""
    try:
        stu = _answers_by_var(payload.get("student_answer") or [])
        ref = _answers_by_var(payload.get("reference_answer") or [])
        return {"matches": _answer_maps_equal(stu, ref)}
    except UnsafeExpression as exc:
        return {"matches": None, "note": str(exc)}


ENTRY_POINTS = {"verify_diagnosis": verify_diagnosis, "compare_answers": compare_answers}
