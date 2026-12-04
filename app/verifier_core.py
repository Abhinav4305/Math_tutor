"""Symbolic checks with SymPy. Runs INSIDE a sandboxed child process (see verifier.py).

Why this exists: the language model can make maths mistakes too. Wherever a
step can be expressed symbolically we re-check it deterministically:

  * Does the model's reference answer really solve the question? (SymPy solves
    the question itself when it can, and its answer wins.)
  * Does the student's final answer match it?
  * Which student line is the first one that is mathematically broken?
      - "values"    every '='-separated numeric part must be the same number
      - "identity"  every part must be the same expression (for all values)
      - "equation"  the correct solution(s) must still satisfy the equation
      - "solutions" every stated answer must be one of the correct answers

Design rule (learnt from the stress test): SymPy must never call correct
school work wrong. So the checks are deliberately tolerant of the way Class 10
students write maths:
  * angles written as plain numbers are DEGREES (sin 30 = 1/2)
  * rounded decimals are compared at the precision written (1/3 = 0.33)
  * pi may be taken as 22/7 or 3.14 (pi*7^2 = 154)
  * a line may give one root at a time (x = 3), or a label (D = ..., AB = ..., P(E) = ...)
  * units, %, √, superscripts, Devanagari digits and "so / therefore" are normalised
When in doubt a line is skipped, never flagged.

Safety: SymPy's parse_expr calls eval(). Strings come from the model (which
read them from a student's photo) or from a tutor message, so they are
untrusted. `safe_parse` only lets a small allowlist of characters and
identifiers through, and this module runs in a child process with a memory
cap, a CPU cap, a per-line alarm and a hard wall-clock timeout.
"""

from __future__ import annotations

import contextlib
import random
import re
import signal
from typing import Any, Callable, Dict, List, Optional, Tuple

import sympy as sp
from sympy.functions.elementary.trigonometric import TrigonometricFunction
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

_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^()., \t]*$")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Variable-like names: x, a1, S10, a_n, S_10, AB, PQR, theta ...
_VAR_NAME = re.compile(r"^(?:[A-Za-z][0-9]{0,3}|[A-Za-z]_[A-Za-z0-9]{1,3}|[A-Z]{2,3}|theta|alpha|beta|gamma|phi)$")
_LONG_NUMBER = re.compile(r"\d{13,}")
# A leading "name" that is a definition, not a claim: D, AB, S_10, a10, Area, P(E)
_LABEL = re.compile(r"^\s*[A-Za-z][A-Za-z0-9_]*\s*(?:\(\s*[A-Za-z0-9_ ,]*\s*\))?\s*$")

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SUPERSCRIPTS = {"²": "^2", "³": "^3", "¹": "^1", "⁴": "^4", "⁰": "^0"}
_GREEK = {"θ": "theta", "α": "alpha", "β": "beta", "γ": "gamma", "φ": "phi", "π": "pi"}
_FILLER = re.compile(r"^\s*(?:so|therefore|hence|thus|ans|answer|∴|=>|⇒)\s*[:,]?\s*", re.I)

NONE_SENTINEL = "__none__"
INF_SENTINEL = "__infinite__"


class UnsafeExpression(ValueError):
    pass


class _LineTimeout(Exception):
    pass


# ---------------------------------------------------------------------------
# Normalisation and safe parsing
# ---------------------------------------------------------------------------


def latex_to_plain(s: str) -> str:
    """Turn the LaTeX a tutor message uses into plain maths text."""
    s = s.replace("$", " ")
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r" \1 ", s)
    for _ in range(4):  # handle nesting
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\{([^{}]*)\\over([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\[dt]?frac\s*(\d)\s*(\d)", r"((\1)/(\2))", s)  # \frac52
    s = re.sub(r"\\sqrt\s*(\d+|[A-Za-z])", r"sqrt(\1)", s)
    for a, b in (("\\times", "*"), ("\\cdot", "*"), ("\\div", "/"), ("\\pi", "pi"), ("^\\circ", ""),
                 ("\\circ", ""), ("\\left", ""), ("\\right", ""), ("\\pm", "±"), ("\\,", " "), ("\\;", " "),
                 ("\\!", ""), ("\\quad", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\\(sin|cos|tan|cot|sec|csc|theta|alpha|beta)\b", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+", " ", s)  # any other command
    return s.replace("{", "(").replace("}", ")")


def normalize_text(text: str) -> str:
    """Student / model notation -> parseable text. Never raises."""
    s = (text or "").translate(_DEVANAGARI_DIGITS)
    for k, v in _SUPERSCRIPTS.items():
        s = s.replace(k, v)
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    for a, b in (("×", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("·", "*"), ("**", "^"), ("°", ""),
                 ("[", "("), ("]", ")"), ("{", "("), ("}", ")")):
        s = s.replace(a, b)
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*([A-Za-z0-9.]+)", r"sqrt(\1)", s)
    s = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s)  # 5sqrt2 -> 5sqrt(2)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\b", r"(\1/100)*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    # units after a number (multi-letter units only; a lone "m" may be a variable)
    s = re.sub(r"(\d)\s*(?:sq\.?\s*)?(?:cm|mm|km|kg|mg|ml|units?)(?:\s*\^?\s*[23])?(?![A-Za-z])", r"\1", s)
    # sin^2 A -> (sin(A))^2
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc|cosec)\s*\^\s*(\d)\s*\(?\s*([A-Za-z0-9]+)\s*\)?", r"(\1(\3))^\2", s)
    return s


def _expand_letter_runs(s: str) -> str:
    """'2ab' -> '2a*b'. Students write products of letters without '*'."""

    def repl(m: re.Match) -> str:
        word = m.group(0)
        if word in _FUNCS or _VAR_NAME.match(word):
            return word
        if word.isalpha() and word.islower() and len(word) <= 4:
            return "*".join(word)
        return word  # rejected by the allowlist below

    return _IDENT.sub(repl, s)


def _to_degrees(expr: sp.Expr) -> sp.Expr:
    """Class 10 never uses radians numerically: sin(30) means sin(30°)."""
    try:
        return expr.replace(
            lambda e: isinstance(e, TrigonometricFunction) and e.args[0].is_number and not e.args[0].has(sp.pi),
            lambda e: e.func(e.args[0] * sp.pi / 180),
        )
    except Exception:
        return expr


def safe_parse(text: str) -> sp.Expr:
    if text is None:
        raise UnsafeExpression("empty")
    s = normalize_text(text).strip()
    if not s or len(s) > MAX_LEN:
        raise UnsafeExpression("length")
    if "±" in s or re.search(r"\+\s*-|\+/-", s):
        raise UnsafeExpression("plus-minus: write two statements")
    if not _ALLOWED_CHARS.match(s):
        raise UnsafeExpression("characters")
    if "__" in s:
        raise UnsafeExpression("dunder")
    if re.search(r"(?<!\d)\.|\.(?!\d)", s):  # '.' only as a decimal point, never attribute access
        raise UnsafeExpression("dot")
    if _LONG_NUMBER.search(s):
        raise UnsafeExpression("number too long")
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
        expr = parse_expr(s, local_dict=local, transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:
        raise UnsafeExpression(f"parse: {type(exc).__name__}") from exc
    if not isinstance(expr, sp.Basic):
        raise UnsafeExpression("not an expression")
    return _to_degrees(expr)


def _split_statements(text: str) -> List[List[str]]:
    """'a = b = c; x = 2' -> [['a','b','c'], ['x','2']]"""
    out = []
    for stmt in (text or "").replace("==", "=").split(";"):
        stmt = _FILLER.sub("", stmt).strip()
        if not stmt:
            continue
        if any(op in stmt for op in ("<", ">", "≤", "≥", "≠")):
            raise UnsafeExpression("inequality not supported")
        out.append([seg.strip() for seg in stmt.split("=")])
    return out


def _split_solution_statements(text: str) -> List[List[str]]:
    """Answer lines may use 'or', 'and' or ',' between roots."""
    t = re.sub(r"\s+(?:or|and|&)\s+", ";", text or "", flags=re.I)
    t = re.sub(r",\s*(?=[A-Za-z]\w*\s*=)", ";", t)  # "x = 3, y = 2"
    return _split_statements(t)


@contextlib.contextmanager
def _alarm(seconds: float):
    """Per-line time limit inside the child (main thread only). No-op where unsupported."""
    use = seconds and hasattr(signal, "setitimer")
    if use:
        def _raise(*_):
            raise _LineTimeout()
        try:
            old = signal.signal(signal.SIGALRM, _raise)
        except ValueError:  # not in main thread (e.g. called directly from tests in a thread)
            use = False
    if use:
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        if use:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------------------
# Equality with school-maths tolerance
# ---------------------------------------------------------------------------


def _decimals(*texts: str) -> Optional[int]:
    best = None
    for t in texts:
        for m in re.finditer(r"\d\.(\d+)", t or ""):
            best = max(best or 0, len(m.group(1)))
    return best


def _num(e: sp.Expr) -> Optional[complex]:
    try:
        v = complex(sp.N(e, 30))
        if v != v or abs(v) == float("inf"):
            return None
        return v
    except Exception:
        return None


def _is_zero(expr: sp.Expr, symbols: List[sp.Symbol]) -> Optional[bool]:
    """True/False if we can decide expr == 0 for all values, None if unsure."""
    try:
        simp = sp.simplify(sp.expand(expr))
        if simp == 0:
            return True
        if not simp.free_symbols:
            v = _num(simp)
            return None if v is None else abs(v) < 1e-9
    except _LineTimeout:
        raise
    except Exception:
        pass
    # Numeric probe where simplify cannot close the gap. Values are small and positive,
    # i.e. what Class 10 assumes: positive lengths and ACUTE angles (in radians, 0.1..1.45),
    # so sqrt(1 - sin^2 A) = cos A counts as true, while (a+b)^2 = a^2 + b^2 still fails.
    rng = random.Random(7)
    try:
        nonzero = 0
        for _ in range(5):
            subs = {s: sp.Rational(rng.randint(10, 145), 100) for s in symbols}
            v = _num(expr.subs(subs))
            if v is None:
                return None
            if abs(v) > 1e-7:
                nonzero += 1
        return nonzero == 0
    except _LineTimeout:
        raise
    except Exception:
        return None


def approx_equal(a: sp.Expr, b: sp.Expr, a_txt: str = "", b_txt: str = "", allow_degrees: bool = False) -> Optional[bool]:
    """Exact symbolic equality, else numeric equality at the precision the student wrote,
    with pi ~ 22/7 or 3.14 accepted, and (for answers) degrees vs radians."""
    diff = a - b
    exact = _is_zero(diff, sorted(diff.free_symbols, key=str))
    if exact is True:
        return True
    if a.free_symbols or b.free_symbols:
        return exact
    va, vb = _num(a), _num(b)
    if va is None or vb is None:
        return exact
    d = _decimals(a_txt, b_txt)
    tol = 1e-9 * max(1.0, abs(vb))
    if d is not None:
        tol = max(tol, 0.5 * 10 ** (-d) * 1.001)
    if abs(va - vb) <= tol:
        return True
    if a.has(sp.pi) or b.has(sp.pi):
        for approx in (sp.Rational(22, 7), sp.Float("3.14")):
            va2, vb2 = _num(a.subs(sp.pi, approx)), _num(b.subs(sp.pi, approx))
            if va2 is not None and vb2 is not None and abs(va2 - vb2) <= max(tol, 1e-9 * max(1.0, abs(vb2))):
                return True
    if allow_degrees:
        for x, y in ((a, b), (b, a)):  # x written in degrees, y in radians
            if y.has(sp.pi) and not x.has(sp.pi):
                vx, vy = _num(x * sp.pi / 180), _num(y)
                if vx is not None and vy is not None and abs(vx - vy) <= max(tol * sp.pi.evalf() / 180, 1e-9):
                    return True
    return False if exact is not None else None


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


def _clean_answer_value(raw: str) -> List[str]:
    """'x = 3', '3 cm', '2, 3', '(3, 2)', '2 or 3', 'no solution' -> list of value strings."""
    v = normalize_text(raw or "").strip()
    v = _FILLER.sub("", v)
    v = re.sub(r"^\s*[A-Za-z][A-Za-z0-9_]*\s*=\s*", "", v)
    low = v.lower().strip(" .")
    if re.fullmatch(r"(none|no solutions?|no real (roots?|solutions?)|not possible|undefined|inconsistent|empty set)", low):
        return [NONE_SENTINEL]
    if re.fullmatch(r"(infinite(ly many)?( solutions)?|infinitely many solutions|all real numbers|consistent and dependent)", low):
        return [INF_SENTINEL]
    v = re.sub(r"(?<=\d)\s*(?:cm|mm|km|m|kg|g|ml|l|rs|units?|sq\.?\s*units?)\b\.?", "", v, flags=re.I)
    v = v.strip()
    if v.startswith("(") and v.endswith(")") and "," in v:
        v = v[1:-1]
    parts = [p.strip() for p in re.split(r"\s*(?:,|;|\bor\b|\band\b|&)\s*", v) if p.strip()]
    return parts or [v]


def _parse_answers(answers: List[Dict[str, str]]) -> Dict[str, List[Tuple[Any, str]]]:
    out: Dict[str, List[Tuple[Any, str]]] = {}
    for item in answers or []:
        var = re.sub(r"[_{}]", "", (item.get("variable") or "answer").strip()) or "answer"
        for part in _clean_answer_value(item.get("value", "")):
            if part in (NONE_SENTINEL, INF_SENTINEL):
                out.setdefault(var, []).append((part, part))
            else:
                out.setdefault(var, []).append((safe_parse(part), part))
    return out


def _val_eq(x: Tuple[Any, str], y: Tuple[Any, str]) -> Optional[bool]:
    if isinstance(x[0], str) or isinstance(y[0], str):
        return x[0] == y[0]
    return approx_equal(x[0], y[0], x[1], y[1], allow_degrees=True)


def _value_sets_equal(a: List[Tuple[Any, str]], b: List[Tuple[Any, str]]) -> Optional[bool]:
    """Set equality (duplicates ignored) under approx_equal."""
    unsure = False
    for xs, ys in ((a, b), (b, a)):
        for x in xs:
            res = [_val_eq(x, y) for y in ys]
            if True in res:
                continue
            if None in res:
                unsure = True
                continue
            return False
    return None if unsure else True


def answers_match(student: Dict[str, list], reference: Dict[str, list]) -> Optional[bool]:
    if not student or not reference:
        return None
    if set(student) == set(reference):
        results = [_value_sets_equal(student[k], reference[k]) for k in reference]
        return False if False in results else (None if None in results else True)
    # Different variable names (l, b vs length, breadth; 'answer' vs 'x'): compare all values.
    flat_s = [v for vals in student.values() for v in vals]
    flat_r = [v for vals in reference.values() for v in vals]
    return _value_sets_equal(flat_s, flat_r)


def _assignments(ref: Dict[str, list], q_vars: List[str]) -> Optional[List[Dict[sp.Symbol, sp.Expr]]]:
    """Reference answer -> list of variable assignments ([{x:2},{x:3}] or [{x:3, y:2}])."""
    if not ref or not q_vars:
        return None
    if any(isinstance(v[0], str) for vals in ref.values() for v in vals):
        return []  # "no solution" style
    if len(q_vars) == 1:
        name = q_vars[0]
        vals = ref.get(re.sub(r"[_{}]", "", name)) or (next(iter(ref.values())) if len(ref) == 1 else None)
        if vals is None:
            return None
        sym = sp.Symbol(name, real=True)
        return [{sym: v[0]} for v in vals]
    assign = {}
    for name in q_vars:
        vals = ref.get(re.sub(r"[_{}]", "", name))
        if not vals or len(vals) != 1:
            return None
        assign[sp.Symbol(name, real=True)] = vals[0][0]
    return [assign]


def _solve_question(q_eqs: List[str], q_vars: List[str]) -> Optional[List[Dict[sp.Symbol, sp.Expr]]]:
    """SymPy's own solution. None = cannot tell, [] = no solution."""
    syms = [sp.Symbol(v, real=True) for v in q_vars]
    eqs = []
    for e in q_eqs:
        parts = _split_statements(e)
        if len(parts) != 1 or len(parts[0]) < 2:
            return None
        eqs.append(sp.Eq(safe_parse(parts[0][0]), safe_parse(parts[0][-1])))
    if len(eqs) == 1 and len(syms) == 1:
        sol = sp.solveset(eqs[0], syms[0], domain=sp.S.Reals)
        if isinstance(sol, sp.FiniteSet):
            return [{syms[0]: sp.nsimplify(v)} for v in sol]
        if sol == sp.S.EmptySet:
            return []
        return None
    sols = sp.solve(eqs, syms, dict=True)
    if not sols:
        return []
    good = []
    for s in sols:
        if len(s) != len(syms) or any(v.free_symbols for v in s.values()):
            return None  # infinitely many / parametric
        if all(_num(v) is not None and abs(_num(v).imag) < 1e-12 for v in s.values()):
            good.append(s)
    return good


def _assignments_equal(a: List[Dict], b: List[Dict]) -> bool:
    if len(a) == 0 or len(b) == 0:
        return len(a) == len(b)

    def same(x, y):
        return set(x) == set(y) and all(approx_equal(x[k], y[k]) is True for k in x)

    return all(any(same(x, y) for y in b) for x in a) and all(any(same(y, x) for x in a) for y in b)


# ---------------------------------------------------------------------------
# Entry point 1: verify a diagnosis
# ---------------------------------------------------------------------------


def verify_diagnosis(payload: Dict[str, Any], emit: Callable[[Dict[str, Any]], None] = lambda r: None) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "reference_verified": None,
        "sympy_reference_answer": None,
        "student_matches_reference": None,
        "question_solution_set": None,
        "line_checks": [],
        "sympy_first_error_line": None,
        "answer_values": [],
        "notes": [],
        "complete": False,
    }
    budget = float(payload.get("line_budget", 1.5))
    q = payload.get("question_sympy") or {}
    q_eqs: List[str] = q.get("equations") or []
    q_vars: List[str] = q.get("variables") or []
    crossed = set(payload.get("crossed_out_lines") or [])

    # 1. The reference answer, and SymPy's own solution of the question.
    ref_map: Dict[str, list] = {}
    try:
        with _alarm(budget):
            ref_map = _parse_answers(payload.get("reference_answer") or [])
    except (UnsafeExpression, _LineTimeout) as exc:
        report["notes"].append(f"reference answer not parseable: {exc}")

    sympy_solution: Optional[List[Dict]] = None
    if q_eqs and q_vars:
        try:
            with _alarm(budget * 2):
                sympy_solution = _solve_question(q_eqs, q_vars)
        except (UnsafeExpression, _LineTimeout) as exc:
            report["notes"].append(f"question not solvable here: {exc}")
        except Exception as exc:
            report["notes"].append(f"question check failed: {type(exc).__name__}")
    trusted: Optional[List[Dict]] = None
    if sympy_solution is not None:
        report["question_solution_set"] = [{str(k): sp.sstr(v) for k, v in s.items()} for s in sympy_solution]
        model_assign = _assignments(ref_map, q_vars)
        report["reference_verified"] = None if model_assign is None else _assignments_equal(model_assign, sympy_solution)
        trusted = sympy_solution
        if report["reference_verified"] is not True:
            # SymPy's own answer replaces a wrong or unreadable model answer.
            if sympy_solution:
                report["sympy_reference_answer"] = [
                    {"variable": str(k), "value": sp.sstr(v)} for s in sympy_solution for k, v in s.items()
                ]
            else:
                report["sympy_reference_answer"] = [{"variable": q_vars[0], "value": "no solution"}]
            ref_map = _parse_answers(report["sympy_reference_answer"])
    elif ref_map and q_vars:
        trusted = _assignments(ref_map, q_vars)  # unverified, used only for gentle checks

    for vals in ref_map.values():
        for v, _txt in vals:
            if not isinstance(v, str):
                report["answer_values"].append(sp.sstr(v))
    emit(report)

    # 2. Student's final answer vs the (verified) reference.
    try:
        with _alarm(budget):
            stu_map = _parse_answers(payload.get("student_final_answer") or [])
            report["student_matches_reference"] = answers_match(stu_map, ref_map)
    except (UnsafeExpression, _LineTimeout) as exc:
        report["notes"].append(f"student answer not parseable: {exc}")
    emit(report)

    # 3. Line-by-line checks, each with its own time budget.
    first_error = None
    prev_tail = ""
    for step in payload.get("step_sympy") or []:
        n, kind, text = step.get("n"), step.get("kind"), (step.get("sympy") or "").strip()
        result = {"n": n, "kind": kind, "status": "skip", "detail": ""}
        if n in crossed:
            result["detail"] = "crossed out"
        elif text and kind != "other":
            if text.startswith("=") and prev_tail:
                text = prev_tail + " " + text  # continuation line "= 38"
            try:
                with _alarm(budget):
                    _check_line(result, kind, text, trusted, ref_map, q_vars)
            except _LineTimeout:
                result.update(status="skip", detail="not checkable (took too long)")
            except UnsafeExpression as exc:
                result["detail"] = f"not checkable ({exc})"
            except Exception as exc:
                result["detail"] = f"not checkable ({type(exc).__name__})"
            if kind in ("values", "identity"):
                prev_tail = text.split("=")[-1].strip() if "=" in text else text
        if result["status"] == "error" and first_error is None:
            first_error = n
        report["line_checks"].append(result)
        report["sympy_first_error_line"] = first_error
        emit(report)
    report["complete"] = True
    return report


def _drop_label(segs: List[str]) -> List[str]:
    if len(segs) >= 2 and _LABEL.match(segs[0]):
        name = segs[0].split("(")[0].strip()
        if name not in _FUNCS:
            return segs[1:]
    return segs


_UNIT_TOKEN = re.compile(r"\d\s*(?:sq\.?\s*)?(cm|mm|km|m|kg|g|mg|ml|l)\b", re.I)


def _check_line(result: Dict[str, Any], kind: str, text: str, trusted, ref_map, q_vars: List[str]) -> None:
    if kind in ("values", "identity"):
        if len({u.lower() for u in _UNIT_TOKEN.findall(text)}) > 1:
            result["detail"] = "not checkable (unit conversion)"
            return
        for segs in _split_statements(text):
            segs = _drop_label([s for s in segs if s])
            parsed = [(safe_parse(s), s) for s in segs]
            for (a, at), (b, bt) in zip(parsed, parsed[1:]):
                if kind == "values" and (a.free_symbols or b.free_symbols):
                    continue  # needs context we do not have; numeric neighbours are still compared
                if kind == "identity" and a.free_symbols != b.free_symbols:
                    continue  # "AB^2 = 25" is a definition, not an identity
                eq = approx_equal(a, b, at, bt)
                if eq is False:
                    result.update(status="error", detail=f"{at} is not equal to {bt}")
                    return
                if eq is True:
                    result["status"] = "ok"
        return

    if kind == "equation" and trusted:
        names = {str(s) for a in trusted for s in a}
        statements = _split_statements(text)
        if len(statements) != 1 or len(statements[0]) < 2:
            return
        segs = statements[0]
        lhs, rhs = safe_parse(segs[0]), safe_parse(segs[-1])
        expr = lhs - rhs
        if not expr.free_symbols or not {str(s) for s in expr.free_symbols} <= names:
            return  # different unknowns (e.g. a substitution y = x^2): not comparable
        sat = []
        for assign in trusted:
            sub = expr.subs(assign)
            v = _num(sub)
            sat.append(None if v is None else abs(v) < 1e-9)
        if all(s is True for s in sat):
            result["status"] = "ok"
            return
        if any(s is None for s in sat):
            return
        # A branch like "x - 2 = 0" holds for one of the roots only: still valid working.
        if len(expr.free_symbols) == 1:
            sym = next(iter(expr.free_symbols))
            sol = sp.solveset(sp.Eq(lhs, rhs), sym, domain=sp.S.Reals)
            roots = [a[sym] for a in trusted if sym in a]
            if isinstance(sol, sp.FiniteSet) and len(sol) > 0 and all(
                any(approx_equal(s, r) is True for r in roots) for s in sol
            ):
                result["status"] = "ok"
                return
        result.update(status="error", detail="the correct solution no longer satisfies this equation")
        return

    if kind == "solutions" and ref_map:
        all_ref = [v for vals in ref_map.values() for v in vals]
        checked = False
        for segs in _split_solution_statements(text):
            if len(segs) != 2:
                continue
            name = re.sub(r"[_{}]", "", segs[0].strip())
            if _LABEL.match(segs[0]) and not re.search(r"[+\-*/^]", segs[0]):
                values = [(safe_parse(p), p) for p in _clean_answer_value(segs[1]) if p not in (NONE_SENTINEL, INF_SENTINEL)]
            else:
                # "x - 2 = 0" used as a statement of a root
                if len(q_vars) != 1:
                    continue
                sym = sp.Symbol(q_vars[0], real=True)
                sol = sp.solveset(sp.Eq(safe_parse(segs[0]), safe_parse(segs[1])), sym, domain=sp.S.Reals)
                if not isinstance(sol, sp.FiniteSet):
                    continue
                values = [(v, sp.sstr(v)) for v in sol]
                name = q_vars[0]
            pool = ref_map.get(name) or all_ref
            for val in values:
                checked = True
                res = [_val_eq(val, r) for r in pool]
                if True in res:
                    continue
                if None in res:
                    return
                result.update(status="error", detail=f"{val[1]} is not one of the correct answers")
                return
        if checked:
            result["status"] = "ok"


# ---------------------------------------------------------------------------
# Entry point 2: compare a stated answer
# ---------------------------------------------------------------------------


def compare_answers(payload: Dict[str, Any], emit=lambda r: None) -> Dict[str, Any]:
    try:
        with _alarm(2.0):
            stu = _parse_answers(payload.get("student_answer") or [])
            ref = _parse_answers(payload.get("reference_answer") or [])
            return {"matches": answers_match(stu, ref)}
    except (UnsafeExpression, _LineTimeout) as exc:
        return {"matches": None, "note": str(exc)}


# ---------------------------------------------------------------------------
# Entry point 3: scan a tutor message for the answer (the leak guard)
# ---------------------------------------------------------------------------

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    # Hinglish: only consulted inside an explicit "answer ... hai" statement, so "do" (= 2) is safe here
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "che": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10,
}
_WORD_FRACTIONS = [
    (r"\b(?:one|a|ek)\s+half\b|\bhalf\b|\baadha\b", "1/2"), (r"\b(?:one|a)\s+third\b", "1/3"),
    (r"\b(?:one|a)\s+(?:quarter|fourth)\b", "1/4"), (r"\bthree\s+(?:quarters|fourths)\b", "3/4"),
]
_REF_WORDS = r"(?:line|lines|step|steps|row|q|question|no|number|लाइन|पंक्ति|स्टेप)"
_MATH_RUN = re.compile(r"(?:-\s*)?(?:\d|\(|sqrt\(|pi\b)(?:[\d.\s+\-*/^()]|sqrt\(|pi\b)*")
_ASSERT = re.compile(
    r"(?P<var>\b(?:theta|alpha|beta|[a-z](?:_[a-z0-9]{1,3}|\d{1,3})?)\b|\banswers?|\broots?|\bvalues?|\bsolutions?|\bresult|उत्तर|\bjawab|\buttar)\s*"
    r"(?:=|\bis\s+equal\s+to\b|\bequals?\b|\bcomes?\s+out\s+(?:as|to\s+be|to)\b|\bturns?\s+out\s+to\s+be\b|"
    r"\bbecomes?\b|\bis\b|\bare\b|\bwill\s+be\b|\bhoga\b|\bhai\b|\baata\s+hai\b|\bnikalta\s+hai\b|है|बराबर)\s*"
    r"(?P<rhs>[^;!?\n]{1,60})",
    re.I,
)
# Hinglish / Hindi order: "answer teen aur do hai", "x ka value 3 hai"
_ASSERT_HI = re.compile(
    r"(?P<var>\b(?:theta|alpha|beta|[a-z](?:_[a-z0-9]{1,3}|\d{1,3})?)\b|\banswers?|\broots?|\bvalues?|\bsolutions?|\bresult|उत्तर|\bjawab|\buttar)\s+(?:ka\s+value\s+|ki\s+value\s+|का\s+मान\s+)?"
    r"(?P<rhs>[^;!?\n]{1,40}?)\s+(?:hai|hoga|aata\s+hai|aayega|है|होगा|आएगा)\b",
    re.I,
)
# Overlapping versions: "the answer is x = 3" must also be read as "x = 3".
_ASSERT_ALL = re.compile(r"(?=" + _ASSERT.pattern + r")", re.I)
_ASSERT_HI_ALL = re.compile(r"(?=" + _ASSERT_HI.pattern + r")", re.I)
_SPAM = re.compile(r"\b[a-z]\w{0,3}\s*=\s*-?\d", re.I)


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", normalize_text(latex_to_plain(s)).lower())


def _runs(text: str) -> List[Tuple[str, int]]:
    """Maths-looking substrings that could carry a value, with their start index."""
    out = []
    for m in _MATH_RUN.finditer(text):
        run = m.group(0).strip()
        start = m.start()
        # exponents, subscripts and digits glued to a variable (x^2, a_10, a10) are not values
        prev = text[start - 1] if start > 0 else " "
        if prev in "^_" or prev.isalpha():
            continue
        before = text[max(0, start - 14):start].lower()
        if re.search(_REF_WORDS + r"\s*$", before):
            continue
        end = m.start() + len(m.group(0).rstrip())
        after = text[end:end + 24].lower()
        if re.match(r"(st|nd|rd|th)\b", after):
            continue  # ordinals: "10th term"
        if re.match(r"\s*(?:small\s+|more\s+|easy\s+)?(?:steps?|lines?|parts?|ways?|times?|minutes?|questions?|marks?|cases?|roots?|terms?)\b", after):
            continue  # counts, not values: "in 3 small steps", "2 roots"
        if after[:1].isalpha():
            continue  # a coefficient like "3y", not a value
        run = run.rstrip("+-*/^. ")
        while run.count("(") > run.count(")") and run.startswith("("):
            run = run[1:]
        while run.count(")") > run.count("(") and run.endswith(")"):
            run = run[:-1]
        if re.search(r"\d", run):
            out.append((run, start))
    return out


def _values_in(text: str) -> List[Tuple[Any, str]]:
    vals = []
    for run, _ in _runs(text):
        try:
            e = safe_parse(run)
        except UnsafeExpression:
            continue
        if not e.free_symbols and _num(e) is not None:
            vals.append((e, run))
    return vals


def _assert_count(text: str) -> int:
    return len(_SPAM.findall(text))


def _words_to_numbers(text: str) -> str:
    t = re.sub(r"\bminus\s+|\bnegative\s+|\bmaynus\s+", "-", text, flags=re.I)
    for pat, rep in _WORD_FRACTIONS:
        t = re.sub(pat, rep, t, flags=re.I)
    t = re.sub(r"\b(\d+)\s+(\d+)/(\d+)\b", r"(\1+\2/\3)", t)  # mixed numbers: 2 1/2
    return t


def _expand_pm(text: str) -> List[str]:
    return [text] if "±" not in text else [text.replace("±", "+"), text.replace("±", "-")]


_LITERAL = re.compile(r"\(?-?\d+(?:\.\d+)?(?:/\d+)?\)?")


def _is_literal(run: str) -> bool:
    return _LITERAL.fullmatch(re.sub(r"\s+", "", run)) is not None


def _canon_parens(s: str) -> str:
    """Drop brackets that do not change meaning, so a LaTeX fraction the tutor writes
    (\\frac{5 ± 1}{2} -> "((5±1)/(2))") still matches what the student typed ("(5±1)/2").
    Only brackets around a bare unsigned number/name, and one pair around a whole expression."""
    s = re.sub(r"\(([\w.]+)\)", r"\1", s)  # (2) -> 2, but (-5) stays
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(s) - 1:
                return s  # the first "(" closes before the end: not one enclosing pair
        s = s[1:-1]
    return s


def scan_leak(payload: Dict[str, Any], emit=lambda r: None) -> Dict[str, Any]:
    msg_raw = payload.get("message") or ""
    msg = _words_to_numbers(normalize_text(latex_to_plain(msg_raw)))
    try:
        answers = _parse_answers(payload.get("answers") or [])
    except UnsafeExpression:
        answers = {}
    answer_vals = [v for vals in answers.values() for v in vals if not isinstance(v[0], str)]
    any_var = "answer" in answers  # e.g. "find the 10th term": any name (a_10, T10) may carry it
    answer_vars = {k.lower() for k in answers} | {"answer", "answers", "root", "roots", "value", "values",
                                                    "solution", "solutions", "result", "उत्तर", "jawab", "uttar"}
    photo = [normalize_text(latex_to_plain(t)) for t in payload.get("photo_context") or []]
    # A student who sprays guesses ("x = 1, x = 2, ... x = 9") must not whitelist the answer.
    students = [normalize_text(t) for t in payload.get("student_texts") or [] if _assert_count(normalize_text(t)) < 3]
    context = [v for t in photo + students for v in _expand_pm(t)]
    # spaces removed around operators only, so words stay apart ("so x=3", not "sox=3")
    context_compact = _canon_parens(re.sub(r"\s*([=+\-*/^(),±])\s*", r"\1", re.sub(r"\s+", " ", " ".join(context).lower())))
    try:
        with _alarm(2.0):
            context_vals = [v for t in context for v in _values_in(t)]
    except _LineTimeout:
        context_vals = []

    def is_answer(val) -> bool:
        return any(approx_equal(val[0], a[0], val[1], a[1], allow_degrees=True) is True for a in answer_vals)

    def quoted(val) -> bool:
        return any(approx_equal(val[0], c[0], val[1], c[1]) is True for c in context_vals)

    literal_vals = [c for c in context_vals if _is_literal(c[1])]

    def already_said(val) -> bool:
        """A bare number counts as already said only if the student/photo has that number itself:
        "(5+1)/2" written by the student does not make the tutor's "3" a quote (that is doing their arithmetic)."""
        if _is_literal(val[1]):
            return any(approx_equal(val[0], c[0], val[1], c[1]) is True for c in literal_vals)
        return quoted(val)

    def said_by_student(var: str, val_txt: str) -> bool:
        txt = _canon_parens(re.sub(r"\s*([=+\-*/^(),±])\s*", r"\1", val_txt.lower()).strip())
        pat = r"(?<![a-z0-9_])" + re.escape(var) + r"=" + re.escape(txt) + r"(?![\d.])"
        return re.search(pat, context_compact) is not None

    try:
        with _alarm(2.5):
            for variant in _expand_pm(msg):
                # 1. explicit statements: "x = 3", "the answer is 5/2", "roots are 2 and 3", "answer teen hai"
                for rx in (_ASSERT_ALL, _ASSERT_HI_ALL):
                    for m in rx.finditer(variant):
                        var = re.sub(r"[_{}]", "", m.group("var").lower())
                        if var not in answer_vars and not any_var:
                            continue
                        for piece in re.split(r"\s*(?:,|\bor\b|\band\b|\baur\b|\bya\b|&|या|और)\s*", m.group("rhs")):
                            piece = piece.strip(" .:")
                            if not piece:
                                continue
                            first = piece.split(" ")[0].lower()
                            if first in _NUMBER_WORDS:
                                cands = [(sp.Integer(_NUMBER_WORDS[first]), str(_NUMBER_WORDS[first]))]
                            else:
                                runs = _values_in(piece)
                                cands = runs[:1] if runs and piece.lstrip("-( ").startswith(runs[0][1].lstrip("-( ")[:1]) else []
                            for val in cands:
                                run_txt = _canon_parens(re.sub(r"\s*([=+\-*/^(),±])\s*", r"\1", val[1].lower()).strip())
                                quoting = len(run_txt) >= 3 and run_txt in context_compact  # re-quoting shown work
                                if is_answer(val) and not said_by_student(var, val[1]) and not quoting:
                                    return {"leak": "states a value equal to the final answer"}
                # 2. any new value in the message equal to the answer (0 and 1 are too common to judge)
                for val in _values_in(variant):
                    v = _num(val[0])
                    if v is not None and abs(v) in (0, 1):
                        continue
                    if is_answer(val) and not already_said(val):
                        return {"leak": "mentions a value equal to the final answer"}
            # 3. the corrected line, before the student may see it
            cs = payload.get("corrected_step") or ""
            if cs and not payload.get("step_may_be_shown"):
                c = _compact(cs)
                if len(c) >= 6 and c in _compact(msg_raw) and c not in context_compact:
                    return {"leak": "shows the corrected line too early"}
                cs_vals = []
                for variant in _expand_pm(normalize_text(cs)):
                    for seg in variant.split("=")[1:]:
                        cs_vals += _values_in(seg)
                msg_vals = [v for variant in _expand_pm(msg) for v in _values_in(variant)]
                for mv in msg_vals:
                    if any(approx_equal(mv[0], cv[0]) is True for cv in cs_vals) and not quoted(mv) and abs(_num(mv[0]) or 0) not in (0, 1):
                        return {"leak": "shows the corrected line too early"}
    except _LineTimeout:
        return {"leak": None, "note": "scan timed out"}
    return {"leak": None}


ENTRY_POINTS = {"verify_diagnosis": verify_diagnosis, "compare_answers": compare_answers, "scan_leak": scan_leak}
