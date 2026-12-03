"""Answer-leak guard: a deterministic last line of defence.

The tutor model is never given the final answer, but it can still work it out
(it sees the question). Before a tutor message reaches the student we scan it.

The scan (verifier_core.scan_leak, run in the SymPy sandbox) compares VALUES,
not strings. LaTeX is converted first (\\dfrac, {a\\over b}, \\sqrt, ÷, %,
Devanagari digits), every maths-looking run of the message is evaluated, and
each value is compared with the verified answer, allowing for decimals,
pi ~ 22/7 and degrees. It flags:
  1. explicit statements: "x = 3", "the answer is 5/2", "roots are 2 and 3",
     "x is three", unless the student wrote that exact statement themselves;
  2. any value equal to the answer that does not appear in the question, the
     student's work or the student's (non-spammy) messages;
  3. the corrected line before SHOW_STEP.
It ignores line/step numbers ("line 3"), exponents (x^2), subscripts (a_10),
ordinals (10th) and numbers the student or the question already used.
Messages where the student sprays guesses ("x = 1, x = 2, ..., x = 9") are
not allowed to whitelist the answer.

If the sandbox is unavailable, a simpler in-process check is used instead.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from .verifier import run_check


def find_leak(
    message: str,
    answers: List[Dict[str, str]],
    photo_context: Iterable[str],
    student_texts: Iterable[str] = (),
    corrected_step: str = "",
    step_may_be_shown: bool = False,
) -> Optional[str]:
    """Returns a short description of what leaked, or None."""
    payload = {
        "message": message,
        "answers": answers,
        "photo_context": list(photo_context),
        "student_texts": list(student_texts),
        "corrected_step": corrected_step,
        "step_may_be_shown": step_may_be_shown,
    }
    res = run_check("scan_leak", payload, timeout=4.0)
    if res.get("ok") and not res.get("partial"):
        return res["result"].get("leak")
    return _simple_scan(payload)


def contains_answer_literally(text: str, answers: List[Dict[str, str]]) -> bool:
    """True if the final answer is WRITTEN in `text` (not merely computable from it).
    Used for the SHOW_STEP fallback: "x = (5 ± 1)/2" may be shown, "x = 3" may not."""
    nums = set()
    for a in answers or []:
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?\s*", str(a.get("value", "")))
        if m:
            nums.add(round(float(m.group(1)) / (float(m.group(2)) if m.group(2) else 1.0), 9))
    for m in re.finditer(r"(?<![\d.^_a-zA-Z])(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?(?![\d.])", _norm(text)):
        val = round(float(m.group(1)) / (float(m.group(2)) if m.group(2) else 1.0), 9)
        before = _norm(text)[: m.start()]
        if val in nums and not re.search(r"(line|step)\s*$", before) and not before.rstrip().endswith(("(", "±", "+", "-", "*", "/")):
            return True
    return False


# ---------------------------------------------------------------------------
# Fallback: string-level scan (no SymPy). Less precise, errs on the safe side.
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    s = s.lower().replace("−", "-")
    s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"[$\\{}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"\s*([=+\-*/^(),])\s*", r"\1", s).strip()


def _numbers(text: str) -> set:
    return set(re.findall(r"(?<![\d.^_a-z])-?\d+(?:\.\d+)?(?:/\d+)?(?!\d)(?!\.\d)", _norm(text)))


def _simple_scan(p: Dict) -> Optional[str]:
    forms = {str(a.get("value", "")).replace(" ", "") for a in p["answers"] or []}
    context = " ".join(list(p["photo_context"]) + list(p["student_texts"]))
    ctx_norm, ctx_nums = _norm(context), _numbers(context)
    msg = _norm(p["message"])
    msg = re.sub(r"(line|step|q)\s*\d+", " ", msg)  # line numbers are never values
    for f in forms:
        if not f:
            continue
        for m in re.finditer(r"(?<![\w.])[a-z](?:_?\w{0,3})?=" + re.escape(f) + r"(?!\d)(?!\.\d)", msg):
            if m.group(0) not in ctx_norm:
                return "states a value equal to the final answer"
        if re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", f) and f in _numbers(msg) and f not in ctx_nums:
            return "mentions a value equal to the final answer"
    cs = _norm(p.get("corrected_step") or "").replace(" ", "")
    if cs and not p.get("step_may_be_shown") and len(cs) >= 6 and cs in msg.replace(" ", "") and cs not in ctx_norm.replace(" ", ""):
        return "shows the corrected line too early"
    return None
