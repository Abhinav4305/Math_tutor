"""Answer-leak guard: a deterministic last line of defence.

The tutor model is never given the final answer, but it can still work it out
(it is a strong model and it sees the question). Before a tutor message
reaches the student, we look for the verified final answer in it.

Heuristics, chosen to avoid false alarms:
  * "x = 3"-style statements of an answer value are always a leak, unless the
    student wrote exactly that themselves.
  * A bare number equal to the answer is a leak only if that number appears
    nowhere in the question, the student's work or the student's messages
    (otherwise the tutor is just quoting the student).
  * Before SHOW_STEP, the corrected line itself must not appear.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional


def _norm(s: str) -> str:
    s = s.lower()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"[$\\{}]", "", s).replace("−", "-")
    s = re.sub(r"\s+", " ", s)
    # Drop spaces around operators only, so words stay separate ("is x=3", not "isx=3").
    s = re.sub(r"\s*([=+\-*/^(),±])\s*", r"\1", s)
    s = re.sub(r"\((-?[\w.]+)\)", r"\1", s)  # (5)/(2) -> 5/2
    return s.strip()


def _number_tokens(text: str) -> set:
    return set(re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?(?:/\d+)?(?!\d)(?!\.\d)", text.replace("−", "-")))


def find_leak(
    message: str,
    answer_forms: Iterable[str],
    context_texts: Iterable[str],
    corrected_step: str = "",
    step_may_be_shown: bool = False,
) -> Optional[str]:
    """Returns a short description of what leaked, or None."""
    forms: List[str] = [f.strip() for f in answer_forms if f and f.strip()]
    context = " \n ".join(t for t in context_texts if t)
    context_norm = _norm(context)
    context_numbers = _number_tokens(context)
    msg = message.replace("−", "-")
    msg_norm = _norm(msg)

    for f in forms:
        f_norm = _norm(f)
        if not f_norm:
            continue
        # 1. "<var> = <answer>" (x = 3, x=3, $x = 3$, a_{10} = 39)
        pattern = r"(?<![\w.])[a-z](?:_?\w{0,3})?=" + re.escape(f_norm) + r"(?!\d)(?!\.\d)"
        for m in re.finditer(pattern, msg_norm):
            if m.group(0) not in context_norm:
                return f"states the answer value {f}"
        # 2. a bare number equal to the answer that the student never wrote
        if re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", f):
            if f in _number_tokens(msg) and f not in context_numbers:
                return f"mentions the answer value {f}"
        # 3. non-numeric answers (e.g. 2*sqrt(3)) appearing verbatim
        elif len(f_norm) >= 3 and f_norm in msg_norm and f_norm not in context_norm:
            return f"mentions the answer {f}"

    if corrected_step and not step_may_be_shown:
        cs = _norm(corrected_step)
        if len(cs) >= 6 and cs in msg_norm and cs not in context_norm:
            return "shows the corrected step before the student tried"
    return None
