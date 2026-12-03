# Demo script (≤ 5 minutes)

Record with the real model (`ANTHROPIC_API_KEY` set). Never record in `SEEKHO_LLM_BACKEND=fake` mode: the yellow banner shows when the stub is on. Use a **real handwritten photo** for at least one student; the bundled samples are synthetic.

Model replies vary between runs. Rehearse each path 2–3 times, and keep the take where the AI behaves as below.

## 0:00–0:30 · The idea
"Most AI tools print a perfect solution. A teacher points at the one line where your thinking broke. That's what this does."

## 0:30–2:00 · Student 1, who gets it quickly
Photo: `quadratic_sign_error.jpg` (or your own: the quadratic formula with −b written as −5 when b = −5).

1. Upload. On the **"Is this what you wrote?"** screen, point out that it kept the mistake on line 4.
2. Confirm. Show the red band and 👉 on line 4 of the photo, the amber "inherits the mistake" lines, and the "✓ Algebra double-checked" badge.
3. Tutor: *LOCATE*, a light nudge on line 4.
4. Type: `oh wait, -b is +5, so x = (5 ± 1)/2`
   - If the tutor asks "why?" (EXPLAIN_BACK), type: `because b is -5 so minus b is plus 5`
5. Tutor asks for the next step. Type: `x = 6/2 = 3 or x = 4/2 = 2`
6. **DONE**: it celebrates and shows the takeaway card.

## 2:00–4:00 · Student 2, who stays confused
Photo: `ap_nth_term.jpg` (uses aₙ = a + nd).

1. Upload and confirm. Line 2 is highlighted; the badge says "Concept to revisit".
2. Type `I don't get it`. The ladder moves to **Focus**.
3. Type `is it 3 + 10 × 4 again?`. **Concept**: a counterexample, such as the 1st term.
4. Type `idk` (or tap "I don't understand"). **Parallel example** with different numbers.
5. Type `just tell me the answer`. It still won't give it: **Show step** reveals only the corrected formula line.
6. Type `a10 = 3 + 9 × 4 = 39`. **Done**.

Point at the ladder bar as it climbs, and note that the final answer never appeared before the student wrote it.

## 4:00–5:00 · Under the hood (show README diagram)
- Transcript confirmation, so the AI never "fixes" your handwriting
- SymPy double-check of the model's maths
- The checker knows the answer and the tutor doesn't, plus the leak guard
- Hindi / Hinglish toggle (switch it on for one reply)
