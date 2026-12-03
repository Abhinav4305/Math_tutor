# Seekho Maths Tutor: "where did my thinking break?"

A web prototype for Class 10 maths. A student uploads a photo of a question and their handwritten attempt. The tutor reads the attempt **exactly as written**, finds the **first line where the reasoning broke**, points at that line **on the student's own photo**, and coaches the student to fix it themselves. It escalates help only as far as needed, and never hands over the final answer.

**Demo video:** _add your link here (YouTube unlisted, or Google Drive set to "Anyone with the link")_

---

## Quick start

Requires Python 3.10+.

```bash
git clone <this-repo> && cd seekho-tutor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your Anthropic API key in .env
uvicorn app.main:app --env-file .env --port 8000
```

Open http://localhost:8000. No photo handy? Open **"Try a sample notebook page"** on the first screen.

Run the tests (offline, no API key needed):

```bash
pip install -r requirements-dev.txt
pytest -q
```

Configuration (all optional except the key) is documented in `.env.example`.

---

## How it works

```
photo(s) ──► 1. READ        vision model transcribes VERBATIM (mistakes kept), with line positions
             2. CONFIRM     student checks "is this what you wrote?" and fixes misreadings
             3. DIAGNOSE    model solves independently, finds the FIRST broken line + error type
                 └─ VERIFY  SymPy re-checks the answer and each line; on conflict, re-diagnose once
             4. TUTOR LOOP  each reply:  CHECKER (knows answer)  →  POLICY (plain Python)
                                          →  TUTOR (never sees answer)  →  LEAK GUARD
```

### Design decisions (and why)

1. **Confirm the transcript before diagnosing.** The most dangerous failure in this product is the vision model *silently correcting* the student's handwriting (reading `5x` where the student wrote `6x`). The error then disappears. The reader is told to keep mistakes, unclear characters are flagged in yellow, and the student confirms the transcript. Diagnosis then runs on the confirmed text, not on the photo.
2. **Point at the line on the student's own photo.** The reader returns a vertical band for each line. The broken line glows red with a 👉, and the lines that merely inherit the mistake are shaded amber, because they are not separate errors.
3. **The model's maths is double-checked with SymPy.** Language models make arithmetic and algebra slips too. Wherever a step can be expressed symbolically, SymPy checks it deterministically:
   - that the reference answer satisfies the question
   - whether the student's answer matches it
   - and, line by line, that numerical calculations are equal, that rewrites are true identities, and that equations keep the question's solution set (this catches "divided by x and lost the root x = 0")

   If SymPy disagrees with the model, for example if the model says "correct" but the student's answer doesn't match, the model re-diagnoses once with the disagreement spelled out. The UI shows "✓ Algebra double-checked" only when they agree.
4. **The tutor cannot leak an answer it was never given.** Assessment and conversation are split:
   - the **checker** knows the answer, outputs only structured JSON, and never talks to the student
   - the **tutor** writes the messages and is never shown the final answer
   - a deterministic **leak guard** scans every tutor message for the verified answer (and for the corrected line, before it is allowed). On a hit it regenerates once, then falls back to a safe template.

   The API never sends the answer or the corrected step to the browser, so a student can't read it in DevTools.
5. **A deterministic hint ladder, not "be Socratic" in a prompt.** Plain Python (`decide()` in `app/tutor.py`) chooses the teaching move:

   `LOCATE → FOCUS → CONCEPT (counterexample) → PARALLEL EXAMPLE (different numbers) → SHOW STEP (only that one line)`

   Each non-progress turn ("I don't get it", a wrong fix, "just tell me") climbs one rung, and rungs are never skipped. Off-topic chatter does not escalate. A concept question jumps straight to CONCEPT. A fix with no reasoning triggers "why does that work?", because a guess is not understanding. A new mistake later restarts the ladder for that mistake.
   - **Student who gets it quickly:** LOCATE → fix with a reason → continue → done, about 3 turns.
   - **Student who stays confused:** climbs to SHOW STEP and still does the rest of the steps, with per-step support.
6. **Different errors, different help.** Errors are classified as careless slip, conceptual misconception, copied the question wrong, wrong method, or incomplete. A careless slip gets a light nudge ("look at line 4 again"); a misconception gets a counterexample that breaks the student's rule.
7. **Correct work is never "corrected".** There's an explicit *correct* verdict. The diagnoser is told that a different valid method is not an error, and SymPy vetoes a false "correct" or a false "error".
8. **Indian classrooms.** Replies can be in English, Hindi (Devanagari) or Hinglish, switchable mid-conversation. The reader also transcribes Hindi words in the student's script.

### Robustness

- **Images:** HEIC (iPhone) supported; EXIF rotation fixed; large photos downscaled; blank, tiny, corrupt, non-image and "decompression bomb" files rejected with friendly messages. Up to 3 photos per question.
- **SymPy runs on untrusted strings**, because they come from the model, which read them from a photo, and `parse_expr` uses `eval`. Input passes a strict character and identifier allowlist and then runs in a separate process with a memory cap and a hard timeout, so `9^9^9^9` cannot hang the server.
- **Prompt injection:** text in the photo or chat is wrapped as data. Turn instructions arrive through a separate system channel. Instructions written on the page are flagged to the student.
- **Other protections:** per-IP rate limit, per-session lock (no double submits), turn cap, message size limits, CSP and security headers, no CDN dependencies (KaTeX is bundled), and friendly messages for every API failure.
- **Privacy:** photos stay in memory only for the session (2 h) and are never written to disk by the app. The web framework may briefly spool large uploads to a temp file during the request.

### Known limitations

- Sessions live in memory: they're lost on restart, and the app runs as a single process. Production would use Redis or a database.
- Every chat turn makes two sequential model calls (checker + tutor), so latency is noticeable. `SEEKHO_CHAT_MODEL` can point at a faster model.
- Geometry proofs and diagrams can't be checked by SymPy, so they rely on the model alone.
- Line highlight positions are estimated by the vision model and can be off by a line on dense pages. The transcript list is the source of truth.
- The leak guard is heuristic. It catches stated answers and new numbers equal to the answer, but not an answer described in words.

---

## Project layout

```
app/
  main.py           FastAPI routes, rate limiting, security headers, error mapping
  tutor.py          pipeline: read → diagnose+verify → policy (decide) → tutor turn + leak guard
  prompts.py        system prompts for READER / DIAGNOSER / CHECKER / TUTOR
  schemas.py        Pydantic schemas (structured model outputs + API payloads)
  llm.py            Anthropic SDK wrapper (structured outputs, refusal fallback, error mapping)
  verifier.py       sandboxed child-process runner for SymPy
  verifier_core.py  safe parsing + symbolic checks
  guard.py          answer-leak guard
  images.py         upload validation / orientation / resizing
  store.py          in-memory sessions + rate limiter
static/             single-page frontend (vanilla JS), bundled KaTeX, sample pages
scripts/make_samples.py   generates the synthetic notebook photos
tests/              pytest suite (uses tests/fake_llm.py, a scripted offline stub)
DEMO_SCRIPT.md      the two-student demo, step by step
```

## Credits

- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) (MIT): Claude API client
- [FastAPI](https://fastapi.tiangolo.com/) (MIT), [Uvicorn](https://www.uvicorn.org/) (BSD-3)
- [SymPy](https://www.sympy.org/) (BSD-3): symbolic verification
- [Pillow](https://python-pillow.org/) (MIT-CMU), [pillow-heif](https://github.com/bigcat88/pillow_heif) (BSD-3): image handling
- [KaTeX](https://katex.org/) (MIT): maths rendering, bundled in `static/vendor/katex`
- [Kalam](https://fonts.google.com/specimen/Kalam) font by the Indian Type Foundry (SIL OFL 1.1): used only to generate the sample notebook images
- Built with help from AI coding tools.
