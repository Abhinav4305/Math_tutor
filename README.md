# Seekho Maths Tutor: "where did my thinking break?"

A web prototype for Class 10 maths. A student uploads a photo of a question and their handwritten attempt. The tutor reads the attempt **exactly as written**, finds the **first line where the reasoning broke**, points at that line **on the student's own photo**, and coaches the student to fix it themselves. It escalates help only as far as needed, and never hands over the final answer.

**Demo video:** _add your link here (YouTube unlisted, or Google Drive set to "Anyone with the link")_

---

## Quick start

Requires Python 3.10+.

```bash
git clone <this-repo> && cd <repo-folder>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your Gemini API key in .env (GEMINI_API_KEY)
python run.py               # http://localhost:8000
```

The tutor works only from photos uploaded from your device (phone camera or files). No handwriting at hand? Two example notebook photos are in `samples/`: upload one of them like any other photo.

**Gemini free tier limits.** A free AI Studio key allows about 15 requests a minute and 500 a day per model. One photo plus a short conversation uses roughly 8 to 15 requests, so the free tier covers one student at a time and about 40 to 60 problems a day. For a class, enable billing on the Google Cloud project behind the key.

Run the tests (offline, no API key needed):

```bash
pip install -r requirements-dev.txt
pytest -q
```

Configuration (all optional except the key) is documented in `.env.example`. Use `python run.py` rather than plain `uvicorn`: it only trusts `X-Forwarded-For` when `SEEKHO_TRUST_PROXY=1`, so clients cannot fake their IP to dodge the rate limit.

### Model and settings

The tutor runs on **Google Gemini** by default (`SEEKHO_LLM_BACKEND=gemini`, key in `GEMINI_API_KEY`).

| Setting | Default | What it does |
|---|---|---|
| `SEEKHO_MODEL` | `gemini-3.5-flash-lite` | Reads the photo and diagnoses the attempt |
| `SEEKHO_CHAT_MODEL` | same as `SEEKHO_MODEL` | Every chat turn (checker + tutor) |
| `SEEKHO_EFFORT_READ` | `medium` | Thinking depth when reading the photo |
| `SEEKHO_EFFORT_DIAGNOSE` | `high` | Thinking depth when diagnosing |
| `SEEKHO_EFFORT_CHECKER` | `low` | Thinking depth when judging the student's reply |
| `SEEKHO_EFFORT_TUTOR` | `low` | Thinking depth when writing the tutor's reply |

On start-up the server checks the key and model names with Google (a model lookup, which uses no quota) and logs the result. If either is rejected, the page shows "The tutor isn't set up yet" and uploads are refused at once, so a wrong key is caught before a student waits on it.

Thinking depth is `minimal`, `low`, `medium` or `high`. Less thinking gives faster replies. If a model does not accept `minimal`, the call falls back to `low`.

Why `gemini-3.5-flash-lite`: Google has retired `gemini-2.5-flash` and now serves `gemini-3.5-flash-lite` for that name, so the app names the model that actually answers. In testing it was both accurate and the fastest model available on the key; newer Gemini models were 5 to 10 times slower and often overloaded.

Claude is still supported: set `SEEKHO_LLM_BACKEND=anthropic` and `ANTHROPIC_API_KEY` (default model `claude-opus-5-5`).

---

## How it works

```
photo(s) ──► 1. READ        vision model transcribes VERBATIM (mistakes kept), with line positions
             2. CONFIRM     student checks "is this what you wrote?" and fixes misreadings
             3. DIAGNOSE    model solves independently, finds the FIRST broken line + error type
                 └─ VERIFY  SymPy re-checks the answer and each line; on conflict, re-diagnose once;
                            SymPy then overrules what it can prove (wrong answer key, false "correct")
             4. TUTOR LOOP  each reply:  CHECKER (knows answer)  →  POLICY (plain Python)
                                          →  TUTOR (never sees answer)  →  LEAK GUARD
```

### Design decisions (and why)

1. **Confirm the transcript before diagnosing.** The most dangerous failure in this product is the vision model *silently correcting* the student's handwriting (reading `5x` where the student wrote `6x`). The error then disappears. The reader is told to keep mistakes, unclear characters are flagged in yellow, and the student confirms the transcript. Diagnosis then runs on the confirmed text, not on the photo.
2. **Point at the line on the student's own photo.** The broken line glows red with a 👉 on the photo, and a crop of that line appears in the chat (so phone users see it without scrolling). Lines that merely inherit the mistake are shaded amber.
3. **The model's maths is double-checked with SymPy, and the checks are tuned for school maths.**
   - **What is checked:** that the reference answer solves the question (SymPy solves it itself where it can), whether the student's answer matches, and each line (calculations, identities, equations, stated roots).
   - **What counts as correct:** degrees (`sin 30 = 1/2`), rounding (`1/3 = 0.33`), `π ≈ 22/7`, one root per line, labels like `D =` / `AB =` / `P(E) =`, units and `%`. Correct work is never flagged. When in doubt, a line is skipped.
   - **When SymPy and the model disagree:** the model re-diagnoses once. After that, SymPy overrules anything it can prove, and the UI says so honestly.
4. **The tutor cannot leak an answer it was never given.** Assessment and conversation are split:
   - the **checker** knows the answer, outputs only structured JSON, and never talks to the student
   - the **tutor** writes the messages and is never shown the final answer
   - the **leak guard** compares *values*, not strings, so it catches `\dfrac{5}{2}`, `2.50`, `5÷2`, `θ = 30°`, "teen aur do hai" and "x comes out as three". It ignores line numbers, exponents, ordinals, and numbers the student already wrote.
   - The API never sends the answer or the corrected step to the browser.
5. **A deterministic hint ladder, not "be Socratic" in a prompt.** Plain Python (`decide()` in `app/tutor.py`) chooses the teaching move:

   `LOCATE → FOCUS → CONCEPT (counterexample) → PARALLEL EXAMPLE (different numbers) → SHOW STEP (only that one line)`

   - **Escalation:** each non-progress turn climbs one rung, and rungs are never skipped.
   - **No escalation for:** off-topic messages, a concept question (which jumps straight to CONCEPT), a student disputing the diagnosis, or a first "what do I do next?" after a fix (the tutor names the next step instead).
   - **Checking understanding:** a fix with no reasoning gets a "why?". Typing the textbook answer without fixing the flagged line is not "done".
   - **Ending:** only SymPy-verified answers end the problem.
   - **Student who gets it quickly:** LOCATE → fix with a reason → continue → done, about 3 turns.
   - **Student who stays confused:** climbs to SHOW STEP (the corrected line is always shown, with `?` where the final value goes) and gets help on each following step. If they are still stuck after that, they get a worked solution plus a practice question, rather than looping forever.
6. **Different errors, different help.** Error types: careless slip, conceptual misconception, copied the question wrong, wrong set-up (word problems), wrong method, missing justification (proofs), incomplete. A slip gets a light nudge; a misconception gets a counterexample; a wrong method starts at "what is the question asking?". Other independent mistakes in the photo are handled one after another.
7. **Correct work is never "corrected".** There's an explicit *correct* verdict. A valid alternative method is not an error. If the student says "my line 4 is right!" and they are, the tutor apologises and moves on.
8. **Indian classrooms.** Replies can be in English, Hindi (Devanagari) or Hinglish, switchable mid-conversation, with maths terms kept in English.

### Robustness (hardened after a 4-agent stress test, see `docs/`)

- **Atomic turns:** a failed model call rolls the turn back, so a retry never skips a hint level.
- **Images:**
  - HEIC is accepted, EXIF rotation is fixed, and photos are shrunk in the browser before upload.
  - On the server, the pixel count is checked before decoding, JPEGs are decoded at reduced size, and at most 4 decode at once.
  - Bodies larger than the limit are refused before they are spooled to disk.
- **SymPy sandbox:** strings from the model are untrusted (`parse_expr` uses `eval`). They pass a strict allowlist, then run in a child process with memory/CPU caps, a per-line alarm and a wall-clock timeout. Partial results survive a timeout, and concurrency is capped at one sandbox per CPU.
- **Capacity:** model calls run on their own bounded pool with a queue limit, so page loads stay fast while students wait, and an overloaded server says "busy" at once instead of hanging. The rate limit is generous enough for a whole class behind one school IP. Active students are never evicted.
- **Prompt injection:** student text reaches the models HTML-escaped inside tags, so it cannot close a tag. Turn instructions use a separate system channel, and instructions written on the page are flagged.
- **Web:** CSP, no CDN (KaTeX is bundled and loads after the page is usable), gzip, no `/openapi.json`, and no-store for student photos.
- **Frontend:** a refresh resumes the lesson, a failed send offers Retry, an expired session offers "Start again", the controls are keyboard accessible, and there are screen-reader cues for the highlighted line.
- **Privacy:** photos stay in memory only for the session (2 h) and are never written to disk by the app.

### Known limitations

- **No database:** sessions live in memory, so they're lost on restart, and the app runs as a single process. Production would use Redis or a database.
- **Two model calls per chat turn:** the checker and the tutor run one after the other. Measured with `gemini-3.5-flash-lite`: about 3 s to read a photo, about 11 s to diagnose and write the first hint, and about 7 s per chat reply.
- **Free tier limits:** a free Gemini key allows 15 requests a minute and 500 a day per model, which covers one student at a time. A class needs billing enabled.
- **Some replies take a second draft.** When the tutor's draft would give away the answer (usually by working out the student's next step for them), the leak guard rejects it and tells the tutor why, and the tutor rewrites it. That adds a few seconds. Only if the rewrite also leaks does the student get a safe stock reply such as "Good. What is the next step?". In the latest test (64 replies) 4 drafts were rewritten and no stock replies were sent.
- **Proofs and diagrams** can't be checked by SymPy, so they rely on the model alone.
- **Highlight positions** are estimated by the vision model; the transcript list is the source of truth.
- **The leak guard is heuristic.** It catches about 94% of a 50-case red-team set; it misses answers spelled out in words with arithmetic ("forty minus one") or as split digits.
- **Tested on synthetic pages only:** on 23 generated notebook pages (all error types, correct work, a word problem and a Hindi page), Gemini diagnosed 39 of 39 runs correctly and read 148 of 149 lines exactly. Real handwriting is messier, so check with real photos too. The automated tests and stress tests use a scripted stub.

---

## Project layout

```
app/
  main.py           FastAPI routes, LLM worker pool, body limit, rate limiting, security headers
  tutor.py          pipeline: read → diagnose+verify+overrules → policy (decide) → tutor turn + leak guard
  prompts.py        system prompts for READER / DIAGNOSER / CHECKER / TUTOR
  schemas.py        Pydantic schemas (structured model outputs + API payloads)
  llm.py            model wrappers: Gemini (default) and Anthropic (structured outputs, timeouts, error mapping)
  verifier.py       sandboxed child-process runner for SymPy (partial results, concurrency cap)
  verifier_core.py  safe parsing, school-maths tolerant checks, answer comparison, leak scan
  guard.py          answer-leak guard (sandboxed value scan + fallback)
  images.py         upload validation / orientation / resizing
  store.py          in-memory sessions + rate limiter
run.py              entry point (safe proxy-header handling, .env loading)
static/             single-page frontend (vanilla JS), bundled KaTeX
samples/            two example notebook photos to upload for a demo (also used by the tests)
scripts/make_samples.py   generates the example photos in samples/
tests/              pytest suite (uses tests/fake_llm.py, a scripted offline stub)
docs/               stress-test findings and how each was resolved (PDF)
```

## Credits

- [Google Gen AI SDK](https://github.com/googleapis/python-genai) (Apache-2.0): Gemini API client
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) (MIT): Claude API client (optional backend)
- [FastAPI](https://fastapi.tiangolo.com/) (MIT), [Uvicorn](https://www.uvicorn.org/) (BSD-3), python-dotenv (BSD-3)
- [SymPy](https://www.sympy.org/) (BSD-3): symbolic verification
- [Pillow](https://python-pillow.org/) (MIT-CMU), [pillow-heif](https://github.com/bigcat88/pillow_heif) (BSD-3): image handling
- [KaTeX](https://katex.org/) (MIT): maths rendering, bundled in `static/vendor/katex`
- [Kalam](https://fonts.google.com/specimen/Kalam) font by the Indian Type Foundry (SIL OFL 1.1): used only to generate the example photos in `samples/`
- Built with help from AI coding tools.
