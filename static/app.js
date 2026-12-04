/* Seekho Maths Tutor — frontend.
 *
 * Plain JS, no build step. Rules:
 *  - Text from the model or the student is only ever inserted with textContent
 *    (never innerHTML). KaTeX then renders $...$ maths in TUTOR messages only.
 *  - Every request can be cancelled (AbortController) and has a client timeout.
 *  - The session id lives in sessionStorage, so a refresh resumes the lesson.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const MAX_FILES = 3;
  const MAX_UPLOAD = 10 * 1024 * 1024;
  const LADDER = ["Locate", "Focus", "Concept", "Example", "Show step"];
  const LADDER_HINT = [
    "Points at the line to re-check",
    "Asks about the exact step or rule",
    "Explains the idea behind it",
    "Works a similar example",
    "Shows the corrected line",
  ];
  const STORE_KEY = "seekho.session";
  const IS_TOUCH = window.matchMedia("(pointer: coarse)").matches;

  const state = {
    files: [],          // File objects chosen for upload
    sessionId: null,
    images: [],         // [{url, width, height}]
    read: null,         // transcript returned by the server
    confirmedLines: null,
    diagnosis: null,
    stage: null,
    busy: false,
    controller: null,   // AbortController of the request in flight
    crop: null,         // data URL of the highlighted line
  };

  // ------------------------------------------------------------------ utils

  function el(tag, props = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "dataset") Object.assign(node.dataset, v);
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    for (const c of children) if (c) node.append(c);
    return node;
  }

  function renderMath(node) {
    if (!window.renderMathInElement) return;
    try {
      window.renderMathInElement(node, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
        trust: false,
      });
    } catch (_) { /* leave plain text */ }
  }

  let toastTimer = null;
  function toast(msg, ms = 6000) {
    const t = $("toast");
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (t.hidden = true), ms);
  }

  function show(screen) {
    for (const s of ["upload", "busy", "confirm", "tutor"]) $("screen-" + s).hidden = s !== screen;
    window.scrollTo({ top: 0, behavior: "smooth" });
    const heading = { upload: "h-upload", busy: "busy-title", confirm: "h-confirm", tutor: "h-tutor" }[screen];
    setTimeout(() => $(heading) && $(heading).focus({ preventScroll: true }), 50);
  }

  let busyTimer = null;
  function busy(title, steps) {
    show("busy");
    $("busy-title").textContent = title;
    let i = 0;
    $("busy-step").textContent = steps[0] || "";
    clearInterval(busyTimer);
    busyTimer = setInterval(() => {
      i += 1;
      $("busy-step").textContent = i < steps.length ? steps[i] : "Still working on it. Thanks for waiting…";
    }, 7000);
  }
  function stopBusy() { clearInterval(busyTimer); }

  class ApiError extends Error {
    constructor(message, status, code) { super(message); this.status = status; this.code = code; }
  }

  async function api(path, opts = {}, timeoutMs = 120000) {
    const controller = new AbortController();
    state.controller = controller;
    const timer = setTimeout(() => controller.abort("timeout"), timeoutMs);
    let res;
    try {
      res = await fetch(path, { ...opts, signal: controller.signal });
    } catch (e) {
      if (controller.signal.reason === "timeout") throw new ApiError("The tutor is taking too long. Please try again.", 0, "timeout");
      if (controller.signal.aborted) throw new ApiError("Cancelled.", 0, "cancelled");
      throw new ApiError("Can't reach the server. Check your internet connection and try again.", 0, "network");
    } finally {
      clearTimeout(timer);
      if (state.controller === controller) state.controller = null;
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON */ }
    if (!res.ok) throw new ApiError((data && data.error) || `Something went wrong (${res.status}).`, res.status, data && data.code);
    return data;
  }

  function cancelInFlight() {
    if (state.controller) state.controller.abort("cancel");
    state.controller = null;
    state.busy = false;
    stopBusy();
  }

  // ------------------------------------------------- photo shrinking (client)

  /* Phone photos are 3-12 MB; on a slow network that is minutes. Shrink to a
   * 2000 px JPEG first (orientation applied). Formats the browser cannot decode
   * (e.g. HEIC on most browsers) are sent as they are; the server handles them. */
  async function shrink(file) {
    if (file.size < 1.5 * 1024 * 1024 || !/^image\/(jpeg|png|webp)$/.test(file.type)) return file;
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
      const scale = Math.min(1, 2000 / Math.max(bmp.width, bmp.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(bmp.width * scale);
      canvas.height = Math.round(bmp.height * scale);
      canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.85));
      return blob && blob.size < file.size ? new File([blob], file.name.replace(/\.\w+$/, ".jpg"), { type: "image/jpeg" }) : file;
    } catch (_) {
      return file;
    }
  }

  // ------------------------------------------------------------ upload flow

  function addFiles(list) {
    for (const f of list) {
      if (state.files.length >= MAX_FILES) { toast(`You can add up to ${MAX_FILES} photos.`); break; }
      if (f.size > MAX_UPLOAD && !/^image\/(jpeg|png|webp)$/.test(f.type)) { toast(`${f.name} is larger than 10 MB.`); continue; }
      state.files.push(f);
    }
    renderPreviews();
  }

  function renderPreviews() {
    const box = $("previews");
    box.replaceChildren();
    state.files.forEach((f, i) => {
      const img = el("img", { alt: `Photo ${i + 1}` });
      img.src = URL.createObjectURL(f);
      img.onerror = () => { img.replaceWith(el("div", { class: "note", text: `${f.name} (preview not available)` })); };
      const rm = el("button", { type: "button", "aria-label": `Remove photo ${i + 1}`, text: "×", onclick: () => { state.files.splice(i, 1); renderPreviews(); } });
      box.append(el("div", { class: "preview" }, [img, rm]));
    });
    $("btn-read").disabled = state.files.length === 0;
  }

  async function loadSamples() {
    try {
      const res = await fetch("/static/samples/manifest.json");
      if (!res.ok) return;
      const items = await res.json();
      const list = $("sample-list");
      for (const s of items) {
        const img = el("img", { alt: "", loading: "lazy" });
        img.src = `/static/samples/${s.thumb || s.file}`;
        list.append(el("button", {
          class: "sample", type: "button",
          onclick: async () => {
            const blob = await (await fetch(`/static/samples/${s.file}`)).blob();
            state.files = [new File([blob], s.file, { type: blob.type || "image/jpeg" })];
            renderPreviews();
            readWork();
          },
        }, [img, el("span", { text: s.title })]));
      }
    } catch (_) { /* samples are optional */ }
  }

  async function readWork() {
    if (state.busy || !state.files.length) return;
    state.busy = true;
    busy("Reading your work…", [
      "Preparing your photo…",
      "Straightening the photo…",
      "Copying each line exactly as you wrote it…",
      "Marking anything I'm not sure about…",
      "Almost there…",
    ]);
    try {
      const fd = new FormData();
      for (const f of state.files) {
        const small = await shrink(f);
        if (small.size > MAX_UPLOAD) throw new ApiError(`${f.name} is larger than 10 MB. Please use a smaller photo.`, 400);
        fd.append("images", small, small.name);
      }
      fd.append("language", $("language").value);
      const data = await api("/api/sessions", { method: "POST", body: fd }, 180000);
      state.sessionId = data.session_id;
      sessionStorage.setItem(STORE_KEY, data.session_id);
      state.images = data.images;
      state.read = data.read;
      renderConfirm();
      show("confirm");
    } catch (e) {
      show("upload");
      if (e.code !== "cancelled") toast(e.message);
    } finally {
      stopBusy();
      state.busy = false;
    }
  }

  // ---------------------------------------------------------- photo + bands

  function renderPhotos(container, lines, opts = {}) {
    container.replaceChildren();
    const bands = {};
    state.images.forEach((im, idx) => {
      const marked = opts.markLine != null ? ` Line ${opts.markLine} is highlighted.` : "";
      const wrap = el("div", { class: "photo-wrap" });
      const img = el("img", { alt: `Your photo ${idx + 1}.${marked}` });
      img.src = im.url;
      wrap.append(img);
      for (const ln of lines.filter((l) => l.image_index === idx)) {
        const band = el("div", { class: "band", "aria-hidden": "true" });
        band.style.top = `${ln.y_top * 100}%`;
        band.style.height = `${Math.max(ln.y_bottom - ln.y_top, 0.02) * 100}%`;
        if (opts.markLine === ln.n) {
          band.classList.add(opts.markKind || "error");
          band.append(el("span", { class: "finger", text: "👉" }));
        } else if ((opts.downstream || []).includes(ln.n)) {
          band.classList.add("downstream");
        }
        bands[ln.n] = band;
        wrap.append(band);
      }
      container.append(wrap);
    });
    return bands;
  }

  /* A crop of the highlighted line, shown inside the chat so phone users see it
   * without scrolling to the photo. */
  async function makeCrop(lineN) {
    const ln = ((state.read && state.read.lines) || []).find((l) => l.n === lineN);
    if (!ln) return null;
    const im = state.images[ln.image_index];
    if (!im) return null;
    try {
      const blob = await (await fetch(im.url)).blob();
      const bmp = await createImageBitmap(blob);
      const pad = 0.03;
      const top = Math.max(0, (ln.y_top - pad) * bmp.height);
      const h = Math.min(bmp.height - top, (ln.y_bottom - ln.y_top + 2 * pad) * bmp.height);
      const canvas = document.createElement("canvas");
      canvas.width = Math.min(900, bmp.width);
      canvas.height = Math.round(h * (canvas.width / bmp.width));
      canvas.getContext("2d").drawImage(bmp, 0, top, bmp.width, h, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL("image/jpeg", 0.85);
    } catch (_) {
      return null;
    }
  }

  // -------------------------------------------------------- confirm screen

  function renderConfirm() {
    const r = state.read;
    const bands = renderPhotos($("confirm-photos"), r.lines);
    const notes = $("read-notes");
    notes.replaceChildren();
    if (!r.is_math_attempt) notes.append(el("div", { class: "note warn", text: "I couldn't find maths working in this photo. If that's wrong, type your question and lines below." }));
    if (r.notes_for_student) notes.append(el("div", { class: "note warn", text: r.notes_for_student }));
    if (r.other_questions_on_page && r.other_questions_on_page.length)
      notes.append(el("div", { class: "note", text: `There are other questions on this page too (${r.other_questions_on_page.join(", ")}). I picked the one with the most working; edit below if you meant another.` }));
    if (r.image_contains_instructions)
      notes.append(el("div", { class: "note warn", text: "Your page contains instructions to the AI. I'll treat them as plain text." }));
    if (r.lines.some((l) => l.unclear))
      notes.append(el("div", { class: "note warn", text: "Lines in yellow were hard to read. Please check them." }));

    $("problem").value = r.problem_statement || "";
    $("line-editor").replaceChildren();
    for (const ln of r.lines) addLineRow(ln, bands);
    if (!r.lines.length) addLineRow({ n: 1, text: "", crossed_out: false });
    renumber();
  }

  function renumber() {
    [...$("line-editor").children].forEach((li, i) => { li.querySelector(".num").textContent = `${i + 1}.`; });
  }

  function addLineRow(ln, bands = {}) {
    const input = el("input", { type: "text", maxlength: "400", "aria-label": `Line ${ln.n}` });
    input.value = ln.text || "";
    if (ln.unclear && ln.unclear_reason) input.title = ln.unclear_reason;
    const crossed = el("button", { class: "x", type: "button", "aria-pressed": ln.crossed_out ? "true" : "false", title: "Mark this line as crossed out in my notebook", text: "✗ crossed" });
    crossed.addEventListener("click", () => crossed.setAttribute("aria-pressed", crossed.getAttribute("aria-pressed") === "true" ? "false" : "true"));
    const li = el("li", { class: ln.unclear ? "unclear" : "", dataset: { n: String(ln.n) } }, [
      el("span", { class: "num", "aria-hidden": "true" }),
      input,
      crossed,
      el("button", { class: "del", type: "button", title: "Insert a line below", "aria-label": `Insert a line below line ${ln.n}`, text: "+", onclick: () => {
        const ns = [...$("line-editor").children].map((x) => parseInt(x.dataset.n, 10)).filter(Number.isFinite);
        const input = addLineRow({ n: Math.max(0, ...ns) + 1, text: "", crossed_out: false });
        li.after(input.closest("li")); renumber(); input.focus();
      } }),
      el("button", { class: "del", type: "button", title: "Remove line", "aria-label": `Remove line ${ln.n}`, text: "✕", onclick: () => { li.remove(); renumber(); } }),
    ]);
    const band = bands[ln.n];
    if (band) {
      const on = () => band.classList.add("hover");
      const off = () => band.classList.remove("hover");
      li.addEventListener("mouseenter", on); li.addEventListener("mouseleave", off);
      input.addEventListener("focus", on); input.addEventListener("blur", off);
    }
    $("line-editor").append(li);
    return input;
  }

  function collectLines() {
    // Keep each line's original number (it maps to its position on the photo); new lines get fresh numbers.
    const used = new Set();
    const out = [];
    for (const li of $("line-editor").children) {
      const text = li.querySelector('input[type="text"]').value.trim();
      if (!text) continue;
      let n = parseInt(li.dataset.n, 10);
      if (!Number.isFinite(n) || used.has(n)) n = Math.max(0, ...used, ...[...$("line-editor").children].map((x) => parseInt(x.dataset.n, 10) || 0)) + 1;
      used.add(n);
      out.push({ n, text, crossed_out: li.querySelector(".x").getAttribute("aria-pressed") === "true" });
    }
    return out.slice(0, 60);
  }

  async function confirmWork() {
    if (state.busy) return;
    const lines = collectLines();
    const problem = $("problem").value.trim();
    if (!problem && !lines.length) { toast("Please type the question or at least one line of working."); return; }
    state.busy = true;
    busy("Checking your work…", [
      "Solving the question myself first…",
      "Going through your lines one by one…",
      "Double-checking the algebra with SymPy…",
      "Finding the first place it went off track…",
      "Thinking about the best hint for you…",
    ]);
    try {
      const data = await api(`/api/sessions/${state.sessionId}/confirm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ problem_statement: problem, lines }),
      }, 300000);
      state.confirmedLines = lines;
      await startTutor(data.diagnosis, data.state, [{ role: "tutor", text: data.message, move: data.state && data.state.move }]);
    } catch (e) {
      if (e.code === "expired") return sessionExpired(true);
      show("confirm");
      if (e.code !== "cancelled") toast(e.message);
    } finally {
      stopBusy();
      state.busy = false;
    }
  }

  // ---------------------------------------------------------- tutor screen

  async function startTutor(diagnosis, st, history) {
    state.diagnosis = diagnosis;
    $("chat").replaceChildren();
    $("takeaway").hidden = true;
    $("expired").hidden = true;
    renderDiagnosis();
    show("tutor");
    const d = diagnosis || {};
    state.crop = (d.verdict === "error" || d.verdict === "incomplete") && d.first_error_line != null ? await makeCrop(d.first_error_line) : null;
    history.forEach((h, i) => addMessage(h.role, h.text, h.move, i === 0 ? state.crop : null));
    updateState(st);
  }

  function renderDiagnosis() {
    const d = state.diagnosis || {};
    const readLines = (state.read && state.read.lines) || [];
    const marked = d.verdict === "error" || d.verdict === "incomplete" ? d.first_error_line : null;
    renderPhotos($("tutor-photos"), readLines, {
      markLine: marked,
      markKind: d.verdict === "incomplete" ? "next" : "error",
      downstream: d.downstream_lines || [],
    });

    const badges = $("diag-badges");
    badges.replaceChildren();
    if (d.verdict === "correct") badges.append(el("span", { class: "badge ok", text: "✓ Correct solution" }));
    if (d.verdict === "error" && d.first_error_line != null) badges.append(el("span", { class: "badge err", text: `Line ${d.first_error_line} needs another look` }));
    if (d.verdict === "incomplete") badges.append(el("span", { class: "badge", text: `Good so far: carry on after line ${d.first_error_line}` }));
    if (d.error_type_label && d.verdict === "error") badges.append(el("span", { class: "badge", text: d.error_type_label }));
    if (d.topic) badges.append(el("span", { class: "badge", text: d.topic }));
    const c = d.checks || {};
    const sym = {
      agrees: ["badge ok", "✓ Algebra double-checked"],
      partly_agrees: ["badge", "≈ Algebra check partly agrees"],
      disagrees: ["badge", "⚠ Algebra check disagrees"],
      overruled: ["badge err", "⚠ Algebra check found a problem the AI missed"],
    }[c.symbolic_check];
    if (sym) badges.append(el("span", { class: sym[0], text: sym[1], title: `${c.lines_checked || 0} lines checked symbolically` }));
    if (d.confidence === "low") badges.append(el("span", { class: "badge", text: "Not fully sure: tell me if I misread you" }));
    if (d.alternative_method_used) badges.append(el("span", { class: "badge ok", text: "Your own method ✓" }));

    const tr = $("transcript");
    tr.replaceChildren();
    for (const ln of state.confirmedLines || []) {
      const isErr = ln.n === marked;
      const cls = [
        isErr ? (d.verdict === "incomplete" ? "next" : "error") : "",
        (d.downstream_lines || []).includes(ln.n) ? "downstream" : "",
        ln.crossed_out ? "crossed" : "",
      ].join(" ").trim();
      const li = el("li", { class: cls, value: String(ln.n) }, [document.createTextNode(ln.text)]);
      if (isErr) li.append(el("span", { class: "sr-only", text: d.verdict === "incomplete" ? " (continue from here)" : " (this line has the mistake)" }));
      tr.append(li);
    }

    const dw = $("did-well");
    if (d.what_student_did_well) {
      dw.textContent = "👍 " + d.what_student_did_well;
      dw.hidden = false;
      renderMath(dw);
    } else dw.hidden = true;
  }

  const MOVE_LABEL = {
    LOCATE: "Look here", FOCUS: "Hint", CONCEPT: "The idea", PARALLEL_EXAMPLE: "Similar example",
    SHOW_STEP: "Let's do this line together", SHOW_NEXT_STEP: "Next step together", EXPLAIN_BACK: "Why does it work?",
    CONTINUE: "Keep going", DONE: "Solved!", CORRECT: "All correct", WORKED_SOLUTION: "Let's go through it together",
    ACKNOWLEDGE: "You're right", DISCUSS_DISPUTE: "Let's check", NEW_QUESTION: "New question?", REDIRECT: "", FOLLOWUP: "",
  };

  function addMessage(role, text, move, cropUrl) {
    const box = $("chat");
    const msg = el("div", { class: `msg ${role}` });
    if (role === "tutor" && move && MOVE_LABEL[move]) msg.append(el("span", { class: "move", text: MOVE_LABEL[move] }));
    msg.append(document.createTextNode(text));
    if (cropUrl) msg.append(el("img", { class: "crop", src: cropUrl, alt: "The highlighted line from your photo" }));
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    box.append(msg);
    if (role === "tutor") renderMath(msg);  // student text is never parsed as maths ("$5" stays "$5")
    // Follow the conversation only if the student hasn't scrolled up; show long replies from their start.
    if (nearBottom || role === "student") {
      if (msg.offsetHeight > box.clientHeight * 0.6) box.scrollTop = msg.offsetTop - box.offsetTop - 8;
      else box.scrollTop = box.scrollHeight;
    }
    return msg;
  }

  function updateState(st) {
    if (!st) return;
    state.stage = st.stage;
    const lad = $("ladder");
    lad.replaceChildren();
    const finished = st.stage === "done" || st.stage === "correct";
    const level = st.stage === "fixing" ? st.rung : Math.max(st.rung, st.continue_rung || 0);
    LADDER.forEach((name, i) => {
      let cls = "step";
      let current = false;
      if (finished) cls += " done";
      else if (i === level) { cls += st.stage === "fixing" ? " active" : " past"; current = true; }
      else if (i < level) cls += " past";
      const item = el("div", { class: cls, role: "listitem", text: name, title: LADDER_HINT[i] });
      if (current) item.setAttribute("aria-current", "step");
      lad.append(item);
    });
    $("ladder-wrap").hidden = st.stage === "not_gradable" || st.stage === "correct";

    const ended = st.stage === "not_gradable";
    $("composer").hidden = ended;
    $("quick").hidden = ended || finished;
    if (st.takeaway_rule) {
      const t = $("takeaway");
      t.textContent = "📌 Remember: " + st.takeaway_rule;
      t.hidden = false;
      renderMath(t);
    }
  }

  async function sendReply(text, retryOf) {
    if (state.busy) return;
    const file = $("reply-image").files[0];
    text = (text || "").trim();
    if (!text && !file) return;
    state.busy = true;
    $("btn-send").disabled = true;
    const mine = retryOf || addMessage("student", text || "📷 (sent a photo of my working)");
    mine.classList.remove("failed");
    mine.querySelector("button") && mine.querySelector("button").remove();
    $("reply").value = "";
    const typing = addMessage("tutor", "Thinking…");
    typing.classList.add("typing");
    const fd = new FormData();
    fd.append("text", text);
    if (file) {
      const small = await shrink(file);
      fd.append("image", small, small.name);
    }
    try {
      const data = await api(`/api/sessions/${state.sessionId}/messages`, { method: "POST", body: fd }, 150000);
      typing.remove();
      addMessage("tutor", data.message, data.state && data.state.move);
      if (data.diagnosis) state.diagnosis = data.diagnosis;
      updateState(data.state);
      $("reply-image").value = "";
      $("attach-name").hidden = true;
    } catch (e) {
      typing.remove();
      if (e.code === "expired") { sessionExpired(); return; }
      if (e.code === "cancelled") return;
      // Keep what the student wrote, mark it as not sent, and offer a retry.
      mine.classList.add("failed");
      const retry = el("button", { class: "btn small", type: "button", text: "Retry" });
      retry.addEventListener("click", () => sendReply(text, mine));
      mine.append(retry);
      if (!$("reply").value) $("reply").value = text;
      toast(e.message + " Your message was not sent.");
    } finally {
      $("btn-send").disabled = false;
      state.busy = false;
      if (!IS_TOUCH) $("reply").focus();
    }
  }

  function sessionExpired(fromConfirm) {
    sessionStorage.removeItem(STORE_KEY);
    if (fromConfirm) { show("upload"); toast("That session expired. Please upload your photo again."); return; }
    $("expired").hidden = false;
    $("composer").hidden = true;
    $("quick").hidden = true;
    $("expired").scrollIntoView({ block: "nearest" });
  }

  function restart() {
    cancelInFlight();
    if (state.sessionId) fetch(`/api/sessions/${state.sessionId}`, { method: "DELETE" }).catch(() => {});
    sessionStorage.removeItem(STORE_KEY);
    Object.assign(state, { files: [], sessionId: null, images: [], read: null, diagnosis: null, confirmedLines: null, stage: null, crop: null });
    $("reply").value = "";
    $("reply-image").value = "";
    $("attach-name").hidden = true;
    $("expired").hidden = true;
    $("chat").replaceChildren();
    renderPreviews();
    show("upload");
  }

  async function resume() {
    const sid = sessionStorage.getItem(STORE_KEY);
    if (!sid) return;
    try {
      const data = await api(`/api/sessions/${sid}`, {}, 20000);
      state.sessionId = sid;
      state.images = data.images;
      state.read = data.read;
      if (data.state && data.state.stage === "awaiting_confirm") {
        renderConfirm();
        show("confirm");
        return;
      }
      state.confirmedLines = data.confirmed_lines;
      if (data.state) $("language").value = data.state.language || "english";
      await startTutor(data.diagnosis, data.state, data.history || []);
    } catch (_) {
      sessionStorage.removeItem(STORE_KEY);
    }
  }

  // ------------------------------------------------------------------ wiring

  /* Load KaTeX after the app is interactive; render any messages that arrived first. */
  function loadKatex() {
    const add = (src) => new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src; s.onload = resolve; s.onerror = reject;
      document.head.append(s);
    });
    add("/static/vendor/katex/katex.min.js")
      .then(() => add("/static/vendor/katex/contrib/auto-render.min.js"))
      .then(() => document.querySelectorAll(".msg.tutor, .takeaway, .did-well").forEach(renderMath))
      .catch(() => { /* maths stays as plain text */ });
  }

  function init() {
    $("btn-camera").addEventListener("click", () => $("camera-input").click());
    $("btn-gallery").addEventListener("click", () => $("file-input").click());
    $("btn-attach").addEventListener("click", () => $("reply-image").click());
    $("file-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
    $("camera-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
    const dz = $("dropzone");
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("over"));
    dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); addFiles(e.dataTransfer.files); });
    $("btn-read").addEventListener("click", readWork);
    $("btn-cancel").addEventListener("click", () => { cancelInFlight(); show(state.read ? "confirm" : "upload"); });
    $("btn-add-line").addEventListener("click", () => {
      const ns = [...$("line-editor").children].map((li) => parseInt(li.dataset.n, 10)).filter(Number.isFinite);
      const input = addLineRow({ n: (ns.length ? Math.max(...ns) : 0) + 1, text: "", crossed_out: false });
      renumber();
      input.focus();
    });
    $("btn-confirm").addEventListener("click", confirmWork);
    $("btn-restart-1").addEventListener("click", restart);
    $("btn-restart-2").addEventListener("click", restart);
    $("btn-expired").addEventListener("click", restart);
    $("btn-edit").addEventListener("click", () => {
      if (state.busy || !state.read) return;
      // Go back to "Is this what you wrote?" with the lines as last confirmed; confirming again re-checks.
      const bands = renderPhotos($("confirm-photos"), state.read.lines);
      $("line-editor").replaceChildren();
      for (const ln of state.confirmedLines || []) {
        const src = state.read.lines.find((l) => l.n === ln.n) || {};
        addLineRow({ ...src, ...ln }, bands);
      }
      renumber();
      show("confirm");
    });
    $("composer").addEventListener("submit", (e) => { e.preventDefault(); sendReply($("reply").value); });
    $("reply").addEventListener("keydown", (e) => {
      // Desktop: Enter sends, Shift+Enter new line. Phones: Enter is a new line; use the Send button.
      if (e.key === "Enter" && !e.shiftKey && !IS_TOUCH) { e.preventDefault(); sendReply($("reply").value); }
    });
    $("reply-image").addEventListener("change", (e) => {
      const f = e.target.files[0];
      $("attach-name").textContent = f ? `Attached: ${f.name}` : "";
      $("attach-name").hidden = !f;
    });
    for (const chip of document.querySelectorAll(".chip")) chip.addEventListener("click", () => sendReply(chip.dataset.text));
    let currentLang = $("language").value;
    $("language").addEventListener("change", async () => {
      const lang = $("language").value;
      document.documentElement.lang = lang === "hindi" ? "hi" : "en";
      const label = { english: "English", hinglish: "Hinglish", hindi: "हिंदी" }[lang];
      if (!state.sessionId) { toast(`Replies will be in ${label}.`, 2500); return; }
      try {
        await api(`/api/sessions/${state.sessionId}/language`, {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ language: lang }),
        }, 15000);
        toast(`Next replies will be in ${label}.`, 2500);
        currentLang = lang;
      } catch (e) {
        $("language").value = currentLang;  // keep the selector honest
        toast(e.message);
      }
    });
    window.addEventListener("beforeunload", (e) => {
      if (state.busy) { e.preventDefault(); e.returnValue = ""; }
    });
    loadKatex();

    api("/api/health", {}, 15000).then((h) => {
      const b = $("banner");
      if (!h.llm_configured) {
        b.textContent = "The tutor isn't set up yet, so photos can't be checked right now. Please try again later.";
        b.hidden = false;
      } else if (h.backend === "fake") {
        b.textContent = "Offline test mode: replies come from a scripted stub, not the AI. Do not use for demos.";
        b.hidden = false;
      }
    }).catch(() => {});
    loadSamples();
    resume();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
