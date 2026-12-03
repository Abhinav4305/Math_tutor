/* Seekho Maths Tutor — frontend.
 *
 * Plain JS, no build step. One rule throughout: text from the model or the
 * student is only ever inserted with textContent (never innerHTML), then
 * KaTeX renders $...$ maths from those text nodes. This keeps a crafted
 * "transcript" from injecting HTML/JS into the page.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const MAX_FILES = 3;
  const LADDER = ["Locate", "Focus", "Concept", "Example", "Show step"];

  const state = {
    files: [],          // File objects chosen for upload
    sessionId: null,
    images: [],         // [{url, width, height}]
    read: null,         // transcript returned by the server
    diagnosis: null,
    busy: false,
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
    if (window.renderMathInElement) {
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
  }

  let toastTimer = null;
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (t.hidden = true), 6000);
  }

  function show(screen) {
    for (const s of ["upload", "busy", "confirm", "tutor"]) $("screen-" + s).hidden = s !== screen;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  let busyTimer = null;
  function busy(title, steps) {
    show("busy");
    $("busy-title").textContent = title;
    let i = 0;
    $("busy-step").textContent = steps[0] || "";
    clearInterval(busyTimer);
    busyTimer = setInterval(() => {
      i = Math.min(i + 1, steps.length - 1);
      $("busy-step").textContent = steps[i];
    }, 6000);
  }
  function stopBusy() { clearInterval(busyTimer); }

  async function api(path, opts = {}) {
    let res;
    try {
      res = await fetch(path, opts);
    } catch (_) {
      throw new Error("Can't reach the server. Check your internet connection and try again.");
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON */ }
    if (!res.ok) throw new Error((data && data.error) || `Something went wrong (${res.status}).`);
    return data;
  }

  // ------------------------------------------------------------ upload flow

  function addFiles(list) {
    for (const f of list) {
      if (state.files.length >= MAX_FILES) { toast(`You can add up to ${MAX_FILES} photos.`); break; }
      if (f.size > 10 * 1024 * 1024) { toast(`${f.name} is larger than 10 MB.`); continue; }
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
      const rm = el("button", { "aria-label": "Remove photo", text: "×", onclick: () => { state.files.splice(i, 1); renderPreviews(); } });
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
        const img = el("img", { alt: s.title, loading: "lazy" });
        img.src = `/static/samples/${s.file}`;
        list.append(el("button", {
          class: "sample", type: "button",
          onclick: async () => {
            const blob = await (await fetch(`/static/samples/${s.file}`)).blob();
            state.files = [new File([blob], s.file, { type: blob.type || "image/png" })];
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
      "Straightening the photo…",
      "Copying each line exactly as you wrote it…",
      "Marking anything I'm not sure about…",
      "Almost there…",
    ]);
    const fd = new FormData();
    for (const f of state.files) fd.append("images", f, f.name);
    fd.append("language", $("language").value);
    try {
      const data = await api("/api/sessions", { method: "POST", body: fd });
      state.sessionId = data.session_id;
      state.images = data.images;
      state.read = data.read;
      renderConfirm();
      show("confirm");
    } catch (e) {
      show("upload");
      toast(e.message);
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
      const wrap = el("div", { class: "photo-wrap" });
      const img = el("img", { alt: `Your photo ${idx + 1}` });
      img.src = im.url;
      wrap.append(img);
      for (const ln of lines.filter((l) => l.image_index === idx)) {
        const band = el("div", { class: "band" });
        band.style.top = `${ln.y_top * 100}%`;
        band.style.height = `${Math.max(ln.y_bottom - ln.y_top, 0.02) * 100}%`;
        if (opts.errorLine === ln.n) {
          band.classList.add("error");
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
    const ed = $("line-editor");
    ed.replaceChildren();
    for (const ln of r.lines) addLineRow(ln, bands);
    if (!r.lines.length) addLineRow({ n: 1, text: "", crossed_out: false });
  }

  function addLineRow(ln, bands = {}) {
    const ed = $("line-editor");
    const input = el("input", { type: "text", maxlength: "400", "aria-label": "Line text" });
    input.value = ln.text || "";
    if (ln.unclear && ln.unclear_reason) input.title = ln.unclear_reason;
    const crossed = el("input", { type: "checkbox" });
    crossed.checked = !!ln.crossed_out;
    const li = el("li", { class: ln.unclear ? "unclear" : "", dataset: { n: String(ln.n) } }, [
      input,
      el("label", { class: "x", title: "This line is crossed out in my notebook" }, [crossed, document.createTextNode("crossed out")]),
      el("button", { class: "del", type: "button", title: "Remove line", text: "✕", onclick: () => li.remove() }),
    ]);
    const band = bands[ln.n];
    if (band) {
      li.addEventListener("mouseenter", () => band.classList.add("hover"));
      li.addEventListener("mouseleave", () => band.classList.remove("hover"));
      input.addEventListener("focus", () => band.classList.add("hover"));
      input.addEventListener("blur", () => band.classList.remove("hover"));
    }
    ed.append(li);
    return input;
  }

  function collectLines() {
    const rows = [...$("line-editor").children];
    // Renumber in on-screen order, but keep original numbers where possible so
    // highlight positions from the photo still match.
    const used = new Set();
    let next = 1;
    const out = [];
    for (const li of rows) {
      const text = li.querySelector('input[type="text"]').value.trim();
      if (!text) continue;
      let n = parseInt(li.dataset.n, 10);
      if (!Number.isFinite(n) || used.has(n)) { while (used.has(next)) next++; n = next; }
      used.add(n);
      out.push({ n, text, crossed_out: li.querySelector('input[type="checkbox"]').checked });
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
      });
      state.confirmedLines = lines;
      startTutor(data);
    } catch (e) {
      show("confirm");
      toast(e.message);
    } finally {
      stopBusy();
      state.busy = false;
    }
  }

  // ---------------------------------------------------------- tutor screen

  function startTutor(data) {
    state.diagnosis = data.diagnosis;
    $("chat").replaceChildren();
    $("takeaway").hidden = true;
    renderDiagnosis();
    addMessage("tutor", data.message, data.state && data.state.move);
    updateState(data.state);
    show("tutor");
  }

  function renderDiagnosis() {
    const d = state.diagnosis || {};
    const readLines = (state.read && state.read.lines) || [];
    renderPhotos($("tutor-photos"), readLines, {
      errorLine: d.verdict === "error" || d.verdict === "incomplete" ? d.first_error_line : null,
      downstream: d.downstream_lines || [],
    });

    const badges = $("diag-badges");
    badges.replaceChildren();
    if (d.verdict === "correct") badges.append(el("span", { class: "badge ok", text: "✓ Correct solution" }));
    if (d.verdict === "error" && d.first_error_line != null) badges.append(el("span", { class: "badge err", text: `Line ${d.first_error_line} needs another look` }));
    if (d.verdict === "incomplete") badges.append(el("span", { class: "badge", text: "Not finished yet" }));
    if (d.error_type_label && d.verdict === "error") badges.append(el("span", { class: "badge", text: d.error_type_label }));
    if (d.topic) badges.append(el("span", { class: "badge", text: d.topic }));
    const c = d.checks || {};
    const symText = {
      agrees: "✓ Algebra double-checked",
      partly_agrees: "≈ Algebra check partly agrees",
      disagrees: "⚠ Algebra check disagrees",
      not_applicable: null,
      unavailable: null,
    }[c.symbolic_check];
    if (symText) badges.append(el("span", { class: "badge " + (c.symbolic_check === "agrees" ? "ok" : ""), text: symText, title: `${c.lines_checked || 0} lines checked symbolically` }));
    if (d.confidence === "low") badges.append(el("span", { class: "badge", text: "Not fully sure: tell me if I misread you" }));
    if (d.alternative_method_used) badges.append(el("span", { class: "badge ok", text: "Your own method ✓" }));

    const tr = $("transcript");
    tr.replaceChildren();
    for (const ln of state.confirmedLines || []) {
      const cls = [
        ln.n === d.first_error_line && d.verdict === "error" ? "error" : "",
        (d.downstream_lines || []).includes(ln.n) ? "downstream" : "",
        ln.crossed_out ? "crossed" : "",
      ].join(" ").trim();
      tr.append(el("li", { class: cls, value: String(ln.n), text: ln.text }));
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
    CONTINUE: "Keep going", DONE: "Solved!", CORRECT: "All correct", REDIRECT: "", FOLLOWUP: "",
  };

  function addMessage(role, text, move) {
    const box = $("chat");
    const msg = el("div", { class: `msg ${role}` });
    if (role === "tutor" && move && MOVE_LABEL[move]) msg.append(el("span", { class: "move", text: MOVE_LABEL[move] }));
    msg.append(document.createTextNode(text));
    box.append(msg);
    renderMath(msg);
    box.scrollTop = box.scrollHeight;
    return msg;
  }

  function updateState(st) {
    if (!st) return;
    const lad = $("ladder");
    lad.replaceChildren();
    const finished = st.stage === "done" || st.stage === "correct";
    LADDER.forEach((name, i) => {
      let cls = "step";
      if (finished) cls += " done";
      else if (st.stage === "fixing" && i === st.rung) cls += " active";
      else if (i < st.rung || (st.stage !== "fixing" && i <= st.rung && st.stage !== "awaiting_confirm")) cls += " past";
      lad.append(el("div", { class: cls, text: name }));
    });
    lad.hidden = st.stage === "not_gradable" || st.stage === "correct";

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

  async function sendReply(text) {
    if (state.busy) return;
    const file = $("reply-image").files[0];
    text = (text || "").trim();
    if (!text && !file) return;
    state.busy = true;
    $("btn-send").disabled = true;
    addMessage("student", text || "📷 (sent a photo of my working)");
    $("reply").value = "";
    const typing = addMessage("tutor", "Thinking…");
    typing.classList.add("typing");
    const fd = new FormData();
    fd.append("text", text);
    if (file) fd.append("image", file, file.name);
    try {
      const data = await api(`/api/sessions/${state.sessionId}/messages`, { method: "POST", body: fd });
      typing.remove();
      addMessage("tutor", data.message, data.state && data.state.move);
      if (data.diagnosis) state.diagnosis = data.diagnosis;
      updateState(data.state);
    } catch (e) {
      typing.remove();
      toast(e.message);
    } finally {
      $("reply-image").value = "";
      $("attach-name").hidden = true;
      $("btn-send").disabled = false;
      state.busy = false;
      $("reply").focus();
    }
  }

  function restart() {
    if (state.sessionId) fetch(`/api/sessions/${state.sessionId}`, { method: "DELETE" }).catch(() => {});
    Object.assign(state, { files: [], sessionId: null, images: [], read: null, diagnosis: null, confirmedLines: null });
    renderPreviews();
    show("upload");
  }

  // ------------------------------------------------------------------ wiring

  function init() {
    $("file-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
    $("camera-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
    const dz = $("dropzone");
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("over"));
    dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); addFiles(e.dataTransfer.files); });
    $("btn-read").addEventListener("click", readWork);
    $("btn-add-line").addEventListener("click", () => {
      const ns = [...$("line-editor").children].map((li) => parseInt(li.dataset.n, 10)).filter(Number.isFinite);
      addLineRow({ n: (ns.length ? Math.max(...ns) : 0) + 1, text: "", crossed_out: false }).focus();
    });
    $("btn-confirm").addEventListener("click", confirmWork);
    $("btn-restart-1").addEventListener("click", restart);
    $("btn-restart-2").addEventListener("click", restart);
    $("composer").addEventListener("submit", (e) => { e.preventDefault(); sendReply($("reply").value); });
    $("reply").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendReply($("reply").value); }
    });
    $("reply-image").addEventListener("change", (e) => {
      const f = e.target.files[0];
      $("attach-name").textContent = f ? `Attached: ${f.name}` : "";
      $("attach-name").hidden = !f;
    });
    for (const chip of document.querySelectorAll(".chip")) chip.addEventListener("click", () => sendReply(chip.dataset.text));
    $("language").addEventListener("change", async () => {
      if (!state.sessionId) return;
      try {
        await api(`/api/sessions/${state.sessionId}/language`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ language: $("language").value }),
        });
      } catch (e) { toast(e.message); }
    });

    api("/api/health").then((h) => {
      if (!h.llm_configured) {
        const b = $("banner");
        b.textContent = "This server has no AI key configured yet (ANTHROPIC_API_KEY). Uploads will not work until it is set.";
        b.hidden = false;
      } else if (h.backend === "fake") {
        const b = $("banner");
        b.textContent = "Offline test mode: replies come from a scripted stub, not the AI. Do not use for demos.";
        b.hidden = false;
      }
    }).catch(() => {});
    loadSamples();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
