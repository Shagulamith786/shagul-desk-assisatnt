// Desk web UI: plain JS, no build step. Talks to desk/web/app.py.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

async function api(path, body, method) {
  const res = await fetch(path, {
    method: method || (body ? "POST" : "GET"),
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 3500);
}

function timer(el, label) {
  const t0 = Date.now();
  const tick = () => (el.innerHTML = `<span class="spinner"></span>${esc(label)} ${Math.round((Date.now() - t0) / 1000)}s`);
  tick(); const id = setInterval(tick, 1000);
  return () => clearInterval(id);
}

// ------------------------------------------------------------------ tabs & health
$$("#tabs button").forEach((b) => b.addEventListener("click", () => {
  $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${b.dataset.tab}`));
  if (b.dataset.tab === "evals") loadEvals();
}));

async function health() {
  try {
    const h = await api("/api/health");
    const ok = h.ollama && Object.values(h.models).every(Boolean) && h.indexes.structure > 0;
    $("#health .dot").className = "dot " + (ok ? "ok" : "bad");
    $("#health .txt").textContent = !h.ollama ? "Ollama offline" : h.indexes.structure ? `${h.model} · ${h.indexes.structure} chunks` : "run desk ingest";
    $("#health").title = JSON.stringify(h, null, 1);
  } catch { $("#health .dot").className = "dot bad"; $("#health .txt").textContent = "server offline"; }
}
health(); setInterval(health, 30000);

// ------------------------------------------------------------------ pipeline controls
const STEPS = [["hybrid", "Hybrid BM25+dense"], ["rerank", "Rerank"], ["rewrite", "Rewrite follow-ups"], ["latest_only", "Latest policy only"]];
const pipes = {};
$$(".pipeline").forEach((el) => {
  const key = el.dataset.for, noMode = el.dataset.nomode;
  const state = pipes[key] = { mode: "advanced", hybrid: true, rerank: true, rewrite: true, latest_only: true, k: 5 };
  const modes = [["none", "No retrieval · Ch01/02"], ["naive", "Naive RAG · Ch04"], ["advanced", "Advanced RAG · Ch05"]];
  el.innerHTML = (noMode ? "<strong>Ch05 steps:</strong>" :
    `<div class="seg">${modes.map(([m, l]) => `<button type="button" data-mode="${m}" class="${m === state.mode ? "on" : ""}">${l}</button>`).join("")}</div>`) +
    `<div class="steps">${STEPS.filter(([s]) => key !== "ask" || s !== "rewrite").map(([s, l]) =>
      `<label><input type="checkbox" data-step="${s}" checked> ${l}</label>`).join("")}</div>`;
  el.addEventListener("click", (e) => {
    const m = e.target.closest("[data-mode]"); if (!m) return;
    state.mode = m.dataset.mode;
    $$("[data-mode]", el).forEach((b) => b.classList.toggle("on", b === m));
    $(".steps", el).classList.toggle("off", state.mode !== "advanced");
  });
  el.addEventListener("change", (e) => { if (e.target.dataset.step) state[e.target.dataset.step] = e.target.checked; });
});

$$(".examples").forEach((ex) => ex.addEventListener("click", (e) => {
  if (e.target.tagName !== "A") return;
  const t = $("#" + ex.dataset.target); t.value = e.target.textContent; t.focus();
}));

// ------------------------------------------------------------------ rendering answers, citations, hits
const CITE = /\[([A-Za-z0-9_.-]+\.(?:md|csv)#[A-Za-z0-9-]+)\]/g;

function renderAnswer(text, hits) {
  const allowed = new Set((hits || []).map((h) => h.id));
  if (/^\s*not in the documents\.?\s*$/i.test(text)) return `<p class="notfound">not in the documents</p>`;
  let html = esc(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  html = html.replace(CITE, (_, id) => `<a class="cite ${hits && !allowed.has(id) ? "bad" : ""}" data-chunk="${esc(id)}" title="${hits && !allowed.has(id) ? "not among the retrieved chunks" : "open source"}">${esc(id)}</a>`);
  const out = []; let list = null;
  for (const line of html.split("\n")) {
    const li = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)/);
    if (li) { if (!list) { list = []; } list.push(`<li>${li[1]}</li>`); continue; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${line}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

function preview(h) { return h.text.startsWith("Document:") ? h.text.split("\n").slice(2).join(" ") : h.text; }

function hitsHtml(hits, opts = {}) {
  if (!hits || !hits.length) return `<div class="muted small">No chunks.</div>`;
  return `<div class="hits">${hits.map((h, i) => {
    const rel = opts.relevant ? opts.relevant(h) : null;
    return `<div class="hit ${h.superseded_by ? "superseded" : ""}" data-chunk="${esc(h.id)}">
      <div class="h"><span class="rank">${i + 1}</span><span class="id">${esc(h.id)}</span>
        ${h.section ? `<span class="sec">${esc(h.section)}</span>` : ""}
        ${h.effective_date ? `<span class="tag">eff. ${esc(h.effective_date)}</span>` : ""}
        ${h.superseded_by ? `<span class="tag warn">superseded</span>` : ""}
        ${rel === true ? `<span class="tag good">evidence</span>` : ""}
        <span class="score">${h.score.toFixed(3)}</span></div>
      <div class="txt">${esc(preview(h))}</div></div>`;
  }).join("")}</div>`;
}

document.addEventListener("click", async (e) => {
  const c = e.target.closest("[data-chunk]"); if (!c) return;
  try {
    const h = await api("/api/chunk/" + encodeURIComponent(c.dataset.chunk));
    $("#drawer-title").textContent = h.id;
    $("#drawer-meta").innerHTML = `${esc(h.title)}${h.section ? " · " + esc(h.section) : ""}${h.effective_date ? " · effective " + esc(h.effective_date) : ""}` +
      `${h.superseded_by ? ` · <strong>superseded by ${esc(h.superseded_by)}</strong>` : ""} · ${esc(h.chunking)} chunking` +
      (h.kind === "policy" ? ` · <a data-doc="${esc(h.source)}">open full document</a>` : "");
    $("#drawer-body").textContent = h.text;
    $("#drawer").hidden = false;
  } catch (err) { toast(err.message); }
});
document.addEventListener("click", async (e) => {
  const d = e.target.closest("[data-doc]"); if (!d) return;
  const doc = await api("/api/doc/" + encodeURIComponent(d.dataset.doc));
  $("#drawer-title").textContent = doc.name; $("#drawer-meta").textContent = "full policy document"; $("#drawer-body").textContent = doc.text;
});
$("#drawer-close").addEventListener("click", () => ($("#drawer").hidden = true));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#drawer").hidden = true; });

function metaLine(u, extra = "") {
  if (!u) return "";
  return `<div class="meta"><span>${u.input_tokens} in / ${u.output_tokens} out tokens</span><span>${u.latency_s}s</span>` +
    (u.first_token_s ? `<span>first word ${u.first_token_s}s</span>` : "") + (u.attempts > 1 ? `<span>${u.attempts} attempts</span>` : "") + extra + `</div>`;
}

// ------------------------------------------------------------------ ASK
$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#ask-q").value.trim(); if (!q) return;
  const out = $("#ask-out"), btn = $("#ask-form button[type=submit]");
  out.innerHTML = `<div class="panel"><div class="muted" id="ask-wait"></div></div>`;
  const stop = timer($("#ask-wait"), "Retrieving and thinking… (CPU model: 1–4 minutes)");
  btn.disabled = true;
  try {
    const r = await api("/api/ask", { question: q, ...pipes.ask });
    const flags = (r.citation_problems || []).map((p) => `<div class="flag bad">⚠ ${esc(p)}</div>`).join("") +
      (r.dropped_superseded?.length ? `<div class="flag warn">Dropped superseded chunks: ${r.dropped_superseded.map(esc).join(", ")}</div>` : "");
    out.innerHTML = `<div class="grid2">
      <div class="panel"><h3>Answer</h3><div class="answer">${renderAnswer(r.answer, r.hits.length ? r.hits : null)}</div>${flags}
        ${metaLine(r.usage, `<span>${esc(r.pipeline)}</span>`)}</div>
      <div class="panel"><h3>Retrieved chunks</h3>${r.hits.length ? hitsHtml(r.hits) : `<div class="muted small">No retrieval: the model answered from its training data alone (the Ch01 failure mode).</div>`}</div></div>`;
  } catch (err) { out.innerHTML = `<div class="panel flag bad">${esc(err.message)}</div>`; }
  finally { stop(); btn.disabled = false; }
});

// ------------------------------------------------------------------ CHAT (SSE)
let sid = localStorage.getItem("desk-sid");
async function ensureSid() {
  if (sid) { try { await api(`/api/chat/${sid}`); return sid; } catch {} }
  sid = (await api("/api/chat/new", {})).sid; localStorage.setItem("desk-sid", sid); return sid;
}

function renderChat(state) {
  const log = $("#chat-log");
  if (!state.messages.length) { log.innerHTML = `<div class="empty">Ask anything. Follow-ups such as “and for PPE?” use the conversation so far.</div>`; }
  else log.innerHTML = state.messages.map((m) => m.role === "user" ? `<div class="msg user">${esc(m.content)}</div>`
    : `<div class="msg assistant"><div class="answer">${renderAnswer(m.content, null)}</div></div>`).join("");
  log.scrollTop = log.scrollHeight;
  $("#chat-stats").textContent = state.turns ? `${state.turns} turns · ${(state.total_input_tokens + state.total_output_tokens).toLocaleString()} tokens this session` : "";
}

async function loadSessions() {
  const s = await api("/api/sessions");
  $("#chat-load").innerHTML = `<option value="">Load session…</option>` + s.sessions.map((x) => `<option value="${esc(x.name)}">${esc(x.name)} (${x.turns} turns)</option>`).join("");
}
ensureSid().then(async () => renderChat(await api(`/api/chat/${sid}`))).catch((e) => toast(e.message));
loadSessions();

$("#chat-reset").addEventListener("click", async () => { renderChat(await api(`/api/chat/${sid}/reset`, {})); $("#chat-sources").innerHTML = "None yet."; });
$("#chat-save").addEventListener("click", async () => {
  const name = prompt("Save this conversation as (letters, digits, - and _):"); if (!name) return;
  try { const r = await api(`/api/chat/${sid}/save/${encodeURIComponent(name)}`, {}); toast("Saved to " + r.saved); loadSessions(); } catch (e) { toast(e.message); }
});
$("#chat-load").addEventListener("change", async (e) => {
  if (!e.target.value) return;
  try { renderChat(await api(`/api/chat/${sid}/load/${encodeURIComponent(e.target.value)}`, {})); toast("Loaded " + e.target.value); } catch (err) { toast(err.message); }
  e.target.value = "";
});
$("#chat-msg").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); } });

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#chat-msg").value.trim(); if (!text) return;
  await ensureSid();
  const log = $("#chat-log"), btn = $("#chat-form button");
  if ($(".empty", log)) log.innerHTML = "";
  log.insertAdjacentHTML("beforeend", `<div class="msg user">${esc(text)}</div><div class="msg assistant live"><div class="typing">…</div><div class="answer"></div><div class="sub"></div></div>`);
  const live = $(".msg.live", log), typing = $(".typing", live), ans = $(".answer", live), sub = $(".sub", live);
  $("#chat-msg").value = ""; btn.disabled = true; log.scrollTop = log.scrollHeight;
  let raw = "", hits = null; const t0 = Date.now();
  const tick = setInterval(() => { if (typing.dataset.base) typing.textContent = `${typing.dataset.base} ${Math.round((Date.now() - t0) / 1000)}s`; }, 1000);
  try {
    const res = await fetch(`/api/chat/${sid}/message`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: text, ...pipes.chat }) });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = (block.match(/^event: (.*)$/m) || [])[1]; const dl = (block.match(/^data: (.*)$/m) || [])[1];
        if (!ev || !dl) continue;
        const d = JSON.parse(dl);
        if (ev === "status") { typing.dataset.base = d.text + "…"; typing.textContent = typing.dataset.base; }
        else if (ev === "thinking") { typing.dataset.base = `thinking… (${d.chars} chars of reasoning)`; }
        else if (ev === "window") { sub.textContent = `window dropped ${d.dropped} oldest message(s)`; }
        else if (ev === "retrieval") {
          hits = d.hits;
          $("#chat-sources").innerHTML = `<div class="small muted" style="margin-bottom:8px">${esc(d.pipeline)}<br>searched: <strong>${esc(d.query)}</strong>${d.rewritten ? ` <span class="tag good">rewritten</span>` : ""}</div>` +
            (d.dropped_superseded.length ? `<div class="flag warn small">dropped superseded: ${d.dropped_superseded.map(esc).join(", ")}</div>` : "") + hitsHtml(d.hits);
        }
        else if (ev === "token") { typing.style.display = "none"; raw += d.text; ans.innerHTML = renderAnswer(raw, hits); log.scrollTop = log.scrollHeight; }
        else if (ev === "done") {
          ans.innerHTML = renderAnswer(raw, hits);
          const u = d.usage;
          sub.textContent = `${u.input_tokens} in / ${u.output_tokens} out · first word ${u.first_token_s}s · ${u.latency_s}s · sent ${d.sent_messages} msgs` +
            (d.citation_problems.length ? " · ⚠ " + d.citation_problems.join("; ") : "");
          $("#chat-stats").textContent = `${d.turns} turns · ${d.total_tokens.toLocaleString()} tokens this session`;
        }
        else if (ev === "error") { typing.style.display = "none"; ans.innerHTML = `<div class="flag bad">${esc(d.message)}</div>`; }
      }
    }
  } catch (err) { typing.style.display = "none"; ans.innerHTML = `<div class="flag bad">${esc(err.message)}</div>`; }
  finally { clearInterval(tick); live.classList.remove("live"); btn.disabled = false; }
});

// ------------------------------------------------------------------ EXTRACT
api("/api/emails").then((r) => {
  $("#email-pick").innerHTML += r.emails.map((m) => `<option value="${m.id}">${m.id} · ${esc(m.subject)}</option>`).join("");
});

function orderHtml(d, label) {
  const lab = label || {};
  const items = d.line_items.length ? `<table class="mini"><tr><th>SKU</th><th>Description</th><th class="num">Qty</th><th>Unit</th></tr>` +
    d.line_items.map((i) => `<tr><td><code>${esc(i.sku ?? "—")}</code></td><td>${esc(i.description)}</td><td class="num">${i.quantity ?? "—"}</td><td>${esc(i.unit)}</td></tr>`).join("") + `</table>` : `<span class="muted">none</span>`;
  return `<dl class="kv">
    <dt>Customer</dt><dd>${esc(d.customer.name)}${d.customer.company ? " · " + esc(d.customer.company) : ""}</dd>
    <dt>Intent</dt><dd><strong>${esc(d.intent)}</strong>${d.other_intents.length ? " + " + d.other_intents.map(esc).join(", ") : ""}</dd>
    <dt>Order IDs</dt><dd>${d.order_ids.map((x) => `<code>${esc(x)}</code>`).join(" ") || "—"}</dd>
    <dt>Requested by</dt><dd>${esc(d.requested_date ?? "—")}</dd>
    <dt>Urgency</dt><dd>${esc(d.urgency)}</dd>
    <dt>Confidence</dt><dd>${d.confidence}</dd>
    <dt>Summary</dt><dd>${esc(d.summary)}</dd></dl>
    <h3>Line items</h3>${items}
    ${label ? `<details style="margin-top:10px"><summary>Hand label for comparison</summary><pre class="json">${esc(JSON.stringify(lab, null, 2))}</pre></details>` : ""}
    <details style="margin-top:10px"><summary>Raw JSON</summary><pre class="json">${esc(JSON.stringify(d, null, 2))}</pre></details>`;
}

let currentLabel = null;
$("#email-pick").addEventListener("change", async (e) => {
  if (!e.target.value) return;
  const r = await api("/api/emails/" + e.target.value);
  $("#email-text").value = r.text; currentLabel = r.label;
  $("#extract-out").innerHTML = r.saved_result
    ? `<div class="flag good small">Saved batch result (desk extract): ${r.saved_result.attempts} attempt(s), ${r.saved_result.latency_s}s. Press Extract to run it again live.</div>${orderHtml(r.saved_result.data, r.label)}`
    : `<div class="flag warn small">This email is in needs_review from the batch run (failed validation after 2 repairs). Press Extract to try again.</div>`;
});

$("#extract-run").addEventListener("click", async () => {
  const text = $("#email-text").value.trim(); if (!text) return toast("Pick or paste an email first");
  const btn = $("#extract-run"); btn.disabled = true;
  const stop = timer($("#extract-out"), "Extracting… (JSON-schema mode, validating, repairing if needed)");
  try {
    const r = await api("/api/extract", { text, email_id: $("#email-pick").value || "pasted" });
    stop();
    const errs = r.errors.length ? `<details ${r.ok ? "" : "open"}><summary>${r.errors.length} validation error(s) sent back as repair prompts</summary><pre class="json">${esc(r.errors.join("\n\n"))}</pre></details>` : "";
    $("#extract-out").innerHTML = (r.ok
      ? `<div class="flag good small">Valid after ${r.attempts} attempt(s) · ${r.input_tokens} in / ${r.output_tokens} out tokens · ${r.latency_s}s</div>${errs}${orderHtml(r.data, $("#email-pick").value ? currentLabel : null)}`
      : `<div class="flag bad">needs_review: still invalid after ${r.attempts} attempts</div>${errs}<details><summary>Last raw output</summary><pre class="json">${esc(r.raw)}</pre></details>`);
  } catch (err) { stop(); $("#extract-out").innerHTML = `<div class="flag bad">${esc(err.message)}</div>`; }
  finally { btn.disabled = false; }
});

// ------------------------------------------------------------------ RETRIEVAL LAB
function parseHistory(text) {
  return text.split("\n").map((l) => l.match(/^\s*(user|assistant)\s*:\s*(.+)$/i)).filter(Boolean)
    .map((m) => ({ role: m[1].toLowerCase(), content: m[2] }));
}

$("#lab-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#lab-q").value.trim(); if (!q) return;
  const history = parseHistory($("#lab-hist").value);
  const out = $("#lab-out");
  out.innerHTML = `<div class="panel" id="lab-a"></div><div class="panel" id="lab-b"></div>`;
  const s1 = timer($("#lab-a"), "Naive…"), s2 = timer($("#lab-b"), history.length && pipes.lab.rewrite ? "Advanced (rewriting the follow-up takes 1–4 min)…" : "Advanced…");
  const run = async (el, stop, body, title) => {
    try {
      const r = await api("/api/retrieve", body); stop();
      el.innerHTML = `<h3>${title}</h3><div class="small muted" style="margin-bottom:8px">${esc(r.pipeline)} · ${r.latency_s}s<br>searched: <strong>${esc(r.query)}</strong>${r.rewritten ? ` <span class="tag good">rewritten</span>` : ""}</div>` +
        (r.dropped_superseded.length ? `<div class="flag warn small">dropped superseded: ${r.dropped_superseded.map(esc).join(", ")}</div>` : "") + hitsHtml(r.hits);
    } catch (err) { stop(); el.innerHTML = `<div class="flag bad">${esc(err.message)}</div>`; }
  };
  run($("#lab-a"), s1, { query: q, history, mode: "naive", k: 5 }, "Naive RAG (Ch04)");
  run($("#lab-b"), s2, { query: q, history, ...pipes.lab, mode: "advanced" }, "Advanced RAG (Ch05)");
});

// ------------------------------------------------------------------ EVALS
function mdTable(md) {
  const rows = md.split("\n").filter((l) => l.startsWith("|") && !/^\|[-| ]+\|$/.test(l));
  if (!rows.length) return "";
  const cells = (l) => l.slice(1, -1).split("|").map((c) => c.trim());
  const [head, ...body] = rows;
  const best = Math.max(...body.map((r) => parseFloat(cells(r)[1]) || 0));
  return `<table><tr>${cells(head).map((c, i) => `<th class="${i ? "num" : ""}">${esc(c)}</th>`).join("")}</tr>` +
    body.map((r) => { const c = cells(r); return `<tr class="${parseFloat(c[1]) === best ? "best" : ""}">${c.map((x, i) => `<td class="${i ? "num" : ""}">${esc(x)}</td>`).join("")}</tr>`; }).join("") + `</table>`;
}

async function loadEvals() {
  try {
    const r = await api("/api/results/rag");
    const notes = r.ablation_md.split("\n").filter((l) => l && !l.startsWith("|") && !l.startsWith("#")).map(esc).join("<br>");
    const names = Object.keys(r.per_question), last = r.per_question[names[names.length - 1]] || [];
    const gq = Object.fromEntries(r.golden.map((g) => [g.id, g]));
    const misses = last.filter((x) => x.recall < 1);
    const f = r.faithfulness;
    const faith = f.length ? `<h3 style="margin-top:16px">Answer faithfulness (LLM judge, final pipeline)</h3>
      <p><strong>${f.filter((x) => x.faithful).length}/${f.length}</strong> judged faithful · ${f.filter((x) => x.abstained).length} answered “not in the documents” · ${f.filter((x) => x.citation_problems.length).length} with citation problems</p>
      <table class="mini"><tr><th>id</th><th>question</th><th>answer</th><th>judge</th></tr>${f.map((x) => `<tr><td>${x.id}</td><td>${esc(x.q)}</td><td>${renderAnswer(x.answer, null)}</td><td class="${x.faithful ? "ok-cell" : "bad-cell"}">${x.faithful ? "faithful" : "unsupported: " + esc(x.unsupported.join("; "))}</td></tr>`).join("")}</table>` : `<p class="muted small">No faithfulness run yet (desk rag-eval --faithfulness N).</p>`;
    $("#ev-rag").innerHTML = mdTable(r.ablation_md) + `<p class="small muted">${notes}</p>` +
      `<h3 style="margin-top:16px">Final pipeline misses (${misses.length}/${last.length})</h3>` +
      (misses.length ? `<table class="mini"><tr><th>id</th><th>question</th><th>searched</th><th>top 5</th></tr>${misses.map((m) => `<tr><td>${m.id}</td><td>${esc(gq[m.id]?.q)}</td><td>${esc(m.query)}</td><td><code>${m.top.map(esc).join(" ")}</code></td></tr>`).join("")}</table>` : `<p class="muted">None.</p>`) + faith;
  } catch (e) { $("#ev-rag").innerHTML = `<span class="muted">${esc(e.message)}</span>`; }
  try {
    const d = await api("/api/results/extraction");
    $("#ev-ext").innerHTML = `<p>Validity: <strong>${d.validity.valid}/${d.validity.total}</strong> valid (${d.validity.repaired} after repair), ${d.validity.needs_review.length} in needs_review (${d.validity.needs_review.join(", ")}).
      Overall field accuracy <strong>${(d.overall.accuracy * 100).toFixed(1)}%</strong> on ${d.n} hand-labelled emails; ${d.fully_correct}/${d.n} fully correct.</p>
      <table><tr><th>field</th><th class="num">correct</th><th></th><th class="num">accuracy</th></tr>${d.fields.map((f) => `<tr><td>${esc(f.field)}</td><td class="num">${f.correct}/${d.n}</td><td><div class="bar"><span style="width:${f.accuracy * 100}%"></span></div></td><td class="num">${(f.accuracy * 100).toFixed(1)}%</td></tr>`).join("")}</table>
      <h3 style="margin-top:16px">SKU reality check</h3><p class="small">${d.sku_check.filled} SKUs filled in from words · <strong>${d.sku_check.invented} do not exist</strong> · ${d.sku_check.wrong_real} real but wrong</p>
      ${d.sku_check.rows.length ? `<table class="mini">${d.sku_check.rows.map((r) => `<tr><td>${r.email}</td><td><code>${esc(r.sku)}</code></td><td class="bad-cell">${esc(r.problem)}</td><td>${esc(r.description)}</td></tr>`).join("")}</table>` : ""}`;
  } catch (e) { $("#ev-ext").innerHTML = `<span class="muted">${esc(e.message)}</span>`; }
}
