"use strict";
/* Demonstrator front-end: plain JS, no build step. */

const S = {
  meta: null, questions: [], conv: null, qid: null, scope: "conversation", cat: "",
  model: "bge-m3", method: "two_stage", alpha: 0.7,
};
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f3 = (x) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(3));
const f2 = (x) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(2));
const CAT = { 1: "Cat. 1", 2: "Cat. 2 · Temporal", 3: "Cat. 3" };
const COLORS = { segments: "#1f8a70", facts: "#c2532b", turns: "#6b7a99", summaries: "#a3a9b6", two_stage: "#2a5bd7",
  reversed: "#d08a2b", three_stage: "#7a4fd0", hybrid: "#b7881c" };
const METHOD_DESC = {
  turns: "Each dialogue turn stored on its own (baseline).",
  segments: "Sliding windows of 5 turns, stride 3 (2 turns overlap).",
  facts: "Atomic facts extracted per turn by Qwen2.5-7B.",
  summaries: "One BART-large-CNN summary per session.",
  two_stage: "Top-20 segments, + best matching fact score, keep top-10.",
  reversed: "Top-20 facts, + best matching segment score, keep top-10.",
  three_stage: "2-stage, then Qwen2.5-14B scores the top-5 (1–10), + score/10.",
  hybrid: "α · dense + (1−α) · TF-IDF (char 3–5-grams) on segments.",
};

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

async function pollJob(id, bar, msgEl) {
  bar.style.display = "block";
  for (;;) {
    const j = await api(`/api/job?id=${id}`);
    $("span", bar).style.width = `${Math.round(j.progress * 100)}%`;
    if (msgEl) msgEl.textContent = j.message || `${Math.round(j.progress * 100)}% · ${j.elapsed}s`;
    if (j.status === "done") { bar.style.display = "none"; if (msgEl) msgEl.textContent = `Done in ${j.elapsed}s`; return j.result; }
    if (j.status === "error") { bar.style.display = "none"; throw new Error(j.message); }
    await new Promise((res) => setTimeout(res, 400));
  }
}

function busy(btn, on, label) {
  if (on) { btn.dataset.label = btn.innerHTML; btn.innerHTML = `<span class="spinner"></span> ${label || "Working…"}`; btn.disabled = true; }
  else { btn.innerHTML = btn.dataset.label || btn.innerHTML; btn.disabled = false; }
}

function segControl(el, onChange) {
  $$("button", el).forEach((b) => b.addEventListener("click", () => {
    $$("button", el).forEach((x) => x.classList.toggle("active", x === b));
    onChange(b.dataset.v);
  }));
}

const modelLabel = (id) => S.meta.models.find((m) => m.id === id)?.label || id;
// Recommendations of the advisor (tab 5), one per embedding model.
const ADVICE = {
  "bert-base":   { prefers: "facts",    temporalFacts: true,  tfidf: 0.5, llmGain: true },
  "minilm-l12":  { prefers: "facts",    temporalFacts: true,  tfidf: 0.5, llmGain: true },
  "gte-large":   { prefers: "facts",    temporalFacts: true,  tfidf: 0.3, llmGain: false },
  "bge-m3":      { prefers: "segments", temporalFacts: false, tfidf: 0.3, llmGain: false },
  "e5-large-v2": { prefers: "segments", temporalFacts: false, tfidf: 0.3, llmGain: false },
  "me5-large":   { prefers: "segments", temporalFacts: false, tfidf: 0.3, llmGain: false },
};

/* ═════════════════════════ charts (SVG) ═════════════════════════ */
function groupedBars({ groups, series, height = 260, yMax, yLabel = "MRR", refLine }) {
  const W = 640, H = height, m = { t: 18, r: 10, b: 46, l: 44 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const raw = yMax || Math.max(0.01, ...series.flatMap((s) => s.values.filter((v) => v != null))) * 1.12;
  const step = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20].find((st) => raw / st <= 4) || 50;
  const max = Math.ceil(raw / step) * step;
  const gw = iw / groups.length, bw = Math.min(26, (gw * 0.78) / series.length);
  const y = (v) => m.t + ih - (v / max) * ih;
  let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img">`;
  for (let i = 0; i <= Math.round(max / step); i++) {
    const v = i * step;
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="#eef0f4"/>`;
    svg += `<text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${+v.toFixed(2)}</text>`;
  }
  svg += `<text x="12" y="${m.t + ih / 2}" transform="rotate(-90 12 ${m.t + ih / 2})" text-anchor="middle">${yLabel}</text>`;
  if (refLine != null) svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(refLine)}" y2="${y(refLine)}" stroke="#8a93a3" stroke-dasharray="4 3"/>`;
  groups.forEach((g, gi) => {
    const x0 = m.l + gi * gw + (gw - bw * series.length) / 2;
    series.forEach((s, si) => {
      const v = s.values[gi];
      if (v == null) return;
      const x = x0 + si * bw;
      svg += `<rect x="${x}" y="${y(v)}" width="${bw - 3}" height="${m.t + ih - y(v)}" rx="3" fill="${s.color}"><title>${esc(s.name)} · ${esc(g)}: ${f3(v)}</title></rect>`;
      svg += `<text x="${x + (bw - 3) / 2}" y="${y(v) - 4}" text-anchor="middle" style="font-size:9.5px">${v.toFixed(2)}</text>`;
    });
    svg += `<text x="${m.l + gi * gw + gw / 2}" y="${H - m.b + 16}" text-anchor="middle" style="font-weight:600;fill:#1d2433">${esc(g)}</text>`;
  });
  svg += `</svg>`;
  const legend = `<div class="legend small">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`;
  return legend + svg;
}

function reBars(rows) { /* rows: [{label, re}] diverging around 1 */
  const W = 640, rowH = 30, m = { l: 110, r: 50, t: 10 }, H = m.t + rows.length * rowH + 26;
  const lo = 0.6, hi = 1.6, x = (v) => m.l + ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * (W - m.l - m.r);
  let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
  [0.6, 0.8, 1.0, 1.2, 1.4, 1.6].forEach((t) => {
    svg += `<line x1="${x(t)}" x2="${x(t)}" y1="${m.t}" y2="${H - 22}" stroke="${t === 1 ? "#8a93a3" : "#eef0f4"}" ${t === 1 ? 'stroke-dasharray="4 3"' : ""}/>`;
    svg += `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t.toFixed(1)}</text>`;
  });
  rows.forEach((r, i) => {
    const yy = m.t + i * rowH + 6, seg = r.re >= 1, c = seg ? "#1f8a70" : "#c2532b";
    svg += `<text x="${m.l - 8}" y="${yy + 13}" text-anchor="end" style="font-weight:600;fill:#1d2433">${esc(r.label)}</text>`;
    svg += `<rect x="${Math.min(x(1), x(r.re))}" y="${yy}" width="${Math.abs(x(r.re) - x(1))}" height="18" rx="3" fill="${c}"/>`;
    svg += `<text x="${seg ? x(r.re) + 5 : x(r.re) - 5}" y="${yy + 13}" text-anchor="${seg ? "start" : "end"}" style="fill:${c};font-weight:700">${f2(r.re)}</text>`;
  });
  return svg + `</svg><div class="legend small"><span><i style="background:#c2532b"></i>facts preferred (R<sub>e</sub> &lt; 1)</span><span><i style="background:#1f8a70"></i>segments preferred (R<sub>e</sub> &gt; 1)</span></div>`;
}

function heatCell(v) {
  if (v == null) return `<td class="num">–</td>`;
  const d = Math.max(-1, Math.min(1, (v - 1) / 0.6));
  const bg = d >= 0 ? `rgba(31,138,112,${0.12 + 0.6 * d})` : `rgba(194,83,43,${0.12 + 0.6 * -d})`;
  return `<td class="num" style="background:${bg};color:${Math.abs(d) > 0.55 ? "#fff" : "#1d2433"};font-weight:650">${f2(v)}</td>`;
}

/* ═════════════════════════ init ═════════════════════════ */
async function init() {
  S.meta = await api("/api/meta");
  S.questions = await api("/api/questions");
  renderStatus();
  setupTabs();
  setupAsk();
  setupReversal();
  setupBench();
  setupCustom();
  setupHow();
}

function renderStatus() {
  const m = S.meta, idx = m.models.filter((x) => x.indexed).length, ol = m.ollama;
  const hasRerank = ol.includes(m.params.rerank_llm);
  $("#status").innerHTML = [
    `<span class="chip ${idx === 6 ? "ok" : "warn"}"><span class="dot"></span>${idx}/6 embedding models indexed</span>`,
    `<span class="chip ok"><span class="dot"></span>${m.index.counts.turns} turns · ${m.index.counts.segments} segments · ${m.index.counts.facts} facts · ${m.index.counts.summaries} summaries</span>`,
    `<span class="chip ${hasRerank ? "ok" : "warn"}"><span class="dot"></span>Ollama ${ol.length ? (hasRerank ? `· ${m.params.rerank_llm}` : "· rerank model missing") : "offline (LLM stage off)"}</span>`,
  ].join("");
}

function setupTabs() {
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => {
    $$("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
    $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${b.dataset.tab}`));
    if (b.dataset.tab === "reversal") updateCmpLabel();
  }));
}

function modelOptions(sel, onlyIndexed = true) {
  sel.innerHTML = S.meta.models.filter((m) => !onlyIndexed || m.indexed).map((m) => {
    return `<option value="${m.id}">${esc(m.label)}</option>`;
  }).join("");
}

/* ═════════════════════════ TAB 1: ASK ═════════════════════════ */
function setupAsk() {
  const convSel = $("#conv");
  convSel.innerHTML = S.meta.conversations.map((c) =>
    `<option value="${c.id}">${c.id} · ${esc(c.speakers[0])} & ${esc(c.speakers[1])} (${c.sessions} sessions, ${c.questions} Q)</option>`).join("");
  S.conv = convSel.value;
  convSel.addEventListener("change", () => { S.conv = convSel.value; S.qid = null; renderQList(); renderQPanel(); });

  segControl($("#scope"), (v) => { S.scope = v; });
  segControl($("#catfilter"), (v) => { S.cat = v; renderQList(); });
  $("#qsearch").addEventListener("input", renderQList);
  $("#qtext").addEventListener("input", () => {
    if ($("#qtext").value.trim()) { S.qid = null; $$(".qitem").forEach((x) => x.classList.remove("active")); renderQPanel(); }
  });

  modelOptions($("#model"));
  $("#model").value = S.meta.models.find((m) => m.id === "bge-m3" && m.indexed) ? "bge-m3" : $("#model").value;
  S.model = $("#model").value;
  $("#model").addEventListener("change", () => { S.model = $("#model").value; });

  const hasRerank = S.meta.ollama.includes(S.meta.params.rerank_llm);
  $("#methods").innerHTML = S.meta.methods.map((m) => {
    const dis = m.llm && !hasRerank;
    return `<label class="method ${m.id === S.method ? "active" : ""} ${dis ? "disabled" : ""}" data-v="${m.id}">
      <input type="radio" name="method" value="${m.id}" ${m.id === S.method ? "checked" : ""} ${dis ? "disabled" : ""}>
      <span><span class="t">${esc(m.label)}</span><br><span class="d">${esc(METHOD_DESC[m.id])}${dis ? " Needs Ollama with " + esc(S.meta.params.rerank_llm) + "." : ""}</span></span></label>`;
  }).join("");
  $$("#methods input").forEach((r) => r.addEventListener("change", () => {
    S.method = r.value;
    $$("#methods .method").forEach((x) => x.classList.toggle("active", x.dataset.v === r.value));
    $("#alphafield").style.display = r.value === "hybrid" ? "block" : "none";
  }));
  $("#alpha").addEventListener("input", () => { S.alpha = +$("#alpha").value; $("#alphav").textContent = S.alpha.toFixed(2); });
  $("#run").addEventListener("click", runSearch);
  renderQList();
  // start with an illustrative question
  const first = S.questions.find((q) => q.conv === S.conv);
  if (first) selectQuestion(first.qid);
}

function renderQList() {
  const term = $("#qsearch").value.toLowerCase();
  const qs = S.questions.filter((q) => q.conv === S.conv && (!S.cat || String(q.category) === S.cat)
    && (!term || q.question.toLowerCase().includes(term)));
  $("#qlist").innerHTML = qs.map((q) => `<div class="qitem ${q.qid === S.qid ? "active" : ""}" data-q="${q.qid}">
      <span class="tag c${q.category}">${CAT[q.category]}</span>${esc(q.question)}</div>`).join("")
    || `<div class="qitem small">No questions match.</div>`;
  $$("#qlist .qitem[data-q]").forEach((el) => el.addEventListener("click", () => selectQuestion(+el.dataset.q)));
}

function selectQuestion(qid) {
  S.qid = qid;
  $("#qtext").value = "";
  $$(".qitem").forEach((x) => x.classList.toggle("active", +x.dataset.q === qid));
  renderQPanel();
}

function renderQPanel() {
  const q = S.qid != null ? S.questions[S.qid] : null;
  if (!q) {
    $("#qpanel").innerHTML = `<div class="qcard"><div class="q">${esc($("#qtext").value) || "Free question"}</div></div>
      <div class="small" style="margin-top:6px">No ground truth for free questions: inspect the retrieved memory yourself.</div>`;
    return;
  }
  $("#qpanel").innerHTML = `<div class="qcard">
      <div><div class="q">${esc(q.question)}</div>
        <div class="meta" style="margin-top:6px"><span class="tag c${q.category}">${CAT[q.category]}</span>
        Gold answer: <b>${esc(q.answer)}</b></div>
        <div class="meta" style="margin-top:6px">Evidence turns:
          ${q.evidence.map((u) => `<span class="ev" data-uid="${esc(u)}" title="Open session">${esc(u.split("|")[1])}</span>`).join("")}</div>
      </div><div class="small" style="text-align:right">${esc(q.conv)}<br>question #${q.qid}</div></div>
    <div id="metricsbox"></div>`;
  $$("#qpanel .ev").forEach((el) => el.addEventListener("click", () => openSession(el.dataset.uid, q.evidence, [])));
}

async function runSearch() {
  const btn = $("#run");
  const free = $("#qtext").value.trim();
  if (S.qid == null && !free) { $("#results").innerHTML = `<div class="notice err">Pick a question or type one.</div>`; return; }
  busy(btn, true, S.method === "three_stage" ? "LLM scoring…" : "Retrieving…");
  const body = { store: "locomo", model: S.model, method: S.method, qid: free ? null : S.qid,
    question: free || null, scope: S.scope === "conversation" ? S.conv : "all", alpha: S.alpha };
  try {
    const r = await api("/api/search", body);
    renderMetrics(r);
    $("#results").innerHTML = renderResults(r.results, r.evidence || []);
    bindResultLinks($("#results"), r.evidence || [], r.results);
    if (!free) methodStrip(); else $("#methodstrip").style.display = "none";
  } catch (e) {
    $("#results").innerHTML = `<div class="notice err">${esc(e.message)}</div>`;
  } finally { busy(btn, false); }
}

function renderMetrics(r) {
  const box = $("#metricsbox");
  if (!box) return;
  if (!r.metrics) { box.innerHTML = ""; return; }
  const m = r.metrics;
  const cell = (k, v, cls = "") => `<div class="metric"><div class="k">${k}</div><div class="v ${cls}">${v}</div></div>`;
  box.innerHTML = `<div class="metrics">
    ${cell("First hit at", m.first_hit ? `#${m.first_hit}` : "none", m.first_hit === 1 ? "good" : m.first_hit ? "" : "bad")}
    ${cell("Reciprocal rank", f3(m.rr))}
    ${cell("Hit@1", m.hit_1, m.hit_1 ? "good" : "bad")}${cell("Hit@5", m.hit_5, m.hit_5 ? "good" : "bad")}
    ${cell("Hit@10", m.hit_10, m.hit_10 ? "good" : "bad")}${cell("Latency", `${r.ms} ms`)}</div>`;
}

function scoreStack(r) {
  const p = r.parts, parts = [];
  if (p.alpha != null) {
    parts.push(["dense", p.alpha * p.semantic_norm, COLORS.two_stage], ["tf-idf", (1 - p.alpha) * p.tfidf_norm, COLORS.hybrid]);
  } else {
    parts.push(["semantic", Math.max(0, p.semantic), COLORS.two_stage]);
    if (p.fact_bonus != null) parts.push(["fact", Math.max(0, p.fact_bonus), COLORS.facts]);
    if (p.segment_bonus != null) parts.push(["segment", Math.max(0, p.segment_bonus), COLORS.segments]);
    if (p.llm_score != null) parts.push(["LLM/10", p.llm_score / 10, COLORS.three_stage]);
  }
  const scale = parts.length > 1 ? 3 : 1;
  const bar = parts.map(([n, v, c]) => `<span style="width:${Math.min(100, (v / scale) * 100)}%;background:${c}" title="${n}: ${f3(v)}"></span>`).join("");
  const leg = parts.map(([n, v, c]) => `<span><i style="background:${c}"></i>${n} ${f3(v)}</span>`).join("");
  return `<div class="scorebox"><div class="total">${f3(r.score)}</div><div class="stack">${bar}</div><div class="legend">${leg}</div></div>`;
}

function renderResults(results, evidence) {
  if (!results.length) return `<div class="panel empty">Nothing retrieved (empty memory for this representation).</div>`;
  const ev = new Set(evidence);
  const hasGT = evidence.length > 0;
  return `<div class="results">${results.map((r, i) => {
    const hit = hasGT && r.uids.some((u) => ev.has(u));
    let body;
    if (r.rep === "segments" || r.rep === "turns") {
      const lines = r.text.split("\n");
      body = lines.map((l, li) => {
        const u = r.uids[li];
        return `<span class="line ${ev.has(u) ? "evi" : ""}"><span class="did">${esc((u || "").split("|")[1] || "")}</span>${esc(l)}</span>`;
      }).join("");
    } else if (r.rep === "facts") {
      body = `<span class="line ${ev.has(r.uids[0]) ? "evi" : ""}">${esc(r.text)}</span>
        <div class="rfoot">extracted from <span class="mono">${esc(r.dia_ids[0])}</span>: “${esc(r.source || "")}”</div>`;
    } else {
      body = `<span class="line">${esc(r.text)}</span>
        <div class="rfoot">summary of session ${r.session} (${r.uids.length} turns${hasGT ? `, ${r.uids.filter((u) => ev.has(u)).length} evidence` : ""})</div>`;
    }
    const p = r.parts;
    let support = "";
    if (p.fact_text) support += `<div class="support">Best supporting fact (+${f3(p.fact_bonus)}): ${esc(p.fact_text)}</div>`;
    if (p.segment_bonus != null) support += `<div class="support seg">Best covering segment score: +${f3(p.segment_bonus)}</div>`;
    if (p.llm_score != null) support += `<div class="support llm">LLM relevance: ${p.llm_score}/10 → +${(p.llm_score / 10).toFixed(1)}${p.llm_error ? ` (LLM unavailable, neutral score: ${esc(p.llm_error)})` : ""}</div>`;
    if (p.stage1_rank) support += `<div class="rfoot">stage-1 rank #${p.stage1_rank} → final #${i + 1}</div>`;
    return `<div class="result ${hit ? "hit" : "miss"}">
      <div class="rank">${i + 1}${hasGT ? `<div><span class="badge ${hit ? "hit" : "miss"}">${hit ? "HIT" : "miss"}</span></div>` : ""}</div>
      <div><div class="rtext">${body}</div>${support}
        <div class="rfoot"><span class="tag ${r.rep === "facts" ? "fact" : r.rep === "segments" ? "seg" : ""}">${r.rep}</span>
        ${esc(r.conv)} · <button class="linkish" data-open="${esc(r.uids[0])}">open session ${r.session}</button></div></div>
      ${scoreStack(r)}</div>`;
  }).join("")}</div>`;
}

function bindResultLinks(root, evidence, results) {
  const retrieved = results.flatMap((r) => r.uids);
  $$("[data-open]", root).forEach((b) => b.addEventListener("click", () => openSession(b.dataset.open, evidence, retrieved)));
}

async function openSession(uid, evidence, retrieved) {
  const [conv, did] = uid.split("|");
  const session = did.slice(1).split(":")[0];
  const s = await api(`/api/session?conv=${encodeURIComponent(conv)}&session=${session}`);
  const ev = new Set(evidence), ret = new Set(retrieved);
  $("#mtitle").textContent = `${conv} · session ${session}${s.date ? " · " + s.date : ""}`;
  $("#mbody").innerHTML = s.turns.map((t) => `<div class="turn ${ev.has(t.uid) ? "evi" : ""} ${ret.has(t.uid) ? "ret" : ""}" id="t-${esc(t.dia_id.replace(":", "-"))}">
      <span class="mono">${esc(t.dia_id)}</span><span class="spk">${esc(t.speaker)}</span><span>${esc(t.text)}</span></div>`).join("")
    + `<div class="legend small" style="margin-top:10px"><span><i style="background:#fff3c4"></i>evidence turn</span><span><i style="background:#2a5bd7"></i>retrieved in the current top-10</span></div>`;
  $("#modal").classList.add("open");
  const el = $(`#t-${did.replace(":", "-")}`);
  if (el) el.scrollIntoView({ block: "center" });
}
$("#mclose").addEventListener("click", () => $("#modal").classList.remove("open"));
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#modal").classList.remove("open"); });

async function methodStrip() {
  const strip = $("#methodstrip");
  strip.style.display = "block";
  strip.innerHTML = `<h3>All pipelines on this question · ${esc(modelLabel(S.model))}</h3><div class="small">computing…</div>`;
  const methods = S.meta.methods.filter((m) => !m.llm).map((m) => m.id);
  const scope = S.scope === "conversation" ? S.conv : "all";
  const out = await Promise.all(methods.map((m) => api("/api/search", { store: "locomo", model: S.model, method: m, qid: S.qid, scope, alpha: S.alpha })
    .then((r) => [m, r.metrics]).catch(() => [m, null])));
  const cells = out.map(([m, met]) => {
    const fh = met?.first_hit;
    const bg = !fh ? "#f6e5e5" : fh === 1 ? "#d9f1e8" : fh <= 3 ? "#eaf6f1" : "#f5f6f8";
    return `<td class="num"><span class="cell-rank" style="background:${bg}">${fh ? "#" + fh : "–"}</span></td>`;
  }).join("");
  strip.innerHTML = `<h3>All pipelines on this question · ${esc(modelLabel(S.model))}</h3>
    <table class="data"><tr>${methods.map((m) => `<th class="num">${esc(S.meta.methods.find((x) => x.id === m).label.split(":")[0])}</th>`).join("")}</tr>
    <tr>${cells}</tr></table><div class="hint">Rank of the first item containing an evidence turn (top-10).</div>`;
}

/* ═════════════════════════ TAB 2: REVERSAL ═════════════════════════ */
function setupReversal() {
  let scope = "all";
  segControl($("#revscope"), (v) => { scope = v; });

  $("#revrun").addEventListener("click", async () => {
    const btn = $("#revrun");
    busy(btn, true, "Running…");
    try {
      const models = S.meta.models.filter((m) => m.indexed).map((m) => m.id);
      const { job } = await api("/api/evaluate", { models, methods: ["segments", "facts"], scope_mode: scope });
      const res = await pollJob(job, $("#revprog"), $("#revmsg"));
      const runs = res.runs;
      $("#revchart").innerHTML = `<div class="two"><div>` + groupedBars({ groups: runs.map((r) => r.label),
        series: [{ name: "Segments (W=5,S=3)", color: COLORS.segments, values: runs.map((r) => r.methods.segments.mrr) },
          { name: `Facts (${S.meta.index.facts_llm})`, color: COLORS.facts, values: runs.map((r) => r.methods.facts.mrr) }] })
        + `</div><div><h3 style="margin-top:14px">Segment/Fact ratio R<sub>e</sub></h3>`
        + reBars(runs.map((r) => ({ label: r.label, re: r.r_e })))
        + `<table class="data" style="margin-top:8px"><tr><th>Model</th><th class="num">R<sub>e</sub></th><th>Preference</th></tr>
          ${runs.map((r) => `<tr><td>${esc(r.label)}</td>${heatCell(r.r_e)}
            <td class="${r.r_e >= 1 ? "pref-seg" : "pref-fact"}">${r.r_e >= 1 ? "Segments" : "Facts"}</td></tr>`).join("")}</table>
          <p class="small">${res.n_questions} questions · ${scope === "conversation" ? "each question searches its own conversation" : "one memory shared by all 10 conversations"}.</p></div></div>`;
    } catch (e) { $("#revmsg").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
    finally { busy(btn, false); }
  });
  $("#cmprun").addEventListener("click", runCompare);
}

function updateCmpLabel() {
  const q = S.qid != null ? S.questions[S.qid] : null;
  $("#cmpq").innerHTML = q ? `<span class="tag c${q.category}">${CAT[q.category]}</span><b>${esc(q.question)}</b> (${esc(q.conv)})`
    : `Select a benchmark question in tab 1 first.`;
}

async function runCompare() {
  if (S.qid == null) { updateCmpLabel(); return; }
  const btn = $("#cmprun");
  busy(btn, true, "Comparing…");
  try {
    const [r, mp] = await Promise.all([api("/api/compare", { qid: S.qid, scope: S.scope }),
      api("/api/map", { qid: S.qid, scope: S.scope })]);
    $("#mapout").innerHTML = mp.maps.map(memoryMap).join("");
    const cell = (x) => {
      const fh = x.first_hit, bg = !fh ? "#f6e5e5" : fh === 1 ? "#d9f1e8" : fh <= 3 ? "#eaf6f1" : "#f5f6f8";
      return `<td class="num"><span class="cell-rank" style="background:${bg}" title="${esc(x.top)}">${fh ? "#" + fh : "–"}</span></td>`;
    };
    $("#cmpout").innerHTML = `<table class="data"><tr><th>Model</th><th class="num">Segments</th><th class="num">Facts</th>
      <th class="num">2-stage</th><th class="num">Hybrid 0.7</th><th>Winner on this question</th></tr>
      ${r.rows.map((row) => {
        const s = row.segments.rr, f = row.facts.rr;
        const w = s === f ? "tie" : s > f ? `<span class="pref-seg">segments</span>` : `<span class="pref-fact">facts</span>`;
        return `<tr><td><b>${esc(row.label)}</b></td>
          ${cell(row.segments)}${cell(row.facts)}${cell(row.two_stage)}${cell(row.hybrid)}<td>${w}</td></tr>`;
      }).join("")}</table>
      <p class="small">Gold answer: <b>${esc(r.answer)}</b>. Hover a rank to see the top retrieved item. A single question is anecdotal:
      the reversal is a property of the averages (run the benchmark above).</p>`;
  } catch (e) { $("#cmpout").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
  finally { busy(btn, false); }
}

function memoryMap(m) {
  const W = 300, c = W / 2, R = c - 18, span = m.cos_max - m.cos_min || 1;
  const rOf = (cos) => R * (0.12 + 0.88 * (m.cos_max - cos) / span);
  let svg = `<svg viewBox="0 0 ${W} ${W}" role="img" aria-label="Memory map ${esc(m.label)}">`;
  [0, 1 / 3, 2 / 3, 1].forEach((f) => {
    const cos = m.cos_max - f * span, r = rOf(cos);
    svg += `<circle cx="${c}" cy="${c}" r="${r}" fill="none" stroke="#e3e6ec" stroke-dasharray="${f ? "3 3" : ""}"/>`
      + `<text x="${c + 3}" y="${c - r - 2}" class="ring">${f2(cos)}</text>`;
  });
  const pts = [...m.points].sort((a, b) => a.evidence - b.evidence);
  pts.forEach((p) => {
    const x = c + p.x * R, y = c + p.y * R;
    svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${p.evidence ? 6 : 4}" fill="${COLORS[p.rep]}"
      fill-opacity="${p.evidence ? 1 : 0.6}" stroke="${p.evidence ? "#111" : "none"}" stroke-width="2">
      <title>${p.rep === "segments" ? "Segment" : "Fact"} #${p.rank} · cos ${f3(p.cos)}${p.evidence ? " · evidence" : ""}&#10;${esc(p.text)}</title></circle>`;
  });
  svg += `<path d="M${c - 7} ${c}h14M${c} ${c - 7}v14" stroke="#1d2433" stroke-width="2.5"/></svg>`;
  const mean = (rep) => { const v = m.points.filter((p) => p.rep === rep).map((p) => p.cos); return v.reduce((a, b) => a + b, 0) / v.length; };
  const first = (rep) => { const e = m.points.filter((p) => p.rep === rep && p.evidence); return e.length ? "#" + Math.min(...e.map((p) => p.rank)) : "–"; };
  return `<figure class="map"><figcaption><b>${esc(m.label)}</b></figcaption>${svg}
    <div class="small">first evidence: <span class="pref-seg">segment ${first("segments")}</span> ·
      <span class="pref-fact">fact ${first("facts")}</span><br>mean cos: segments ${f3(mean("segments"))} · facts ${f3(mean("facts"))}</div></figure>`;
}

/* ═════════════════════════ TAB 3: BENCH ═════════════════════════ */
function setupBench() {
  $("#bmodels").innerHTML = S.meta.models.filter((m) => m.indexed).map((m) =>
    `<label style="display:block"><input type="checkbox" value="${m.id}" ${["bert-base", "bge-m3"].includes(m.id) ? "checked" : ""}> ${esc(m.label)}</label>`).join("");
  $("#bmethods").innerHTML = S.meta.methods.filter((m) => !m.llm).map((m) =>
    `<label style="display:block"><input type="checkbox" value="${m.id}" ${["segments", "facts", "two_stage"].includes(m.id) ? "checked" : ""}> ${esc(m.label)}</label>`).join("");
  $("#bconv").innerHTML += S.meta.conversations.map((c) => `<option value="${c.id}">${c.id} (${c.questions} questions)</option>`).join("");
  let scope = "all";
  segControl($("#bscope"), (v) => { scope = v; });
  $("#balpha").addEventListener("input", () => { $("#balphav").textContent = (+$("#balpha").value).toFixed(2); });

  $("#brun").addEventListener("click", async () => {
    const models = $$("#bmodels input:checked").map((x) => x.value);
    const methods = $$("#bmethods input:checked").map((x) => x.value);
    if (!models.length || !methods.length) { $("#bmsg").textContent = "Select at least one model and one pipeline."; return; }
    const btn = $("#brun");
    busy(btn, true, "Running…");
    try {
      const { job } = await api("/api/evaluate", { models, methods, scope_mode: scope, conv: $("#bconv").value || null, alpha: +$("#balpha").value });
      renderBench(await pollJob(job, $("#bprog"), $("#bmsg")), methods);
    } catch (e) { $("#bmsg").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
    finally { busy(btn, false); }
  });
}

function renderBench(res, methods) {
  const runs = res.runs, label = (m) => S.meta.methods.find((x) => x.id === m).label;
  const table = (key, title) => `<div class="panel"><h3>${title}</h3><table class="data"><tr><th>Pipeline</th>${runs.map((r) => `<th class="num">${esc(r.label)}</th>`).join("")}</tr>
    ${methods.map((m) => `<tr><td><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${COLORS[m]};margin-right:6px"></i>${esc(label(m))}</td>
      ${runs.map((r) => {
        const v = r.methods[m]?.[key], best = Math.max(...methods.map((mm) => r.methods[mm]?.[key] ?? -1));
        return `<td class="num ${v === best ? "best" : ""}">${f3(v)}</td>`;
      }).join("")}</tr>`).join("")}</table></div>`;
  let html = `<div class="panel"><h3>MRR (${res.n_questions} questions)</h3>` + groupedBars({ groups: runs.map((r) => r.label),
    series: methods.map((m) => ({ name: label(m), color: COLORS[m], values: runs.map((r) => r.methods[m]?.mrr) })) }) + `</div>`;
  html += table("mrr", "MRR (best per model in bold)") + table("hit_5", "Hit@5") + table("hit_10", "Hit@10");
  if (methods.includes("segments") && methods.includes("facts")) {
    html += `<div class="panel"><h3>Segment/Fact ratio R<sub>e</sub> by category</h3><table class="data">
      <tr><th>Model</th><th class="num">Overall</th>${[1, 2, 3].map((c) => `<th class="num">${CAT[c]}</th>`).join("")}</tr>
      ${runs.map((r) => `<tr><td><b>${esc(r.label)}</b></td>${heatCell(r.r_e)}
        ${[1, 2, 3].map((c) => heatCell(r.r_e_by_category?.[c])).join("")}</tr>`).join("")}</table></div>`;
  }
  $("#bout").innerHTML = html;
}

/* ═════════════════════════ TAB 4: CUSTOM ═════════════════════════ */
const SAMPLE = `# Session 1 - 3 March 2026
Ana: Hi Radu! I finally did it, I handed in my resignation at the bank today.
Radu: No way! After six years? What are you going to do next?
Ana: I'm joining a small robotics startup in Cluj as a product manager. I start on the 1st of April.
Radu: That's brave. Are you moving to Cluj then?
Ana: Yes, I found a flat near the Central Park. My cat Pixel is coming with me, of course.
Radu: Pixel will love the balcony. I'm a bit jealous, I'm still stuck with my thesis on battery aging.
Ana: You'll finish it. Didn't your supervisor say the defence is in June?
Radu: Yes, the 18th of June, if the reviewers are quick.

# Session 2 - 20 April 2026
Radu: How is the new job going?
Ana: Exhausting but fun. We are building a warehouse robot that sorts parcels by weight.
Radu: Sounds great. I started running in the mornings to cope with the thesis stress.
Ana: Good idea! I did the Cluj half marathon last year, it took me 2 hours and 5 minutes.
Radu: My goal is a 10k in under 55 minutes by September.
Ana: Pixel is not a fan of the move though, he hides under the sofa all day.

# Session 3 - 2 July 2026
Ana: Congratulations, doctor! How did the defence go?
Radu: It went well, they only asked about the temperature experiments. I'm taking a break in Greece next week.
Ana: You deserve it. Which island?
Radu: Naxos, for ten days with my sister Ioana.
Ana: Our robot passed the first pilot at a courier company in Brasov, so I can finally take a holiday too, in August.
Radu: And Pixel?
Ana: He is fine now, he sleeps on the balcony all afternoon.`;

function setupCustom() {
  $("#cdialogue").value = SAMPLE;
  modelOptions($("#cmodel"), false);
  $("#cmodel").value = "bge-m3";
  const ol = S.meta.ollama;
  $("#cllm").innerHTML = ol.length ? ol.filter((m) => !m.includes("embed")).map((m) => `<option ${m === S.meta.params.fact_llm ? "selected" : ""}>${esc(m)}</option>`).join("")
    : `<option>Ollama not running</option>`;
  $("#cfacts").disabled = !ol.length;
  $("#cfacts").checked = ol.length > 0;
  $("#cq").value = "When does Ana start her new job?";

  $("#cbuild").addEventListener("click", async () => {
    const btn = $("#cbuild");
    busy(btn, true, "Building…");
    $("#cinfo").innerHTML = "";
    try {
      const { job } = await api("/api/custom/build", { dialogue: $("#cdialogue").value, model: $("#cmodel").value,
        extract_facts: $("#cfacts").checked, llm: $("#cllm").value });
      const info = await pollJob(job, $("#cprog"), $("#cmsg"));
      S.customModel = $("#cmodel").value;
      $("#cinfo").innerHTML = `<div class="notice info">${info.sessions} sessions · ${info.turns} turns · ${info.segments} segments · ${info.facts} facts
        (embedded with ${esc(modelLabel(S.customModel))})</div>
        ${info.llm_error ? `<div class="notice err">${esc(info.llm_error)}</div>` : ""}
        ${info.facts_sample.length ? `<div class="small" style="margin-top:8px"><b>Sample of extracted facts</b><ul style="padding-left:18px;margin:4px 0">${info.facts_sample.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></div>` : ""}`;
      const hasFacts = info.facts > 0;
      const allowed = ["turns", "segments", "hybrid"].concat(hasFacts ? ["facts", "two_stage", "reversed"] : [])
        .concat(hasFacts && S.meta.ollama.includes(S.meta.params.rerank_llm) ? ["three_stage"] : []);
      $("#cmethod").innerHTML = S.meta.methods.filter((m) => allowed.includes(m.id))
        .map((m) => `<option value="${m.id}" ${m.id === (hasFacts ? "two_stage" : "segments") ? "selected" : ""}>${esc(m.label)}</option>`).join("");
      $("#cask").disabled = false;
    } catch (e) { $("#cmsg").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
    finally { busy(btn, false); }
  });

  const ask = async () => {
    const btn = $("#cask");
    if (btn.disabled) return;
    busy(btn, true, "…");
    try {
      const r = await api("/api/search", { store: "custom", model: S.customModel, method: $("#cmethod").value, question: $("#cq").value, alpha: 0.7, k: 5 });
      $("#cresults").innerHTML = renderResults(r.results, []);
      $$("#cresults [data-open]").forEach((b) => b.addEventListener("click", () => openSession(b.dataset.open, [], r.results.flatMap((x) => x.uids))));
    } catch (e) { $("#cresults").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
    finally { busy(btn, false); }
  };
  $("#cask").addEventListener("click", ask);
  $("#cq").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });
}

/* ═════════════════════════ TAB 5: HOW ═════════════════════════ */
function pipelineSvg() {
  const box = (x, y, w, h, title, sub, color) => `<g><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="#fff" stroke="${color}" stroke-width="1.6"/>
    <text x="${x + w / 2}" y="${y + 24}" text-anchor="middle" style="font-size:13px;font-weight:650;fill:#1d2433">${title}</text>
    ${sub.map((s, i) => `<text x="${x + w / 2}" y="${y + 43 + i * 15}" text-anchor="middle" style="font-size:11px;fill:#5d6677">${s}</text>`).join("")}</g>`;
  const arrow = (x1, x2, y, label) => `<line x1="${x1}" y1="${y}" x2="${x2 - 6}" y2="${y}" stroke="#8a93a3" stroke-width="1.5" marker-end="url(#ah)"/>
    ${label ? `<text x="${(x1 + x2) / 2}" y="${y - 7}" text-anchor="middle" style="font-size:11px;fill:#5d6677">${label}</text>` : ""}`;
  return `<svg class="pipe" viewBox="0 0 980 230"><defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#8a93a3"/></marker></defs>
    ${box(10, 60, 150, 92, "Query", ["embedded with the", "chosen model e", "(cosine similarity)"], "#2a5bd7")}
    ${arrow(160, 200, 106)}
    ${box(200, 60, 200, 92, "Stage 1 · segments", ["sliding windows W=5, S=3", "top-20 by cos(q, segment)", "context-rich retrieval base"], "#1f8a70")}
    ${arrow(400, 440, 106, "20")}
    ${box(440, 60, 220, 92, "Stage 2 · fact rerank", ["+ max cos(q, fact) over facts", "of the segment's turns", "keep top-10 (evaluated)"], "#c2532b")}
    ${arrow(660, 700, 106, "5")}
    ${box(700, 60, 270, 92, "Stage 3 · LLM rerank (opt.)", ["Qwen2.5-14B rates relevance 1–10", "s = s₂ + score/10", "≈100× costlier per candidate"], "#7a4fd0")}
    <text x="300" y="185" text-anchor="middle" style="font-size:11.5px;fill:#5d6677">Reversed variant: facts top-20 → + best segment score</text>
    <text x="300" y="203" text-anchor="middle" style="font-size:11.5px;fill:#5d6677">Hybrid variant: α · dense + (1−α) · TF-IDF on segments</text>
    <text x="700" y="190" text-anchor="middle" style="font-size:12px;fill:#1d2433">R<tspan baseline-shift="sub" style="font-size:9px">e</tspan> = MRR(segments) / MRR(facts)   →   &gt;1 segments · &lt;1 facts</text>
  </svg>`;
}

async function setupHow() {
  $("#pipeline").innerHTML = pipelineSvg();
  // representation cards built from one real evidence turn
  const q = S.questions.find((x) => x.conv === "conv-26" && x.evidence.length === 1 && x.category === 1) || S.questions[0];
  try {
    const r = await api(`/api/representations?uid=${encodeURIComponent(q.evidence[0])}`);
    const card = (t, d, ex, cls) => `<div class="card"><h4><span class="tag ${cls}">${t}</span></h4><p>${d}</p><div class="ex">${ex}</div></div>`;
    $("#repcards").innerHTML = `<p class="small" style="grid-column:1/-1;margin:0">Question: <b>${esc(q.question)}</b> · evidence ${esc(q.evidence[0].split("|")[1])}</p>`
      + card("Raw turn", `${r.counts.turns} items. The baseline.`, esc(r.turn), "")
      + card("Segment", `${r.counts.segments} items. ${S.meta.params.window} turns, stride ${S.meta.params.stride}: deterministic, zero LLM cost.`, esc(r.segment), "seg")
      + card("Atomic facts", `${r.counts.facts} items, extracted by ${esc(S.meta.index.facts_llm)}.`, r.facts.map((f) => "• " + esc(f)).join("\n") || "(no fact)", "fact")
      + card("Session summary", `${r.counts.summaries} items, by BART-large-CNN on the first 1024 characters of the session. Lossy: the evidence is often gone (worst representation on every model).`, esc(r.summary), "");
  } catch (e) { $("#repcards").innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }

  // advisor
  modelOptions($("#advmodel"), false);
  $("#advmodel").value = "bert-base";
  $("#advmodel").addEventListener("change", advise);
  advise();
}

function advise() {
  const a = ADVICE[$("#advmodel").value], seg = a.prefers === "segments";
  const items = [
    `<b>Primary representation:</b> ${seg ? `<span class="pref-seg">sliding-window segments</span>` : `<span class="pref-fact">LLM-extracted atomic facts</span>`}.
      Run tab 2 to see the Segment/Fact ratio of this model on the whole benchmark.`,
    `<b>Pipeline:</b> segments → fact rerank (2-stage). It improves every model, and segments are the better retrieval base for all six.
      ${seg ? "Your model also benefits from the reversed direction (facts → segment rerank)." : "Do not add segment reranking on top of facts: it does not help fact-preferring models."}`,
    `<b>Temporal questions:</b> ${a.temporalFacts ? "favour facts for this model" : "still favour segments, by the smallest margin of the three categories"}.`,
    `<b>Sparse signal:</b> add TF-IDF with weight ${a.tfidf === 0.5 ? "0.5 (50/50)" : "0.3 (70/30)"}.`,
    `<b>LLM reranking:</b> ${a.llmGain ? "worth it if latency allows: weak encoders gain the most." : "small gain for a strong encoder: usually not worth ≈100× the cost."}`,
    `<b>Avoid:</b> session summaries as the only memory (worst representation for every model).`,
  ];
  $("#advice").innerHTML = `<ul style="padding-left:18px;margin:6px 0">${items.map((x) => `<li style="margin-bottom:6px">${x}</li>`).join("")}</ul>`;
}

init().catch((e) => {
  document.querySelector("main").innerHTML = `<div class="notice err">Could not start: ${esc(e.message)}</div>`;
});
