"use strict";
// Skillsmith dashboard: vanilla JS, hand-built SVG, no CDN, works offline.

const S = { meta: null, skills: [], sessions: [], patterns: null, trig: null, sweeps: null, tab: "skills", sel: null, detail: null, sub: "SKILL.md", selSession: null, sessionDetail: null,
  filter: "all", lab: null, claude: null, mine: { min_support: null, max_gap: 2, min_len: 3 }, busy: false };
const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => [...el.querySelectorAll(q)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n) => Math.round(n).toLocaleString("en-US");
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const trunc = (s, n) => (String(s).length > n ? String(s).slice(0, n - 1) + "…" : String(s));
const PAL = ["#3987e5", "#2fb344", "#fab219", "#a78bfa", "#ec6aa3", "#35c4c4", "#e0733b", "#9ad04b"];
const catColor = (sym) => sym.startsWith("bash:") ? "#3987e5" : sym.startsWith("read:") ? "#2fb344" : /^(edit|write):/.test(sym) ? "#fab219" : sym === "search" ? "#a78bfa" : /^(mcp|agent|web)/.test(sym) ? "#ec6aa3" : "#8f8e86";
const symLabel = (s) => s.replace(/^bash:/, "");

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body));
  return body;
}
const post = (p, d = {}) => api(p, { method: "POST", body: JSON.stringify(d) });
function toast(msg, bad = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 4500);
}

// ------------------------------------------------------------------ data
async function loadAll() {
  [S.meta, S.skills, S.sessions, S.patterns, S.trig] = await Promise.all([api("/api/meta"), api("/api/skills"), api("/api/sessions"), api("/api/patterns"), api("/api/trigger_eval")]);
  const st = S.meta.stats;
  $("#wschip").textContent = `${S.meta.source === "demo" ? "sample transcripts" : S.meta.source} · ${st.mined} mined${st.held_out ? ` + ${st.held_out} held out` : ""} · ${st.skills} skill${st.skills === 1 ? "" : "s"}`;
  S.mine = { min_support: S.meta.params.min_support, max_gap: S.meta.params.max_gap, min_len: S.meta.params.min_len };
  if (!S.skills.find((s) => s.name === S.sel)) S.sel = S.skills[0] ? S.skills[0].name : null;
  S.detail = null; S.selSession = null; S.sessionDetail = null;
  if (S.sel) S.detail = await api("/api/skill/" + encodeURIComponent(S.sel));
}
async function boot() {
  try { await loadAll(); } catch (e) { toast(e.message, true); }
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => { S.tab = b.dataset.tab; renderTab(); }));
  renderTab();
}
function renderTab() {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === S.tab));
  ({ skills: viewSkills, sessions: viewSessions, mining: viewMining, trigger: viewTrigger, import: viewImport, how: viewHow })[S.tab]();
}
const view = () => $("#view");
const tile = (v, l) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`;
const chips = (syms, on = null) => syms.map((s, i) => `${i ? '<span class="arrow">›</span>' : ""}<span class="chipsym${on && on.has(i) ? " on" : ""}" style="border-left:3px solid ${catColor(s)}">${esc(symLabel(s))}</span>`).join("");

// ------------------------------------------------------------------ SKILLS
function viewSkills() {
  const st = S.meta.stats, t = S.trig, rec = null;
  const acc = t.n ? pct(t.accuracy) : "n/a";
  const truth = S.meta.has_truth ? truthTile() : "";
  view().innerHTML = `
    <p class="lede">Skills mined from <b>${st.mined}</b> sessions (${fmt(st.actions)} tool calls). Each skill is a sequence of steps that recurred in order across sessions, with the parts that
      changed between runs turned into parameters. <b>Review them before using them:</b> they describe what the agent did, not what it should have done.</p>
    <div class="tiles">${tile(st.skills, "skills found")}${tile(pct(st.step_coverage), "of all steps are inside a skill")}${tile(`${st.sessions_with_skill} / ${st.mined}`, "sessions contain a skill")}
      ${tile(acc, t.n ? `trigger accuracy on ${t.n} held-out prompts` : "trigger accuracy (needs held-out sessions)")}${truth}</div>
    ${S.skills.length ? `<div class="split"><div class="skills" id="skl"></div><div class="panel" id="skd"></div></div>` :
      `<div class="panel"><b>No skills found.</b> Nothing repeated often enough (${S.meta.params.min_support}+ sessions with the same ${S.meta.params.min_len}+ distinct steps). Lower the minimum support in the Mining tab, or add more sessions.</div>`}`;
  if (!S.skills.length) return;
  $("#skl").innerHTML = S.skills.map((s, i) => {
    const pr = t.per_skill && t.per_skill[s.name];
    return `<div class="skill${s.name === S.sel ? " sel" : ""}" data-n="${esc(s.name)}" style="border-left-color:${PAL[i % PAL.length]}">
      <div class="nm">${esc(s.name)}</div>
      <div class="meta">${s.loose_support} of ${st.mined} sessions · ${s.steps.length} steps · ${s.params.length} parameter${s.params.length === 1 ? "" : "s"}${s.lint.length ? ` · <span class="no">${s.lint.length} lint issue(s)</span>` : ' · <span class="ok">lint ok</span>'}</div>
      <div style="margin-top:6px">${chips(s.pattern)}</div>
      ${pr && pr.n ? `<div class="meta">trigger on held-out prompts: precision ${pct(pr.precision)} · recall ${pct(pr.recall)} (${pr.tp}/${pr.n} found)</div>` : ""}</div>`;
  }).join("");
  $$(".skill", view()).forEach((el) => el.addEventListener("click", async () => { S.sel = el.dataset.n; S.sub = "SKILL.md"; S.detail = await api("/api/skill/" + encodeURIComponent(S.sel)); viewSkills(); }));
  renderSkillDetail();
}
function truthTile() {
  const r = S.meta.has_truth ? null : null;
  return `<div class="tile" id="truth"><div class="v">…</div><div class="l">against the planted procedures</div></div>`;
}
function renderSkillDetail() {
  const d = S.detail, el = $("#skd");
  if (!d || !el) return;
  const files = Object.keys(d.files);
  const tabs = [...files, "Parameters", "Runs"];
  let body = "";
  if (files.includes(S.sub)) body = `<pre style="max-height:520px">${esc(d.files[S.sub])}</pre>`;
  else if (S.sub === "Parameters") body = d.params.length ? `<table><tr><th>name</th><th>examples</th><th>where it comes from</th></tr>${d.params.map((p) =>
      `<tr><td class="mono">${esc(p.name)}</td><td class="mono">${p.examples.map(esc).join(", ")}</td><td>${p.from_request ? "the user's request" : "found only in the commands and files"}</td></tr>`).join("")}</table>
      <p class="muted small">A parameter is a part of a command or path that took different values in different runs and the same values wherever it recurs within a run.</p>` : `<p class="muted">No parameters: every run used the same commands.</p>`;
  else body = `<div class="scroll"><table><tr><th>session</th><th>request</th><th>match</th></tr>${d.runs.map((r) => `<tr class="click" data-s="${esc(r.session)}"><td class="mono">${esc(r.session)}</td><td>${esc(trunc(r.intent, 80))}</td><td>${r.strict ? '<span class="ok">all steps in order</span>' : '<span class="warn">one step missing</span>'}</td></tr>`).join("")}</table></div>`;
  el.innerHTML = `<h2>${esc(d.name)}</h2><p class="small muted">${esc(d.description)}</p>
    <div class="legend"><span>est. tool-call tokens replaced per run: <b>${d.metrics.avg_tokens_in_calls}</b></span><span>steps replaced: <b>${d.metrics.tool_calls_replaced}</b></span><span>cohesion: <b>${d.metrics.cohesion}</b></span></div>
    <div class="sub">${tabs.map((t) => `<button class="${t === S.sub ? "on" : ""}" data-sub="${esc(t)}">${esc(t)}</button>`).join("")}</div>${body}
    <div style="display:flex;gap:8px;margin-top:8px"><a href="/api/skill/${encodeURIComponent(d.name)}/zip"><button class="primary">Download ${esc(d.name)}.zip</button></a>
      <a href="/api/export.zip"><button>Download all skills</button></a><button id="cp">Copy SKILL.md</button></div>`;
  $$("[data-sub]", el).forEach((b) => b.addEventListener("click", () => { S.sub = b.dataset.sub; renderSkillDetail(); }));
  $$("tr[data-s]", el).forEach((r) => r.addEventListener("click", () => { S.tab = "sessions"; S.selSession = r.dataset.s; loadSession(r.dataset.s); }));
  $("#cp", el).addEventListener("click", () => navigator.clipboard.writeText(d.files["SKILL.md"]).then(() => toast("SKILL.md copied")));
  fillTruth();
}
async function fillTruth() {
  const el = $("#truth");
  if (!el || !S.meta.has_truth) return;
  const r = S.meta.truth || (S.meta.truth = await api("/api/recovery").catch(() => null));
  if (r) el.innerHTML = `<div class="v">${r.recovered.length}/${r.discoverable.length}</div><div class="l">planted procedures recovered · ${r.spurious} spurious · step F1 ${r.mean_step_f1}</div>`;
}

// ------------------------------------------------------------------ SESSIONS
function sessionStrip(s) {
  const m = s.match;
  const on = m ? new Set(m.positions) : new Set();
  return `<div class="strip">${s.sequence.map((sym, i) => `<div class="sc${m && !on.has(i) ? " dim" : m ? "" : " dim"}" title="${esc(sym)}" style="background:${catColor(sym)}">${m && on.has(i) ? `<i style="background:${PAL[m.color % PAL.length]}"></i>` : ""}</div>`).join("")}</div>`;
}
function viewSessions() {
  const rows = S.sessions.filter((s) => S.filter === "all" || (S.filter === "skill" && s.match) || (S.filter === "none" && !s.match));
  view().innerHTML = `
    <p class="lede">Every session as a strip of steps. A coloured underline marks the steps that belong to a mined skill (its colour matches the skill card). Faded strips are sessions no skill explains.</p>
    <div class="legend"><span><i style="background:#3987e5"></i>shell command</span><span><i style="background:#2fb344"></i>read</span><span><i style="background:#fab219"></i>edit / write</span><span><i style="background:#a78bfa"></i>search</span><span><i style="background:#ec6aa3"></i>agent / web / MCP</span>
      ${S.skills.map((s, i) => `<span><i style="background:${PAL[i % PAL.length]};height:3px;margin-top:6px"></i>${esc(s.name)}</span>`).join("")}</div>
    <div class="seg" style="margin-bottom:8px">${[["all", "all"], ["skill", "in a skill"], ["none", "not in a skill"]].map(([k, l]) => `<button data-f="${k}" class="${S.filter === k ? "on" : ""}">${l}</button>`).join("")}</div>
    <div class="split"><div class="panel scroll" style="max-height:640px;padding:0">${rows.map((s) => `<div class="row${s.id === S.selSession ? " sel" : ""}" data-id="${esc(s.id)}"><span class="mono">${esc(s.id)}</span>
      <span>${s.label ? `<span class="lab">${esc(s.label)}</span>` : ""}${s.held_out ? '<span class="held">held out</span>' : ""}</span><span class="it" title="${esc(s.intent)}">${esc(s.intent)}</span>${sessionStrip(s)}</div>`).join("") || '<div class="muted" style="padding:14px">no sessions</div>'}</div>
    <div class="panel detail" id="sd"><span class="muted">Click a session to see its tool calls.</span></div></div>`;
  $$("[data-f]").forEach((b) => b.addEventListener("click", () => { S.filter = b.dataset.f; viewSessions(); }));
  $$(".row").forEach((r) => r.addEventListener("click", () => loadSession(r.dataset.id)));
  if (S.selSession) renderSessionDetail();
}
async function loadSession(id) {
  S.selSession = id;
  try { S.sessionDetail = await api("/api/session/" + encodeURIComponent(id)); } catch (e) { toast(e.message, true); }
  if (S.tab !== "sessions") { S.tab = "sessions"; renderTab(); } else { $$(".row").forEach((r) => r.classList.toggle("sel", r.dataset.id === id)); renderSessionDetail(); }
}
function renderSessionDetail() {
  const d = S.sessionDetail, el = $("#sd");
  if (!d || !el) return;
  el.innerHTML = `<h2>${esc(d.id)} ${d.label ? `<span class="lab">${esc(d.label)}</span>` : ""}</h2><p>${esc(d.intent)}</p>
    <h3>What the miner sees (${d.sequence.length} steps after folding retries)</h3><div>${chips(d.sequence, d.match ? new Set(d.match.positions) : null)}</div>
    ${d.match ? `<p class="small ok">Covered by <b>${esc(d.match.skill)}</b> (steps with a lighter border).</p>` : '<p class="small muted">No mined skill explains this session.</p>'}
    <h3>Tool calls</h3><div class="scroll"><table>${d.actions.map((a, i) => `<tr><td class="num muted">${i + 1}</td><td><span class="chipsym" style="border-left:3px solid ${catColor(a.symbol)}">${esc(symLabel(a.symbol))}</span></td>
      <td class="mono small">${esc(trunc(a.text, 90))}</td><td>${a.ok ? "" : '<span class="no">failed</span>'}</td></tr>`).join("")}</table></div>`;
}

// ------------------------------------------------------------------ MINING
function slider(id, label, min, max, val, note) {
  return `<div class="fieldrow"><label for="${id}">${label}</label><input type="range" id="${id}" min="${min}" max="${max}" value="${val}"><b id="${id}v">${val}</b></div><div class="muted small" style="margin:-4px 0 6px 140px">${note}</div>`;
}
let mineTimer = null;
function viewMining() {
  const p = S.patterns, st = S.meta.stats;
  view().innerHTML = `
    <p class="lede">PrefixSpan over the sessions' step sequences. A pattern counts when its steps occur <b>in order</b> in enough sessions, allowing a few unrelated steps in between.
      Of all frequent patterns only the <b>closed</b> ones are kept (no longer pattern is supported by exactly the same sessions); then a small set of informative, non-overlapping ones becomes skills.</p>
    <div class="split2"><div class="panel"><h2>Parameters</h2>
      ${slider("ms", "min. sessions", 2, Math.max(15, S.mine.min_support), S.mine.min_support, "a procedure must appear in at least this many sessions")}
      ${slider("mg", "max. gap", 0, 5, S.mine.max_gap, "unrelated steps allowed between two steps of a procedure")}
      ${slider("ml", "min. steps", 2, 8, S.mine.min_len, "shortest procedure worth a skill")}
      <p class="small muted">${fmt(p.candidates)} frequent patterns → ${p.closed} closed → <b>${st.skills}</b> skills.</p></div>
    <div class="panel"><h2>How robust is it? (sample data)</h2><div id="sw" class="muted small">computing…</div></div></div>
    <div class="panel"><h2>Closed patterns</h2><div class="scroll" style="max-height:480px"><table><tr><th>#</th><th class="num">sessions</th><th class="num">steps</th><th class="num">score</th><th>pattern</th><th>decision</th></tr>
      ${p.patterns.slice(0, 60).map((q, i) => `<tr><td class="muted">${i + 1}</td><td class="num">${q.support}</td><td class="num">${q.symbols.length}</td><td class="num">${q.score}</td><td>${chips(q.symbols)}</td>
        <td>${q.reason === "selected" ? '<span class="pill full">skill</span>' : `<span class="muted small">${esc(q.reason)}</span>`}</td></tr>`).join("") || '<tr><td colspan="6" class="muted">no patterns at these settings</td></tr>'}</table></div></div>`;
  [["ms", "min_support"], ["mg", "max_gap"], ["ml", "min_len"]].forEach(([id, k]) => $("#" + id).addEventListener("input", (e) => {
    S.mine[k] = +e.target.value; $("#" + id + "v").textContent = e.target.value; clearTimeout(mineTimer);
    mineTimer = setTimeout(async () => { try { await post("/api/mine", S.mine); await loadAll(); viewMining(); } catch (er) { toast(er.message, true); } }, 350);
  }));
  drawSweeps();
}
async function drawSweeps() {
  const el = $("#sw");
  if (!el) return;
  const s = await api("/api/sweeps");
  if (!s.noise || !s.sessions) { el.textContent = "computing…"; setTimeout(() => S.tab === "mining" && drawSweeps(), 1500); return; }
  const mk = (sw, title, xl) => `<div class="chart"><div class="small muted">${title}</div>${lineChart(sw.values, [{ label: "planted procedures recovered", color: "#2fb344", ys: sw.recovered }, { label: "spurious skills (per set)", color: "#d03b3b", ys: sw.spurious.map((v) => Math.min(1, v / 6)), raw: sw.spurious }], xl)}</div>`;
  el.innerHTML = mk(s.sessions, "…as the number of sessions grows", "sessions") + mk(s.noise, "…as unrelated steps are inserted (fraction of steps)", "noise") +
    `<p class="small muted">Synthetic, ${s.noise.seeds} random sets per point. The red line is spurious skills per set, drawn as a fraction of 6.</p>`;
}
function lineChart(xs, series, xlabel) {
  const W = 420, H = 150, L = 34, R = 10, T = 8, B = 26;
  const x = (i) => L + (i / Math.max(xs.length - 1, 1)) * (W - L - R), y = (v) => T + (1 - v) * (H - T - B);
  const grid = [0, 0.5, 1].map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#2e2e2b"/><text x="${L - 4}" y="${y(v) + 3}" fill="#8f8e86" font-size="9" text-anchor="end">${Math.round(v * 100)}%</text>`).join("");
  const xt = xs.map((v, i) => `<text x="${x(i)}" y="${H - 8}" fill="#8f8e86" font-size="9" text-anchor="middle">${v}</text>`).join("");
  const lines = series.map((s) => {
    const pts = s.ys.map((v, i) => (v == null ? null : [x(i), y(v)])).filter(Boolean);
    return `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${pts.map((p) => p.join(",")).join(" ")}"/>` + pts.map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="2.6" fill="${s.color}"><title>${esc(s.label)}: ${s.raw ? s.raw[i] : pct(s.ys[i])}</title></circle>`).join("");
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" style="max-width:420px">${grid}${xt}${lines}</svg>`;
}

// ------------------------------------------------------------------ TRIGGER LAB
function viewTrigger() {
  const t = S.trig, names = S.skills.map((s) => s.name);
  const examples = (t.rows || []).filter((_, i) => i % 7 === 0).slice(0, 6).map((r) => r.prompt);
  view().innerHTML = `
    <p class="lede">When a user asks for something, does the <b>right</b> skill get picked, and none when none applies? The offline chooser scores how much of the request's informative vocabulary a skill's description covers;
      it picks the best skill if it clears a threshold (${t.threshold ?? "–"}, set from the training requests only) and a margin. Type a request to see the scores.</p>
    <div class="panel"><div style="display:flex;gap:8px"><input type="text" id="tp" style="flex:1" placeholder="e.g. Please roll payments out to staging" value="${esc(S.lab ? S.lab.prompt : "")}"><button class="primary" id="tgo">Check</button></div>
      <div style="margin-top:6px">${examples.map((e) => `<button class="sm ghost" data-ex="${esc(e)}">${esc(trunc(e, 44))}</button>`).join(" ")}</div><div id="tres"></div></div>
    <div class="panel"><h2>Held-out evaluation</h2><p class="small muted">${esc(t.source || "")}${t.unmined ? ` · ${t.unmined} prompts belong to a procedure that was not mined (always counted as misses)` : ""}</p>
      ${t.n ? evalBlock(t, names) : '<p class="muted">No held-out prompts. Import 8+ sessions to get a hold-out split.</p>'}</div>
    <div class="panel"><h2>Same test with a real model</h2>${claudeBlock()}</div>`;
  $("#tgo").addEventListener("click", runTrigger);
  $("#tp").addEventListener("keydown", (e) => e.key === "Enter" && runTrigger());
  $$("[data-ex]").forEach((b) => b.addEventListener("click", () => { $("#tp").value = b.dataset.ex; runTrigger(); }));
  if (S.lab) renderLab();
  const cb = $("#cgo");
  if (cb) cb.addEventListener("click", runClaude);
}
async function runTrigger() {
  const p = $("#tp").value.trim();
  if (!p) return;
  try { S.lab = await post("/api/trigger", { prompt: p }); renderLab(); } catch (e) { toast(e.message, true); }
}
function renderLab() {
  const d = S.lab, el = $("#tres");
  if (!el) return;
  const rows = Object.entries(d.scores).sort((a, b) => b[1] - a[1]);
  el.innerHTML = `<h3 style="margin-top:12px">${d.chosen ? `→ triggers <span class="ok">${esc(d.chosen)}</span>` : "→ triggers <span class='warn'>no skill</span>"}</h3><p class="small muted">${esc(d.reason)}</p>
    ${rows.map(([n, v]) => `<div class="srow"><span>${esc(n)}</span><div class="bar2"><i style="width:${Math.min(100, v * 100)}%;background:${n === d.chosen ? "#2fb344" : "#3987e5"}"></i><span class="thr" style="left:${d.threshold * 100}%"></span></div><span class="num">${v.toFixed(2)}</span></div>`).join("")}
    <p class="small muted">The yellow line is the threshold.</p>`;
}
function evalBlock(t, names) {
  const labels = [...names, "none"];
  const cols = `150px repeat(${labels.length}, minmax(52px, 1fr))`;
  const max = Math.max(1, ...labels.flatMap((a) => labels.map((b) => (t.confusion[a] || {})[b] || 0)));
  const heat = `<div class="heat" style="grid-template-columns:${cols}"><div class="h">true ↓ / chosen →</div>${labels.map((l) => `<div class="h">${esc(trunc(l, 14))}</div>`).join("")}
    ${labels.map((a) => `<div class="h" style="text-align:left">${esc(a)}</div>${labels.map((b) => { const v = (t.confusion[a] || {})[b] || 0; return `<div style="background:${v ? (a === b ? `rgba(47,179,68,${0.15 + 0.6 * v / max})` : `rgba(208,59,59,${0.15 + 0.6 * v / max})`) : "var(--surface-2)"}">${v || ""}</div>`; }).join("")}`).join("")}</div>`;
  return `<div class="tiles">${tile(pct(t.accuracy), `accuracy over ${t.n} prompts`)}${tile(`${t.no_skill_correct}/${t.no_skill_total}`, "no-skill prompts left alone")}</div>
    <table><tr><th>skill</th><th class="num">found</th><th class="num">missed</th><th class="num">false triggers</th><th class="num">precision</th><th class="num">recall</th></tr>
    ${names.map((n) => { const p = t.per_skill[n]; return `<tr><td>${esc(n)}</td><td class="num">${p.tp}/${p.n}</td><td class="num">${p.fn}</td><td class="num">${p.fp}</td><td class="num">${pct(p.precision)}</td><td class="num">${pct(p.recall)}</td></tr>`; }).join("")}</table>
    <h3 style="margin-top:12px">Confusion matrix</h3>${heat}
    <h3 style="margin-top:12px">Misses (${t.misses.length})</h3><div class="scroll" style="max-height:260px"><table>${t.misses.map((m) => `<tr><td>${esc(m.prompt)}</td><td class="muted small">${m.kind ? esc(m.kind) : ""}</td><td class="small">should be <b>${esc(m.label)}</b></td><td class="small">got <b>${esc(m.chosen)}</b></td></tr>`).join("")}</table></div>`;
}
function claudeBlock() {
  if (!S.meta.claude.length) return `<p class="muted">Not available: no <code>ANTHROPIC_API_KEY</code> is set. With a key, this asks a real model to choose a skill for the same held-out prompts (one billed call per prompt) so you can compare it with the offline chooser. Nothing here has been run against a real model.</p>`;
  const c = S.claude;
  return `<div style="display:flex;gap:8px;align-items:center"><select id="cm">${S.meta.claude.map((m) => `<option>${esc(m.name)}</option>`).join("")}</select>
    <label class="small">prompts <input type="number" id="cn" value="30" min="1" max="80" style="width:64px"></label><button class="primary" id="cgo">Run (billed)</button></div>
    ${c ? `<p>${esc(c.chooser)}: accuracy <b>${pct(c.accuracy)}</b> on ${c.n} prompts</p>` : ""}`;
}
async function runClaude() {
  try { toast("Asking the model… (billed)"); S.claude = await post("/api/eval_claude", { model: $("#cm").value, n: +$("#cn").value }); viewTrigger(); } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ IMPORT
function viewImport() {
  view().innerHTML = `
    <p class="lede">Point Skillsmith at your own agent logs. It reads <b>Claude Code</b> session files (<span class="mono">~/.claude/projects/**/*.jsonl</span>) or the native format below. Every user request starts an <i>episode</i>; the tool calls that follow are its steps.
      Files are read locally and nothing is uploaded. Imported data is split 75 / 25: skills are mined from the 75, and the 25 are used for the trigger test.</p>
    <div class="split2"><div class="panel"><h2>From a file or folder on this machine</h2><div class="form"><label>Path<input type="text" id="ip" placeholder="C:\\Users\\you\\.claude\\projects"></label>
        <div><button class="primary" id="ipgo">Mine this folder</button></div></div>
      <h2 style="margin-top:16px">Or paste JSONL</h2><textarea id="it" placeholder='{"session":"s1","type":"user","text":"Deploy payments to staging"}
{"session":"s1","type":"tool_use","id":"t1","name":"Bash","input":{"command":"pytest -q"}}
{"session":"s1","type":"tool_result","id":"t1","ok":true,"output":"12 passed"}'></textarea>
      <div style="margin-top:8px;display:flex;gap:8px"><button class="primary" id="itgo">Mine pasted text</button><button id="rst">Back to the sample transcripts</button></div></div>
    <div class="panel prose"><h3>Native format</h3><p>One JSON object per line. <span class="mono">session</span> groups lines; types are <span class="mono">user</span> (<span class="mono">text</span>), <span class="mono">tool_use</span> (<span class="mono">id, name, input</span>),
      <span class="mono">tool_result</span> (<span class="mono">id, ok, output</span>) and optionally <span class="mono">meta</span> (<span class="mono">label</span>, used only to score the miner, never by it).</p>
      <h3>What to expect on real logs</h3><p>Real sessions are messier than the samples. With few sessions, or sessions about many different projects, the repeated patterns tend to be generic motifs
      (<i>grep, sed, grep</i>) rather than skills worth shipping. Skillsmith ignores two-command loops and shell plumbing, but a human still decides which of its drafts are skills. More sessions of the same kind of work give better drafts.</p></div></div>`;
  const go = async (body) => { try { toast("Mining…"); await post("/api/import", body); await loadAll(); S.tab = "skills"; renderTab(); toast(`${S.skills.length} skill${S.skills.length === 1 ? "" : "s"} found`); } catch (e) { toast(e.message, true); } };
  $("#ipgo").addEventListener("click", () => go({ path: $("#ip").value.trim() }));
  $("#itgo").addEventListener("click", () => go({ text: $("#it").value }));
  $("#rst").addEventListener("click", async () => { try { await post("/api/reset"); await loadAll(); S.tab = "skills"; renderTab(); } catch (e) { toast(e.message, true); } });
}

// ------------------------------------------------------------------ HOW
function viewHow() {
  view().innerHTML = `<div class="prose panel">
    <h3>1. Read the logs</h3><p>Each tool call becomes an abstract <b>action</b>: <span class="mono">Bash: git commit -m "x"</span> → <span class="mono">bash:git commit</span>, <span class="mono">Read src/app.py</span> → <span class="mono">read:source</span>, tests → <span class="mono">read:test</span>.
      Retries fold into one step (a failed call followed by the same call counts once), and shell plumbing (heredocs, <span class="mono">echo</span>, loops) is dropped. The literal arguments are kept aside.</p>
    <h3>2. Mine the sequences</h3><p><b>PrefixSpan</b> with a gap limit finds every ordered sequence of actions that appears in at least <i>k</i> sessions, tolerating a few unrelated steps between two of its steps. Support is counted in sessions, not occurrences,
      and only <b>closed</b> patterns are kept. A pattern is scored by <i>support × information × cohesion</i>: information is the summed rarity of its steps (so “read a file, edit a file” scores low and “docker push, kubectl rollout” high), cohesion is how tightly the steps sit together.
      The best patterns are picked greedily; one that lies inside a chosen pattern, or is the same procedure seen through other sessions, is dropped, and so is a loop over fewer than three distinct steps.</p>
    <h3>3. Write the skill</h3><p>For each step the literal commands and paths of the runs are compared: the parts that differ become <b>parameters</b>, and parts that vary together share one name (<span class="mono">service</span> in the test path, the image name and the health URL).
      Runs that miss one step show which steps are <b>optional</b>. The name and description come from the terms that are frequent in the runs' requests and rare elsewhere. The output is a <span class="mono">SKILL.md</span> with frontmatter, a <span class="mono">scripts/steps.sh</span>, and a <span class="mono">tests/triggers.json</span>, linted against the Agent Skills format.</p>
    <h3>4. Test the trigger</h3><p>A skill is only useful if it is picked at the right time. The harness asks, for prompts that were <b>not</b> used to build the skills: is the right skill chosen, and no skill when none applies? The offline chooser is a deliberately plain lexical stand-in
      for a model reading descriptions (it needs no key); the same harness can ask a real model.</p>
    <h3>Honest limits</h3><ul><li>The sample transcripts are generated, with the procedures planted by the same author who wrote the miner. They test the machinery, not how often real agents repeat themselves.</li>
      <li>Skills describe what the agent <i>did</i>. A repeated mistake would be mined just as happily as a good habit.</li>
      <li>The offline trigger chooser cannot understand synonyms (“roll out” vs “deploy”). A model will do better; run the real-model check if you have a key.</li></ul></div>`;
}

boot();
