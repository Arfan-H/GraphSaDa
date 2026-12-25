/* GraphSaDa - antarmuka prototipe. Semua teks dari data di-escape sebelum masuk HTML. */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const md = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const KINDS = ["peneliti", "publikasi", "topik_oa", "topik", "metode", "dataset", "objek"];
const KIND_LABEL = { peneliti: "Peneliti", publikasi: "Publikasi", topik_oa: "Topik OpenAlex", topik: "Topik",
  metode: "Metode", dataset: "Dataset", objek: "Objek" };
let META = null;
let current = null;            // peneliti yang sedang dibuka
let net = null, nodes = null, edges = null;

async function api(path, opts = {}) {
  // Pratinjau statis (tools/export_preview.py) memasang mesin rekomendasi di browser sebagai STATIC_API.
  if (window.STATIC_API) return window.STATIC_API(path, opts);
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* biarkan */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}
function showError(e) {
  const box = $("#error");
  box.textContent = e ? `Terjadi kesalahan: ${e.message || e}` : "";
  box.classList.toggle("hidden", !e);
}
async function guarded(fn) {
  showError(null);
  try { await fn(); } catch (e) { showError(e); }
}

/* ------------------------------------------------------------------ graph */
function initGraph() {
  nodes = new vis.DataSet();
  edges = new vis.DataSet();
  net = new vis.Network($("#graph"), { nodes, edges }, {
    autoResize: true,
    layout: { randomSeed: 7 },
    // fisika hanya dipakai sebentar untuk menghitung tata letak (settle), setelah itu dimatikan
    // supaya graph diam dan mudah dibaca
    physics: { enabled: false, solver: "barnesHut",
      barnesHut: { gravitationalConstant: -16000, springLength: 200, avoidOverlap: 1 },
      stabilization: { enabled: true, iterations: 300, updateInterval: 50, fit: false } },
    interaction: { hover: true, tooltipDelay: 120, navigationButtons: false, keyboard: true, zoomSpeed: 0.6 },
    nodes: { font: { color: css("--text"), size: 13, face: "system-ui" }, borderWidth: 1 },
    edges: { color: { color: css("--edge"), highlight: css("--accent") }, width: 1,
      font: { size: 9, color: css("--muted"), strokeWidth: 0, align: "middle" },
      arrows: { to: { enabled: true, scaleFactor: 0.35 } }, smooth: { type: "continuous" } },
  });
  net.on("click", (p) => {
    if (!p.nodes.length) return;
    guarded(async () => { await expand(p.nodes[0]); await showNodeInfo(p.nodes[0]); });
  });
  net.on("doubleClick", (p) => {
    if (!p.nodes.length) return;
    const n = nodes.get(p.nodes[0]);
    if (n && n.kind === "peneliti") { switchTab("cari"); guarded(() => openResearcher(n.id)); }
  });
  drawLegend();
  $("#graph-reset").addEventListener("click", () => { nodes.clear(); edges.clear(); setGraphTitle("Graph"); });
  $("#graph-fit").addEventListener("click", () => net.fit({ animation: { duration: 300 } }));
  // tema bisa diganti penampil (atribut data-theme): warnai ulang graph & legenda
  new MutationObserver(() => {
    net.setOptions({ nodes: { font: { color: css("--text") } },
      edges: { color: { color: css("--edge"), highlight: css("--accent") }, font: { color: css("--muted") } } });
    nodes.update(nodes.get().map((v) => styleNode(v.raw)));
    drawLegend();
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}
function drawLegend() {
  $("#legend").innerHTML = KINDS.map((k) =>
    `<span><i style="background:${css("--" + k)}"></i>${esc(KIND_LABEL[k])}</span>`).join("");
}
function styleNode(n) {
  const color = css("--" + n.kind) || css("--muted");
  const base = { id: n.id, kind: n.kind, raw: n,
    title: n.kind === "publikasi" ? `${n.label} (${n.year ?? "-"})` : n.label };
  const short = (s, m) => (s.length > m ? s.slice(0, m - 1) + "…" : s);
  if (n.kind === "peneliti") {
    const query = n.role === "query", cand = n.role === "kandidat";
    return { ...base, label: short(n.label, 28), shape: "dot", size: query || cand ? 22 : 14,
      color: { background: color, border: query ? css("--text") : color },
      borderWidth: query ? 3 : 1, font: { size: query || cand ? 16 : 14 } };
  }
  if (n.kind === "publikasi") {
    return { ...base, label: short(n.label, 30) + (n.year ? `\n(${n.year})` : ""), shape: "box",
      color: { background: css("--panel"), border: color }, font: { size: 13, color: css("--text") },
      margin: 6, widthConstraint: { maximum: 170 } };
  }
  return { ...base, label: short(n.label, 30), shape: "ellipse",
    color: { background: color, border: color }, font: { color: "#ffffff", size: 14 } };
}
// replace: graph baru (tata letak dihitung dari awal lalu dipaskan ke layar).
// anchor: id node yang diklik; node lama dipaku di tempatnya dan node baru muncul melingkarinya.
function addGraph(g, { replace = false, anchor = null } = {}) {
  if (replace) { nodes.clear(); edges.clear(); }
  const fresh = g.nodes.filter((n, i, all) => !nodes.get(n.id) && all.findIndex((m) => m.id === n.id) === i);
  const at = anchor && nodes.get(anchor) ? net.getPositions([anchor])[anchor] : null;
  if (fresh.length && !replace) nodes.update(nodes.getIds().map((id) => ({ id, fixed: true })));
  fresh.forEach((n, i) => {
    const node = styleNode(n);
    if (at) {
      const a = (2 * Math.PI * i) / fresh.length;
      node.x = at.x + 180 * Math.cos(a);
      node.y = at.y + 180 * Math.sin(a);
    }
    nodes.add(node);
  });
  g.edges.forEach((e) => {
    const id = `${e.from}|${e.to}|${e.label}`;
    if (!edges.get(id) && nodes.get(e.from) && nodes.get(e.to)) {
      edges.add({ id, from: e.from, to: e.to, title: (e.label || "").toLowerCase().replace(/_/g, " ") });
    }
  });
  if (fresh.length) settle(replace, replace ? null : new Set(fresh.map((n) => n.id)));
}
function settle(fit, movable) {
  // hitung tata letak di belakang layar (tanpa animasi), lalu matikan fisika: graph berhenti bergerak
  net.setOptions({ physics: { enabled: true } });
  net.once("stabilizationIterationsDone", () => {
    net.setOptions({ physics: { enabled: false } });
    // ukuran kotak (termasuk label) baru akurat setelah node digambar sekali
    net.once("afterDrawing", () => {
      removeOverlaps(movable);
      const pinned = nodes.get({ filter: (n) => n.fixed });
      if (pinned.length) nodes.update(pinned.map((n) => ({ id: n.id, fixed: false })));
      if (fit) fitReadable();
    });
    net.redraw();
  });
  net.stabilize(300);
}
function removeOverlaps(movable, pad = 8) {
  // geser node yang kotaknya (termasuk label) masih bertumpuk; hanya node di `movable` yang boleh
  // digeser (null = semua), sehingga saat ekspansi node lama tetap di tempatnya
  const ids = nodes.getIds();
  const can = ids.map((id) => !movable || movable.has(id));
  const start = net.getPositions(ids);
  const P = ids.map((id) => ({ x: start[id].x, y: start[id].y }));
  const off = ids.map((id, k) => {
    const b = net.getBoundingBox(id);
    return [b.left - P[k].x, b.right - P[k].x, b.top - P[k].y, b.bottom - P[k].y];
  });
  for (let iter = 0; iter < 120; iter++) {
    let moved = false;
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        if (!can[i] && !can[j]) continue;
        const ox = Math.min(P[i].x + off[i][1], P[j].x + off[j][1]) - Math.max(P[i].x + off[i][0], P[j].x + off[j][0]) + pad;
        const oy = Math.min(P[i].y + off[i][3], P[j].y + off[j][3]) - Math.max(P[i].y + off[i][2], P[j].y + off[j][2]) + pad;
        if (ox <= 0 || oy <= 0) continue;
        const horiz = ox < oy;
        const sign = horiz ? (P[i].x <= P[j].x ? -1 : 1) : (P[i].y <= P[j].y ? -1 : 1);
        const need = horiz ? ox : oy;
        const di = can[i] && can[j] ? need / 2 : (can[i] ? need : 0);
        const dj = can[i] && can[j] ? need / 2 : (can[j] ? need : 0);
        if (horiz) { P[i].x += sign * di; P[j].x -= sign * dj; } else { P[i].y += sign * di; P[j].y -= sign * dj; }
        moved = true;
      }
    }
    if (!moved) break;
  }
  ids.forEach((id, k) => { if (can[k]) net.moveNode(id, P[k].x, P[k].y); });
}
function fitReadable() {
  // pas ke layar, tapi jangan zoom keluar sampai teks tak terbaca (lihat semuanya: tombol "Pas layar")
  net.fit({ animation: false });
  if (net.getScale() < 0.7) net.moveTo({ scale: 0.7, animation: false });
}
async function expand(id) {
  const g = await api(`/api/neighbors?node=${encodeURIComponent(id)}&limit=12`);
  addGraph(g, { anchor: id });
}
async function showResearcherGraph(p) {
  // node pusat harus ada lebih dulu, kalau tidak garis ke tetangganya ikut terbuang
  const nb = await api(`/api/neighbors?node=${encodeURIComponent(p.author_id)}&limit=10`);
  addGraph({ nodes: [{ id: p.author_id, label: p.name, kind: "peneliti", role: "query" }, ...nb.nodes],
    edges: nb.edges }, { replace: true });
  setGraphTitle(`Sekitar ${p.name}`);
}
function setGraphTitle(t) { $("#graph-title").textContent = t; }

/* ------------------------------------------------------------------ meta */
async function loadMeta() {
  META = await api("/api/meta");
  const s = META.stats;
  const nEnt = Object.values(s.entitas).reduce((a, b) => a + b, 0);
  $("#stats").innerHTML = `<b>${s.peneliti.toLocaleString("id")}</b> peneliti · <b>${s.publikasi.toLocaleString("id")}</b> publikasi · ` +
    `<b>${nEnt.toLocaleString("id")}</b> entitas · tahun acuan <b>${META.params.ref_year}</b>` +
    (META.params.half_life ? ` · half-life <b>${META.params.half_life}</b> th` : " · tanpa bobot waktu");
  $("#method").innerHTML = META.methods.map((m) =>
    `<option value="${esc(m.id)}"${m.id === "hibrida" ? " selected" : ""}>${esc(m.label)}</option>`).join("");
  document.querySelectorAll(".inst-select").forEach((sel) => {
    sel.innerHTML = `<option value="">semua institusi</option>` + META.institutions.map((i) =>
      `<option value="${esc(i.id)}">${esc(i.name)} (${i.n_authors})</option>`).join("");
  });
}

/* ------------------------------------------------------------------ cari & profil */
function chipsHTML(groups, limit = 6) {
  return Object.entries(groups).map(([t, items]) => `
    <div class="chip-group"><span class="t">${esc(META.type_labels[t] || t)}</span>
      <div class="chips">${items.slice(0, limit).map((e) =>
        `<span class="chip" style="--c:${css("--" + t)}" title="bobot ${esc(e.weight ?? "")}">${esc(e.name)}</span>`).join("")}</div>
    </div>`).join("");
}
async function search(q) {
  const res = await api(`/api/search?q=${encodeURIComponent(q)}&limit=15`);
  const ul = $("#search-results");
  ul.innerHTML = res.length ? "" : `<li class="muted">Tidak ada peneliti dengan nama itu.</li>`;
  res.forEach((r) => {
    const li = document.createElement("li");
    li.innerHTML = `<button class="link">${esc(r.name)}</button>
      <span class="muted">${esc(r.institution || "-")} · ${r.n_works} karya</span>`;
    li.querySelector("button").addEventListener("click", () => guarded(() => openResearcher(r.author_id)));
    ul.appendChild(li);
  });
}
async function openResearcher(id) {
  const p = await api(`/api/researcher?id=${encodeURIComponent(id)}`);
  current = p;
  $("#search-results").innerHTML = "";
  const years = p.timeline.map((t) => t.year);
  const maxN = Math.max(1, ...p.timeline.map((t) => t.n));
  const span = years.length ? Array.from({ length: years[years.length - 1] - years[0] + 1 }, (_, i) => years[0] + i) : [];
  const byYear = Object.fromEntries(p.timeline.map((t) => [t.year, t.n]));
  $("#profile").innerHTML = `
    <article class="profile">
      <h2>${esc(p.name)}</h2>
      <div class="kv"><span>${esc(p.institutions.join(", ") || "institusi tidak diketahui")}</span>
        <span>${p.n_works} karya</span><span>terakhir ${p.last_year ?? "-"}</span></div>
      ${span.length ? `<div class="timeline" aria-label="Jumlah karya per tahun">${span.map((y) =>
        `<div style="height:${(100 * (byYear[y] || 0)) / maxN}%" title="${y}: ${byYear[y] || 0} karya"></div>`).join("")}</div>
        <div class="timeline-years"><span>${span[0]}</span><span>${span[span.length - 1]}</span></div>` : ""}
      ${chipsHTML(p.top_entities)}
      <h3 class="muted" style="margin-top:.6rem">Karya terbaru</h3>
      <ol class="works">${p.recent_works.slice(0, 5).map((w) =>
        `<li>${esc(w.title)} <span class="meta">(${w.year ?? "-"}${w.venue ? ", " + esc(w.venue) : ""})</span></li>`).join("")}</ol>
    </article>`;
  $("#rec-panel").classList.remove("hidden");
  await showResearcherGraph(p);
  await loadRecs();
}
function recCard(r, i, onPath) {
  const div = document.createElement("article");
  div.className = "card";
  const pct = Math.max(0, Math.min(100, (r._rel ?? 1) * 100));
  div.innerHTML = `
    <div class="card-head"><span class="rank">${i + 1}.</span>
      <button class="link name">${esc(r.name)}</button>
      <span class="score" title="skor ${r.score}"><span class="bar"><div style="width:${pct}%"></div></span>${Number(r.score).toFixed(3)}</span></div>
    <div class="kv"><span>${esc(r.institution || "-")}</span><span>${r.n_works} karya</span><span>terakhir ${r.last_year ?? "-"}</span></div>
    <ul class="why">${(r.explanation || []).map((s) => `<li>${md(s)}</li>`).join("")}</ul>
    <div class="card-actions">${onPath ? `<button class="link path">Lihat jalur bukti di graph</button>` : ""}</div>`;
  div.querySelector(".name").addEventListener("click", () => guarded(() => openResearcher(r.author_id)));
  if (onPath) div.querySelector(".path").addEventListener("click", () => guarded(() => onPath(r)));
  return div;
}
function relScores(list) {
  const finite = list.map((r) => r.score).filter(Number.isFinite);
  const hi = Math.max(...finite), lo = Math.min(0, ...finite);
  list.forEach((r) => { r._rel = hi > lo ? (r.score - lo) / (hi - lo) : 1; });
  return list;
}
async function loadRecs() {
  if (!current) return;
  const params = new URLSearchParams({ id: current.author_id, k: 10, method: $("#method").value,
    min_works: $("#min-works").value, include_coauthors: $("#include-co").checked });
  if ($("#inst-filter").value) params.set("institution", $("#inst-filter").value);
  const recs = relScores(await api(`/api/recommend?${params}`));
  const box = $("#recs");
  box.innerHTML = recs.length ? "" : `<p class="muted">Tidak ada kandidat dengan filter ini.</p>`;
  recs.forEach((r, i) => box.appendChild(recCard(r, i, showPath)));
}
async function showPath(r) {
  const e = await api(`/api/explain?a=${encodeURIComponent(current.author_id)}&b=${encodeURIComponent(r.author_id)}`);
  addGraph(e.graph, { replace: true });
  setGraphTitle(`Jalur bukti: ${current.name} ↔ ${r.name}`);
}

/* ------------------------------------------------------------------ dari topik */
async function topicQuery(text) {
  const body = { text, k: 10, institution: $("#topic-inst").value || null, min_works: Number($("#topic-min").value) };
  const res = await api("/api/query", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) });
  const matched = Object.entries(res.matched);
  $("#topic-matched").innerHTML = matched.length
    ? `<p class="muted">Entitas dikenali dari teks:</p>${chipsHTML(Object.fromEntries(matched.map(([t, xs]) =>
        [t, xs.map((n) => ({ name: n }))])), 10)}`
    : `<p class="muted">Tidak ada entitas di graph yang cocok persis; hasil memakai kemiripan kata.</p>`;
  const box = $("#topic-results");
  box.innerHTML = `<h2>Peneliti yang relevan</h2>`;
  relScores(res.results).forEach((r, i) => box.appendChild(recCard(r, i, null)));
  const ol = $("#topic-works");
  ol.innerHTML = res.similar_works.map((w) => `<li>${esc(w.title)}
    <div class="meta">${w.year ?? "-"} · ${esc(w.authors.slice(0, 3).join(", "))}${w.doi ? ` · doi:${esc(w.doi)}` : ""}</div></li>`).join("");
  $("#topic-works-wrap").classList.toggle("hidden", !res.similar_works.length);
  // graph: entitas yang dikenali -> peneliti teratas yang meminatinya
  const g = { nodes: [], edges: [] };
  Object.entries(res.matched_ids).forEach(([t, xs]) => xs.forEach((e) => g.nodes.push({ id: e.id, label: e.name, kind: t })));
  res.results.slice(0, 8).forEach((r) => {
    g.nodes.push({ id: r.author_id, label: r.name, kind: "peneliti" });
    (r.matched_entities || []).forEach((eid) => g.edges.push({ from: r.author_id, to: eid, label: "MEMINATI" }));
  });
  addGraph(g, { replace: true });
  setGraphTitle("Peneliti untuk topik ini");
}

/* ------------------------------------------------------------------ jelajah */
async function showNodeInfo(id) {
  const n = nodes.get(id);
  const box = $("#node-info");
  if (!n) return;
  if (n.kind === "publikasi") {
    const w = await api(`/api/work?id=${encodeURIComponent(id)}`);
    box.innerHTML = `<div class="node-card"><h3>${esc(w.title)}</h3>
      <div class="kv"><span>${w.year ?? "-"}</span><span>${esc(w.venue || "")}</span>
      ${w.doi ? `<a href="https://doi.org/${encodeURIComponent(w.doi)}" target="_blank" rel="noopener">doi:${esc(w.doi)}</a>` : ""}</div>
      <p class="muted">${esc(w.authors.map((a) => a.name).join(", "))}</p>
      ${chipsHTML(Object.fromEntries(Object.entries(w.entities).map(([t, xs]) => [t, xs])), 8)}
      <p>${esc(w.abstract)}</p></div>`;
  } else if (n.kind === "peneliti") {
    box.innerHTML = `<div class="node-card"><h3>${esc(n.title)}</h3>
      <button class="primary" id="open-prof">Buka profil &amp; rekomendasi</button></div>`;
    $("#open-prof").addEventListener("click", () => { switchTab("cari"); guarded(() => openResearcher(id)); });
  } else {
    box.innerHTML = `<div class="node-card"><span class="chip" style="--c:${css("--" + n.kind)}">${esc(KIND_LABEL[n.kind] || n.kind)}</span>
      <h3>${esc(n.title)}</h3><p class="muted">Node peneliti di sekitarnya adalah yang paling berminat pada entitas ini
      (bobot MEMINATI, berbobot waktu).</p></div>`;
  }
}

/* ------------------------------------------------------------------ tab & event */
function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.tab === name;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", on);
  });
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("hidden", p.id !== `pane-${name}`));
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  switchTab(t.dataset.tab);
  if (t.dataset.tab === "jelajah" && current && !nodes.length) guarded(() => showResearcherGraph(current));
}));
$("#search-form").addEventListener("submit", (e) => { e.preventDefault(); guarded(() => search($("#q").value.trim())); });
$("#rec-form").addEventListener("change", () => guarded(loadRecs));
$("#topic-form").addEventListener("submit", (e) => { e.preventDefault(); guarded(() => topicQuery($("#topic-text").value.trim())); });

initGraph();
guarded(loadMeta);
