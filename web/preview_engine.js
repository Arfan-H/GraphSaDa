/*
 * preview_engine.js - Mesin rekomendasi GraphSaDa versi JavaScript untuk pratinjau statis.
 *
 * Port langsung dari kgrec.py: skor konten (meta-path), sosial (Adamic-Adar), teks (TF-IDF),
 * FastRP, hibrida, penjelasan jalur, query teks, publikasi serupa, profil, dan tetangga graph.
 * Data (matriks yang sudah dihitung Python) dibuat oleh tools/export_preview.py. Urutan hasil seri
 * memakai aturan yang sama dengan kgrec.py (skor turun, seri -> indeks naik), sehingga keluarannya
 * sama dengan server; tests/test_preview.py memeriksanya.
 *
 * Di browser, file ini memasang window.STATIC_API yang dipakai app.js menggantikan fetch ke server.
 */
"use strict";
(function (root) {
  let D = null;          // data mentah
  let X = null;          // turunan: indeks balik & peta

  const REL = { topik_oa: "MEMBAHAS", topik: "MEMBAHAS", metode: "MENGGUNAKAN_METODE",
    dataset: "MENGGUNAKAN_DATASET", objek: "MENELITI_OBJEK" };

  /* ------------------------------------------------------------ utilitas */
  function normText(s) {
    let t = String(s || "").normalize("NFKD").replace(/[^\x00-\x7F]/g, "").toLowerCase();
    t = t.replace(/[^a-z0-9+#.]+/g, " ").replace(/\s+/g, " ").trim();
    return ` ${t} `;
  }
  const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;

  function minmax(s, mask) {
    const out = new Float64Array(s.length);
    let lo = Infinity, hi = -Infinity, any = false;
    for (let i = 0; i < s.length; i++) {
      if (!mask[i]) continue;
      any = true;
      if (s[i] < lo) lo = s[i];
      if (s[i] > hi) hi = s[i];
    }
    if (!any || hi - lo < 1e-12) return out;
    for (let i = 0; i < s.length; i++) if (mask[i]) out[i] = (s[i] - lo) / (hi - lo);
    return out;
  }

  // kunci pengurutan sama dengan kgrec.rank_key: dibulatkan 6 desimal
  const rankKey = (v) => Math.round(v * 1e6) / 1e6;

  function topK(s, k) {
    const idx = [], key = new Float64Array(s.length);
    for (let i = 0; i < s.length; i++) if (Number.isFinite(s[i])) { idx.push(i); key[i] = rankKey(s[i]); }
    idx.sort((x, y) => (key[y] - key[x]) || (x - y));
    return idx.slice(0, k);
  }

  // urutkan pasangan [indeks, nilai] menurut nilai turun, seri -> indeks naik
  function rankPairs(idx, val) {
    const order = idx.map((_, j) => j);
    order.sort((p, q) => (rankKey(val[q]) - rankKey(val[p])) || (idx[p] - idx[q]));
    return order;
  }

  // urut stabil menurut tahun turun (tahun kosong dianggap 0), seperti sorted(..., key=-year)
  function byYearDesc(works) {
    return works.map((w, j) => [w, j])
      .sort((p, q) => ((D.works.year[q[0]] || 0) - (D.works.year[p[0]] || 0)) || (p[1] - q[1]))
      .map((p) => p[0]);
  }

  function invert(rows, n) {
    const inv = Array.from({ length: n }, () => [[], []]);
    rows.forEach(([idx, val], r) => idx.forEach((c, j) => { inv[c][0].push(r); inv[c][1].push(val[j]); }));
    return inv;
  }

  /* ------------------------------------------------------------ setup */
  function setup(data) {
    D = data;
    const nA = D.authors.id.length;
    X = { aidx: new Map(D.authors.id.map((a, i) => [a, i])), widx: new Map(D.works.id.map((w, i) => [w, i])),
      ent: new Map(), nameNorm: D.authors.name.map(normText), invX: {}, invI: {}, invEw: {},
      vocab: new Map(D.tfidf.vocab.map((t, i) => [t, i])), workEnt: {} };
    D.types.forEach((t) => {
      const nE = D.ents[t].id.length;
      D.ents[t].id.forEach((e, i) => X.ent.set(e, [t, i]));
      X.invX[t] = invert(D.X[t], nE);
      X.invI[t] = invert(D.I[t], nE);
      X.invEw[t] = invert(D.Ew[t], nE);
      X.workEnt[t] = D.E[t].map(([idx]) => new Set(idx));
    });
    X.invR = invert(D.tfidf.R, D.tfidf.vocab.length);
    X.invW = invert(D.tfidf.W, D.tfidf.vocab.length);
    X.coMap = D.C.map(([idx, val]) => new Map(idx.map((z, j) => [z, val[j]])));
    X.nameGroups = new Map();
    X.nameNorm.forEach((n, i) => { if (!X.nameGroups.has(n)) X.nameGroups.set(n, []); X.nameGroups.get(n).push(i); });
    X.nA = nA;
    X.nW = D.works.id.length;
  }

  function authorIndex(id) {
    if (!X.aidx.has(id)) throw new Error(`Peneliti ${id} tidak ada di graph`);
    return X.aidx.get(id);
  }

  /* ------------------------------------------------------------ skor */
  function candidateMask(a, excludeCo, institution, minWorks) {
    const mask = new Uint8Array(X.nA);
    for (let i = 0; i < X.nA; i++) {
      mask[i] = D.authors.n_works[i] >= minWorks && (!institution || D.authors.inst[i].includes(institution)) ? 1 : 0;
    }
    if (a !== null) {
      mask[a] = 0;
      X.nameGroups.get(X.nameNorm[a]).forEach((i) => { mask[i] = 0; });   // nama identik = orang yang sama
      if (excludeCo) D.C[a][0].forEach((z) => { mask[z] = 0; });
    }
    return mask;
  }

  function needs(method) {
    return { graph: ["konten", "sosial"], hibrida: ["konten", "sosial", "teks"] }[method] || [method];
  }

  function components(a, need) {
    const out = {};
    const nA = X.nA;
    if (need.includes("konten")) {
      const s = new Float64Array(nA);
      D.types.forEach((t) => {
        const b = D.params.beta[t] || 0;
        if (!b) return;
        const [idx, val] = D.X[t][a];
        idx.forEach((e, j) => {
          const [as, xs] = X.invX[t][e];
          for (let k = 0; k < as.length; k++) s[as[k]] += b * val[j] * xs[k];
        });
      });
      out.konten = s;
    }
    if (need.includes("sosial")) {
      const s = new Float64Array(nA);
      D.C[a][0].forEach((z) => {
        const w = D.invlog[z];
        D.C[z][0].forEach((y) => { s[y] += w; });
      });
      out.sosial = s;
    }
    if (need.includes("teks")) {
      const s = new Float64Array(nA);
      const [ts, vs] = D.tfidf.R[a];
      ts.forEach((term, j) => {
        const [as, rs] = X.invR[term];
        for (let k = 0; k < as.length; k++) s[as[k]] += vs[j] * rs[k];
      });
      out.teks = s;
    }
    if (need.includes("fastrp")) {
      const s = new Float64Array(nA);
      const ea = D.fastrp[a];
      for (let b = 0; b < nA; b++) {
        const eb = D.fastrp[b];
        let dot = 0;
        for (let d = 0; d < ea.length; d++) dot += ea[d] * eb[d];
        s[b] = dot;
      }
      out.fastrp = s;
    }
    if (need.includes("populer")) out.populer = Float64Array.from(D.authors.n_works, (n) => Math.log1p(n));
    return out;
  }

  function compose(comp, method, mask, alpha, gamma) {
    let s;
    if (comp[method]) {
      s = Float64Array.from(comp[method]);
    } else {
      const mk = minmax(comp.konten, mask), ms = minmax(comp.sosial, mask);
      s = new Float64Array(X.nA);
      if (method === "graph") {
        for (let i = 0; i < X.nA; i++) s[i] = (1 - gamma) * mk[i] + gamma * ms[i];
      } else {
        const mt = minmax(comp.teks, mask);
        for (let i = 0; i < X.nA; i++) s[i] = alpha * ((1 - gamma) * mk[i] + gamma * ms[i]) + (1 - alpha) * mt[i];
      }
    }
    for (let i = 0; i < X.nA; i++) if (!mask[i]) s[i] = -Infinity;
    return s;
  }

  /* ------------------------------------------------------------ kartu & profil */
  function topEntities(b, perType) {
    const out = {};
    D.types.forEach((t) => {
      const [idx, val] = D.I[t][b];
      if (!idx.length) return;
      out[t] = rankPairs(idx, val).slice(0, perType).map((j) => ({
        entity_id: D.ents[t].id[idx[j]], name: D.ents[t].name[idx[j]], weight: round(val[j], 3) }));
    });
    return out;
  }

  function authorCard(b) {
    const insts = D.authors.inst[b];
    return { author_id: D.authors.id[b], name: D.authors.name[b],
      institution: insts.length ? (D.inst_names[insts[0]] ?? insts[0]) : "",
      n_works: D.authors.n_works[b], last_year: D.authors.last_year[b], top_entities: topEntities(b, 2) };
  }

  function rankedCoauthors(a) {
    const [idx, val] = D.C[a];
    return rankPairs(idx, val).map((j) => [idx[j], val[j]]);
  }

  function profile(id) {
    const a = authorIndex(id);
    const works = byYearDesc(D.author_works[a]);
    const timeline = new Map();
    works.forEach((w) => {
      const y = D.works.year[w];
      if (y) timeline.set(y, (timeline.get(y) || 0) + 1);
    });
    return { ...authorCard(a), top_entities: topEntities(a, 6),
      institutions: D.authors.inst[a].map((i) => D.inst_names[i] ?? i),
      recent_works: works.slice(0, 8).map((w) => ({ work_id: D.works.id[w], title: D.works.title[w],
        year: D.works.year[w], venue: D.works.venue[w], doi: D.works.doi[w] })),
      coauthors: rankedCoauthors(a).slice(0, 10).map(([z, n]) => ({ author_id: D.authors.id[z],
        name: D.authors.name[z], n_shared: n })),
      timeline: [...timeline.entries()].sort((p, q) => p[0] - q[0]).map(([year, n]) => ({ year, n })) };
  }

  function search(q, limit, institution) {
    const toks = normText(q).split(" ").filter(Boolean);
    if (!toks.length) return [];
    const mask = candidateMask(null, true, institution, 1);
    const hits = [];
    for (let i = 0; i < X.nA; i++) {
      if (mask[i] && toks.every((t) => X.nameNorm[i].includes(` ${t}`))) hits.push(i);
    }
    hits.sort((p, q2) => D.authors.n_works[q2] - D.authors.n_works[p]);
    return hits.slice(0, limit).map(authorCard);
  }

  /* ------------------------------------------------------------ penjelasan */
  function entityWorks(a, t, e) {
    return D.author_works[a].filter((w) => X.workEnt[t][w].has(e));
  }

  function sentences(a, b, shared, co) {
    const first = D.authors.name[b].split(/\s+/)[0];
    const pick = (t, n = 2) => (shared[t] || []).slice(0, n);
    const fmt = (items) => items.map((x) => {
      const yrs = [];
      if (x.a_last_year) yrs.push(`Anda ${x.a_last_year}`);
      if (x.b_last_year) yrs.push(`${first} ${x.b_last_year}`);
      return `**${x.name}**` + (yrs.length ? ` (terakhir: ${yrs.join(", ")})` : "");
    }).join(" dan ");
    const out = [];
    const topics = pick("topik").length ? pick("topik") : pick("topik_oa");
    if (topics.length) out.push(`Sama-sama meneliti ${fmt(topics)}.`);
    if (pick("metode").length) out.push(`Sama-sama memakai metode ${fmt(pick("metode"))}.`);
    if (pick("dataset").length) out.push(`Memakai data yang sama: ${fmt(pick("dataset", 1))}.`);
    if (pick("objek").length) out.push(`Meneliti objek yang sama: ${fmt(pick("objek", 1))}.`);
    if (co.length) out.push("Terhubung lewat rekan penulis " + co.slice(0, 2).map((c) => `**${c.name}**`).join(", ") + ".");
    if (!out.length) out.push("Kemiripan berasal dari kata-kata di judul/abstrak (tidak ada entitas bersama).");
    return out;
  }

  function explainIdx(a, b, perType = 3, worksPer = 2) {
    const shared = {};
    const nodes = new Map();
    const edges = [];
    const addNode = (id, label, kind, extra = {}) => { if (!nodes.has(id)) nodes.set(id, { id, label, kind, ...extra }); };
    addNode(D.authors.id[a], D.authors.name[a], "peneliti", { role: "query" });
    addNode(D.authors.id[b], D.authors.name[b], "peneliti", { role: "kandidat" });
    D.types.forEach((t) => {
      const [ia, va] = D.X[t][a];
      const [ib, vb] = D.X[t][b];
      const vbOf = new Map(ib.map((e, j) => [e, vb[j]]));
      const cIdx = [], cVal = [];
      ia.forEach((e, j) => { if (vbOf.has(e)) { cIdx.push(e); cVal.push(va[j] * vbOf.get(e)); } });
      if (!cIdx.length) return;
      const items = [];
      rankPairs(cIdx, cVal).slice(0, perType).forEach((j) => {
        const e = cIdx[j];
        const wa = entityWorks(a, t, e), wb = entityWorks(b, t, e);
        const ya = wa.map((w) => D.works.year[w]).filter(Boolean);
        const yb = wb.map((w) => D.works.year[w]).filter(Boolean);
        const eid = D.ents[t].id[e];
        items.push({ entity_id: eid, name: D.ents[t].name[e], type: t,
          contribution: round(cVal[j] * (D.params.beta[t] ?? 1), 4), a_works: wa.length, b_works: wb.length,
          a_last_year: ya.length ? Math.max(...ya) : null, b_last_year: yb.length ? Math.max(...yb) : null });
        addNode(eid, D.ents[t].name[e], t);
        [[a, wa], [b, wb]].forEach(([who, ws]) => {
          byYearDesc(ws).slice(0, worksPer).forEach((w) => {
            const wid = D.works.id[w];
            addNode(wid, D.works.title[w].slice(0, 80), "publikasi", { year: D.works.year[w] });
            edges.push({ from: D.authors.id[who], to: wid, label: "MENULIS" });
            edges.push({ from: wid, to: eid, label: REL[t] || "MEMBAHAS" });
          });
        });
      });
      shared[t] = items;
    });
    const coB = X.coMap[b];
    const common = D.C[a][0].filter((z) => coB.has(z));
    const co = common.map((z, j) => [z, j])
      .sort((p, q) => (D.invlog[q[0]] - D.invlog[p[0]]) || (p[1] - q[1])).slice(0, 5).map(([z]) => {
        addNode(D.authors.id[z], D.authors.name[z], "peneliti", { role: "perantara" });
        edges.push({ from: D.authors.id[a], to: D.authors.id[z], label: "KOLABORASI" });
        edges.push({ from: D.authors.id[z], to: D.authors.id[b], label: "KOLABORASI" });
        return { author_id: D.authors.id[z], name: D.authors.name[z], with_a: X.coMap[a].get(z), with_b: coB.get(z) };
      });
    const seen = new Set();
    const uniq = edges.filter((e) => { const k = `${e.from}|${e.to}|${e.label}`; if (seen.has(k)) return false; seen.add(k); return true; });
    return { a: D.authors.id[a], b: D.authors.id[b], shared, common_coauthors: co,
      sentences: sentences(a, b, shared, co), graph: { nodes: [...nodes.values()], edges: uniq } };
  }

  function recommend(id, k, method, institution, includeCo, alpha, gamma, minWorks) {
    const a = authorIndex(id);
    const mask = candidateMask(a, !includeCo, institution, minWorks);
    const comp = components(a, needs(method));
    const s = compose(comp, method, mask, alpha, gamma);
    return topK(s, k).map((b) => {
      const comps = {};
      Object.entries(comp).forEach(([c, v]) => { comps[c] = round(v[b], 4); });
      return { ...authorCard(b), score: round(s[b], 4), components: comps,
        explanation: explainIdx(a, b).sentences };
    });
  }

  /* ------------------------------------------------------------ teks bebas */
  function tfidf(text) {
    const counts = new Map();
    const toks = String(text || "").toLowerCase().match(/(?<![\p{L}\p{N}_])[a-z][a-z0-9]+(?![\p{L}\p{N}_])/gu) || [];
    toks.forEach((tok) => {
      const t = X.vocab.get(tok);
      if (t !== undefined) counts.set(t, (counts.get(t) || 0) + 1);
    });
    const vec = new Map();
    let norm = 0;
    counts.forEach((c, t) => { const v = (1 + Math.log(c)) * D.tfidf.idf[t]; vec.set(t, v); norm += v * v; });
    norm = Math.sqrt(norm) || 1;
    vec.forEach((v, t) => vec.set(t, v / norm));
    return vec;
  }

  function matchEntities(text) {
    const q = normText(text);
    const found = [];
    D.types.forEach((t) => {
      const hits = [];
      D.ents[t].forms.forEach((fs, i) => { if (fs.some((f) => q.includes(f))) hits.push(i); });
      if (hits.length) found.push([t, hits]);
    });
    return found;
  }

  function queryText(text, k, institution, alpha, minWorks) {
    const mask = candidateMask(null, true, institution, minWorks);
    const matched = matchEntities(text);
    const konten = new Float64Array(X.nA);
    matched.forEach(([t, idxs]) => {
      const q = idxs.map((e) => D.idf[t][e]);
      const norm = Math.sqrt(q.reduce((acc, v) => acc + v * v, 0)) || 1;
      const b = D.params.beta[t] ?? 1;
      idxs.forEach((e, j) => {
        const [as, xs] = X.invX[t][e];
        for (let m = 0; m < as.length; m++) konten[as[m]] += b * (q[j] / norm) * xs[m];
      });
    });
    const teks = new Float64Array(X.nA);
    tfidf(text).forEach((v, term) => {
      const [as, rs] = X.invR[term];
      for (let m = 0; m < as.length; m++) teks[as[m]] += v * rs[m];
    });
    const mk = minmax(konten, mask), mt = minmax(teks, mask);
    const s = new Float64Array(X.nA);
    for (let i = 0; i < X.nA; i++) s[i] = mask[i] ? alpha * mk[i] + (1 - alpha) * mt[i] : -Infinity;
    const results = topK(s, k).map((b) => {
      const reasons = [], have = [];
      matched.forEach(([t, idxs]) => {
        const own = new Set(D.I[t][b][0]);
        const hit = idxs.filter((e) => own.has(e));
        if (hit.length) {
          reasons.push(`${D.type_labels[t]}: ` + hit.slice(0, 3).map((e) => D.ents[t].name[e]).join(", "));
          hit.forEach((e) => have.push(D.ents[t].id[e]));
        }
      });
      return { ...authorCard(b), score: round(s[b], 4),
        explanation: reasons.length ? reasons : ["Kemiripan kata dengan judul/abstrak peneliti."], matched_entities: have };
    });
    const m = {}, mi = {};
    matched.forEach(([t, idxs]) => {
      m[t] = idxs.map((e) => D.ents[t].name[e]);
      mi[t] = idxs.map((e) => ({ id: D.ents[t].id[e], name: D.ents[t].name[e] }));
    });
    return { matched: m, matched_ids: mi, results };
  }

  function similarWorks(workId, text, k, alpha) {
    const nW = X.nW;
    const ent = new Float64Array(nW);
    const txt = new Float64Array(nW);
    let wi = null;
    if (workId !== null) {
      if (!X.widx.has(workId)) throw new Error(workId);
      wi = X.widx.get(workId);
      D.types.forEach((t) => {
        const b = D.params.beta[t] ?? 1;
        const [idx, val] = D.Ew[t][wi];
        idx.forEach((e, j) => {
          const [ws, vs] = X.invEw[t][e];
          for (let m = 0; m < ws.length; m++) ent[ws[m]] += b * val[j] * vs[m];
        });
      });
      const [ts, vs] = D.tfidf.W[wi];
      ts.forEach((term, j) => {
        const [ws, rs] = X.invW[term];
        for (let m = 0; m < ws.length; m++) txt[ws[m]] += vs[j] * rs[m];
      });
    } else {
      matchEntities(text).forEach(([t, idxs]) => {
        const b = D.params.beta[t] ?? 1;
        const q = idxs.map((e) => D.idf_w[t][e]);
        const norm = Math.sqrt(q.reduce((acc, v) => acc + v * v, 0)) || 1;
        idxs.forEach((e, j) => {
          const [ws, vs] = X.invEw[t][e];
          for (let m = 0; m < ws.length; m++) ent[ws[m]] += b * (q[j] / norm) * vs[m];
        });
      });
      tfidf(text).forEach((v, term) => {
        const [ws, rs] = X.invW[term];
        for (let m = 0; m < ws.length; m++) txt[ws[m]] += v * rs[m];
      });
    }
    const mask = new Uint8Array(nW).fill(1);
    if (wi !== null) mask[wi] = 0;
    const me = minmax(ent, mask), mt = minmax(txt, mask);
    const s = new Float64Array(nW);
    for (let i = 0; i < nW; i++) s[i] = mask[i] ? alpha * me[i] + (1 - alpha) * mt[i] : -Infinity;
    return topK(s, k).map((w) => ({ work_id: D.works.id[w], title: D.works.title[w], year: D.works.year[w],
      venue: D.works.venue[w], doi: D.works.doi[w], url: D.works.url[w],
      authors: D.work_authors[w].slice(0, 4).map((a) => D.authors.name[a]), score: round(s[w], 4) }));
  }

  /* ------------------------------------------------------------ graph */
  function workDetail(id) {
    if (!X.widx.has(id)) throw new Error(id);
    const w = X.widx.get(id);
    const ents = {};
    D.types.forEach((t) => {
      const idx = D.E[t][w][0];
      if (idx.length) ents[t] = idx.map((e) => ({ entity_id: D.ents[t].id[e], name: D.ents[t].name[e] }));
    });
    return { work_id: D.works.id[w], title: D.works.title[w], abstract: D.works.abstract[w], year: D.works.year[w],
      venue: D.works.venue[w], doi: D.works.doi[w], url: D.works.url[w], language: D.works.language[w],
      authors: D.work_authors[w].map((a) => ({ author_id: D.authors.id[a], name: D.authors.name[a] })), entities: ents };
  }

  function neighbors(nodeId, limit) {
    const nodes = [], edges = [];
    if (X.aidx.has(nodeId)) {
      const a = X.aidx.get(nodeId);
      byYearDesc(D.author_works[a]).slice(0, limit).forEach((w) => {
        nodes.push({ id: D.works.id[w], label: D.works.title[w].slice(0, 80), kind: "publikasi", year: D.works.year[w] });
        edges.push({ from: nodeId, to: D.works.id[w], label: "MENULIS" });
      });
      rankedCoauthors(a).slice(0, Math.floor(limit / 2)).forEach(([z]) => {
        nodes.push({ id: D.authors.id[z], label: D.authors.name[z], kind: "peneliti" });
        edges.push({ from: nodeId, to: D.authors.id[z], label: "KOLABORASI" });
      });
    } else if (X.widx.has(nodeId)) {
      const w = X.widx.get(nodeId);
      D.work_authors[w].forEach((a) => {
        nodes.push({ id: D.authors.id[a], label: D.authors.name[a], kind: "peneliti" });
        edges.push({ from: D.authors.id[a], to: nodeId, label: "MENULIS" });
      });
      D.types.forEach((t) => D.E[t][w][0].forEach((e) => {
        const eid = D.ents[t].id[e];
        nodes.push({ id: eid, label: D.ents[t].name[e], kind: t });
        edges.push({ from: nodeId, to: eid, label: REL[t] || "MEMBAHAS" });
      }));
    } else if (X.ent.has(nodeId)) {
      const [t, e] = X.ent.get(nodeId);
      const [as, vs] = X.invI[t][e];
      rankPairs(as, vs).slice(0, limit).forEach((j) => {
        nodes.push({ id: D.authors.id[as[j]], label: D.authors.name[as[j]], kind: "peneliti", weight: round(vs[j], 3) });
        edges.push({ from: D.authors.id[as[j]], to: nodeId, label: "MEMINATI" });
      });
    } else {
      throw new Error(nodeId);
    }
    return { nodes, edges };
  }

  /* ------------------------------------------------------------ router (meniru app.py) */
  function route(path, opts = {}) {
    const u = new URL(path, "http://pratinjau.local");
    const p = u.searchParams;
    const num = (k, d) => (p.has(k) && p.get(k) !== "" ? Number(p.get(k)) : d);
    const P = D.params;
    switch (u.pathname) {
      case "/api/meta": return D.meta;
      case "/api/search": return search(p.get("q") || "", num("limit", 20), p.get("institution") || null);
      case "/api/researcher": return profile(p.get("id"));
      case "/api/recommend":
        if (!D.meta.methods.some((m) => m.id === (p.get("method") || "hibrida"))) {
          throw new Error(`metode tidak dikenal: ${p.get("method")}`);
        }
        return recommend(p.get("id"), num("k", 10), p.get("method") || "hibrida", p.get("institution") || null,
          p.get("include_coauthors") === "true", num("alpha", P.alpha), num("gamma", P.gamma), num("min_works", 1));
      case "/api/explain":
        return explainIdx(authorIndex(p.get("a")), authorIndex(p.get("b")), num("per_type", 2), num("works", 1));
      case "/api/query": {
        const body = JSON.parse(opts.body || "{}");
        const alpha = body.alpha ?? P.alpha;
        const res = queryText(body.text || "", body.k || 10, body.institution || null, alpha, body.min_works || 1);
        res.similar_works = similarWorks(null, body.text || "", 8, alpha);
        return res;
      }
      case "/api/similar": return similarWorks(p.get("work_id"), null, num("k", 8), P.alpha);
      case "/api/work": return workDetail(p.get("id"));
      case "/api/neighbors": return neighbors(p.get("node"), num("limit", 12));
      default: throw new Error(`rute tidak dikenal: ${u.pathname}`);
    }
  }

  const engine = { setup, route, normText, recommend, explainIdx, queryText, similarWorks, neighbors, profile,
    search, workDetail };
  root.GraphSaDaEngine = engine;
  if (typeof module !== "undefined" && module.exports) module.exports = engine;

  /* ------------------------------------------------------------ bootstrap browser */
  if (typeof window !== "undefined" && window.document) {
    const ready = (async () => {
      let data = window.PREVIEW_DATA;
      if (!data) {
        const status = document.getElementById("stats");
        const res = await fetch("preview_data.json");
        if (!res.ok) throw new Error(`gagal memuat preview_data.json (${res.status})`);
        const reader = res.body.getReader();
        const chunks = [];
        let received = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.length;
          if (status) status.textContent = `Memuat data pratinjau … ${Math.round(received / 1024)} KB`;
        }
        const all = new Uint8Array(received);
        let off = 0;
        chunks.forEach((c) => { all.set(c, off); off += c.length; });
        data = JSON.parse(new TextDecoder().decode(all));
      }
      setup(data);
    })();
    window.STATIC_API = async (path, opts) => { await ready; return route(path, opts); };
  }
})(typeof window !== "undefined" ? window : globalThis);
