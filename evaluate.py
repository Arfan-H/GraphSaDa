#!/usr/bin/env python3
"""
evaluate.py - Evaluasi rekomendasi peneliti (BAB III skenario E2-E3, BAB IV 4.5-4.7).

Perintah:
  offline      : evaluasi offline split waktu. Graph dibangun dari karya <= T (latih); kebenaran
                 = pasangan yang BARU berkolaborasi pada (T, T+H] (uji), keduanya sudah aktif
                 sebelum T dan belum pernah berkolaborasi (protokol link prediction temporal,
                 Liben-Nowell & Kleinberg 2007). Metrik: P@k, R@k, nDCG@k, HR@k, MRR + IK 95%
                 + uji Wilcoxon berpasangan. --ablation menambah varian tanpa decay, tanpa
                 sosial, tanpa tiap tipe entitas, dan teks+decay (kontrol).
  sensitivity  : grid half-life h, alpha, gamma pada split VALIDASI (latih <= T-H, uji (T-H, T])
                 supaya parameter tidak dipilih dari data uji -> best_params.json
  expert-kit   : lembar penilaian pakar (buta/blind) dari top-k tiap metode
  expert-score : nDCG bergradasi & P@k dari nilai pakar + kesepakatan (Krippendorff alpha, Fleiss kappa)

Contoh:
  python evaluate.py sensitivity --data data
  python evaluate.py offline --data data --params data/eval/sensitivity/best_params.json --ablation
  python evaluate.py offline --data data --institution I4210110001        # internal kampus
  python evaluate.py expert-kit --data data --institution I4210110001 --n 10
  python evaluate.py expert-score --data data --sheets penilai1.csv penilai2.csv
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import corpus_paths, log, read_csv, to_int, write_csv
from kgrec import KG, METHODS, minmax, needs

KS = (5, 10, 20)


# --------------------------------------------------------------------------- #
# Kebenaran (ground truth) temporal
# --------------------------------------------------------------------------- #
def test_pairs(data_dir, start, end):
    """Pasangan penulis yang menulis bersama pada start < tahun <= end."""
    paths = corpus_paths(data_dir)
    years = {r["work_id"]: to_int(r.get("year")) for r in read_csv(paths["works"])}
    authors = defaultdict(list)
    for r in read_csv(paths["authorships"]):
        y = years.get(r["work_id"])
        if y is not None and start < y <= end:
            authors[r["work_id"]].append(r["author_id"])
    pairs = defaultdict(set)
    for aus in authors.values():
        aus = sorted(set(aus))
        for i, a in enumerate(aus):
            for b in aus[i + 1:]:
                pairs[a].add(b)
                pairs[b].add(a)
    return pairs, len(authors)


def build_queries(kg, pairs, min_train_works, min_cand_works, institution, max_queries, seed):
    eligible = kg.candidate_mask(None, institution=institution, min_works=min_cand_works)
    queries = []
    for a_id, partners in pairs.items():
        a = kg.aidx.get(a_id)
        if a is None or kg.n_works_author[a] < min_train_works:
            continue
        if institution and institution not in kg.author_inst[a]:
            continue
        old = set(kg.C[a].indices) | set(kg.same_name(a))
        rel = {kg.aidx[b] for b in partners if b in kg.aidx}
        rel = {b for b in rel if b not in old and b != a and eligible[b]}
        if rel:
            queries.append((a, rel))
    queries.sort(key=lambda q: q[0])
    if max_queries and len(queries) > max_queries:
        queries = random.Random(seed).sample(queries, max_queries)
    return queries


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def rank_metrics(s, rel, ks=KS):
    """s: skor (kandidat tidak sah = -inf); rel: set indeks relevan."""
    order = KG.top_k(s, max(ks))
    hits = np.array([1.0 if i in rel else 0.0 for i in order])
    out = {}
    for k in ks:
        h = hits[:k]
        n_hit = h.sum()
        out[f"P@{k}"] = n_hit / k
        out[f"R@{k}"] = n_hit / len(rel)
        dcg = float((h / np.log2(np.arange(2, len(h) + 2))).sum())
        idcg = float((1.0 / np.log2(np.arange(2, min(len(rel), k) + 2))).sum())
        out[f"nDCG@{k}"] = dcg / idcg if idcg else 0.0
        out[f"HR@{k}"] = 1.0 if n_hit else 0.0
    rel_scores = [s[i] for i in rel if np.isfinite(s[i])]
    if rel_scores:
        best = max(rel_scores)
        greater = int((s > best).sum())
        ties = int((s == best).sum()) - 1
        out["MRR"] = 1.0 / (1 + greater + ties / 2.0)
    else:
        out["MRR"] = 0.0
    return out


def ci95(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else 0.0, 0.0
    return float(v.mean()), 1.96 * float(v.std(ddof=1)) / math.sqrt(len(v))


def wilcoxon(a, b):
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return float("nan"), 1.0
    try:
        res = w(a, b, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return float("nan"), 1.0


# --------------------------------------------------------------------------- #
# Evaluasi satu set varian model
# --------------------------------------------------------------------------- #
def evaluate_variants(variants, queries, min_cand_works, institution, ks=KS, progress=True):
    """variants: list (label, model, method, alpha, gamma). Return dict label -> list metrik per query."""
    per_query = {label: [] for label, *_ in variants}
    by_model = defaultdict(list)
    for v in variants:
        by_model[id(v[1])].append(v)
    for group in by_model.values():
        kg = group[0][1]
        need = set().union(*(needs(m) for _, _, m, _, _ in group))
        for qi, (a, rel) in enumerate(queries):
            mask = kg.candidate_mask(a, True, institution, min_works=min_cand_works)
            comp = kg.component_scores(a, need)
            for label, _, method, alpha, gamma in group:
                s = kg.compose(comp, method, mask, alpha, gamma)
                per_query[label].append(rank_metrics(s, rel, ks))
            if progress and (qi + 1) % 500 == 0:
                log(f"    ... {qi + 1:,}/{len(queries):,} query")
    return per_query


def summarize(per_query, ks=KS):
    rows = []
    keys = [f"{m}@{k}" for k in ks for m in ("P", "R", "nDCG", "HR")] + ["MRR"]
    for label, lst in per_query.items():
        row = {"metode": label, "n_query": len(lst)}
        for key in keys:
            mean, half = ci95([q[key] for q in lst])
            row[key] = round(mean, 4)
            row[f"{key}_ci95"] = round(half, 4)
        rows.append(row)
    return rows, keys


def md_table(rows, cols, ci=True):
    head = "| metode | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for c in cols:
            cells.append(f"{r[c]:.3f} ± {r[c + '_ci95']:.3f}" if ci and f"{c}_ci95" in r else f"{r[c]:.3f}")
        lines.append(f"| {r['metode']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_metric_vs_k(rows, out_png, metric="nDCG", ks=KS):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in rows:
        ax.plot(ks, [r[f"{metric}@{k}"] for k in ks], marker="o", label=r["metode"])
    ax.set_xlabel("k")
    ax.set_ylabel(f"{metric}@k")
    ax.set_xticks(list(ks))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Perintah: offline
# --------------------------------------------------------------------------- #
def load_params(args):
    if getattr(args, "params", None):
        p = json.loads(Path(args.params).read_text(encoding="utf-8"))
        for k in ("half_life", "alpha", "gamma"):
            if k in p:
                setattr(args, k.replace("-", "_"), p[k] if p[k] is not None else 0)
        log(f"Parameter dari {args.params}: h={args.half_life}, alpha={args.alpha}, gamma={args.gamma}")


def split_years(args):
    paths = corpus_paths(args.data)
    years = [to_int(r.get("year")) for r in read_csv(paths["works"])]
    years = [y for y in years if y]
    if not years:
        raise SystemExit("[ERROR] Kolom year kosong; evaluasi temporal butuh tahun publikasi.")
    max_year = max(years)
    cutoff = args.cutoff or max_year - args.test_years
    return cutoff, cutoff + args.test_years, Counter(years)


def cmd_offline(args):
    load_params(args)
    cutoff, end, year_counts = split_years(args)
    h = args.half_life if args.half_life and args.half_life > 0 else None
    out_dir = Path(args.out or Path(args.data) / "eval" / f"offline_T{cutoff}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Split waktu: latih <= {cutoff}, uji {cutoff + 1}-{end}  (h={h}, alpha={args.alpha}, gamma={args.gamma})")
    kg = KG(args.data, cutoff=cutoff, half_life=h, alpha=args.alpha, gamma=args.gamma)
    pairs, n_test_works = test_pairs(args.data, cutoff, end)
    queries = build_queries(kg, pairs, args.min_train_works, args.min_cand_works, args.institution,
                            args.max_queries, args.seed)
    n_rel = [len(r) for _, r in queries]
    log(f"Graph latih: {len(kg.author_ids):,} peneliti, {len(kg.works):,} publikasi; "
        f"karya uji: {n_test_works:,}; query: {len(queries):,} "
        f"(rata-rata {np.mean(n_rel) if n_rel else 0:.2f} kolaborator baru per query)")
    if len(queries) < 10:
        log("[PERINGATAN] Query < 10: hasil tidak stabil. Pertimbangkan --test-years lebih panjang "
            "atau --min-train-works 1.")
    if not queries:
        raise SystemExit("[ERROR] Tidak ada query yang memenuhi syarat.")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    variants = [(m, kg, m, None, None) for m in methods]
    if args.ablation:
        flat = kg.with_params(half_life=None)
        tdecay = kg.with_params(text_decay=True)
        variants += [("konten (tanpa decay)", flat, "konten", None, None),
                     ("graph (tanpa decay)", flat, "graph", None, None),
                     ("hibrida (tanpa decay)", flat, "hibrida", None, None),
                     ("graph (tanpa sosial)", kg, "graph", None, 0.0),
                     ("teks (+decay, kontrol)", tdecay, "teks", None, None)]
        for t in kg.types:
            if kg.beta.get(t):
                variants.append((f"konten (tanpa {t})", kg.with_params(beta={t: 0.0}), "konten", None, None))
    log(f"Mengevaluasi {len(variants)} varian ...")
    per_query = evaluate_variants(variants, queries, args.min_cand_works, args.institution)
    rows, keys = summarize(per_query)

    # signifikansi (nDCG@10, berpasangan per query)
    pairs_to_test = [("hibrida", "teks"), ("graph", "teks"), ("konten", "teks"), ("hibrida", "graph"),
                     ("hibrida", "konten"), ("konten", "konten (tanpa decay)"),
                     ("hibrida", "hibrida (tanpa decay)"), ("graph", "graph (tanpa sosial)"),
                     ("fastrp", "konten")]
    sig = []
    for a, b in pairs_to_test:
        if a in per_query and b in per_query:
            for metric in ("nDCG@10", "R@10"):
                xa = [q[metric] for q in per_query[a]]
                xb = [q[metric] for q in per_query[b]]
                stat, p = wilcoxon(xa, xb)
                sig.append({"A": a, "B": b, "metrik": metric, "rata2_A": round(np.mean(xa), 4),
                            "rata2_B": round(np.mean(xb), 4), "selisih": round(np.mean(xa) - np.mean(xb), 4),
                            "wilcoxon_W": stat, "p_value": round(p, 6), "signifikan_0.05": p < 0.05})

    pq_rows = []
    for i, (a, rel) in enumerate(queries):
        row = {"author_id": kg.author_ids[a], "name": kg.names[a], "n_train_works": int(kg.n_works_author[a]),
               "n_relevan": len(rel)}
        for label, lst in per_query.items():
            row[f"{label}|nDCG@10"] = round(lst[i]["nDCG@10"], 4)
            row[f"{label}|R@10"] = round(lst[i]["R@10"], 4)
        pq_rows.append(row)
    write_csv(out_dir / "results.csv", rows, ["metode", "n_query"] + [c for k in keys for c in (k, f"{k}_ci95")])
    write_csv(out_dir / "significance.csv", sig, ["A", "B", "metrik", "rata2_A", "rata2_B", "selisih",
                                                   "wilcoxon_W", "p_value", "signifikan_0.05"])
    write_csv(out_dir / "per_query.csv", pq_rows, list(pq_rows[0].keys()))
    main_rows = [r for r in rows if r["metode"] in methods]
    plot_metric_vs_k(main_rows, out_dir / "ndcg_vs_k.png", "nDCG")
    plot_metric_vs_k(main_rows, out_dir / "recall_vs_k.png", "R")
    config = {"cutoff": cutoff, "test_end": end, "half_life": h, "alpha": args.alpha, "gamma": args.gamma,
              "min_train_works": args.min_train_works, "min_cand_works": args.min_cand_works,
              "institution": args.institution, "n_queries": len(queries), "seed": args.seed,
              "n_train_authors": len(kg.author_ids), "n_train_works": len(kg.works),
              "beta": kg.beta, "types": kg.types}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    cols = ["P@5", "R@10", "nDCG@10", "HR@10", "MRR"]
    md = [f"# Evaluasi offline (latih <= {cutoff}, uji {cutoff + 1}-{end})", "",
          f"Query: {len(queries):,} peneliti, rata-rata {np.mean(n_rel):.2f} kolaborator baru. "
          f"Parameter: h={h}, alpha={args.alpha}, gamma={args.gamma}. Nilai = rata-rata ± setengah lebar IK 95%.",
          "", "## Metode utama", "", md_table(main_rows, cols)]
    abl = [r for r in rows if r["metode"] not in methods]
    if abl:
        ref = [r for r in rows if r["metode"] in ("konten", "graph", "hibrida", "teks")]
        md += ["", "## Ablasi", "", md_table(ref + abl, cols)]
    if sig:
        md += ["", "## Uji Wilcoxon berpasangan", "", "| A | B | metrik | A | B | selisih | p |",
               "|---|---|---|---:|---:|---:|---:|"]
        md += [f"| {s['A']} | {s['B']} | {s['metrik']} | {s['rata2_A']:.3f} | {s['rata2_B']:.3f} | "
               f"{s['selisih']:+.3f} | {s['p_value']:.4f}{' *' if s['signifikan_0.05'] else ''} |" for s in sig]
        md.append("\n`*` signifikan pada alfa 0,05.")
    md += ["", "File: results.csv, significance.csv, per_query.csv, ndcg_vs_k.png, recall_vs_k.png, config.json"]
    (out_dir / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("\n".join(md))
    log(f"\nTersimpan di {out_dir}")


# --------------------------------------------------------------------------- #
# Perintah: sensitivity
# --------------------------------------------------------------------------- #
def cmd_sensitivity(args):
    cutoff_test, end_test, _ = split_years(args)
    val_cutoff = cutoff_test - args.test_years
    out_dir = Path(args.out or Path(args.data) / "eval" / "sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Split VALIDASI: latih <= {val_cutoff}, validasi {val_cutoff + 1}-{cutoff_test} "
        f"(data uji {cutoff_test + 1}-{end_test} tidak disentuh)")
    base = KG(args.data, cutoff=val_cutoff, half_life=None)
    pairs, _ = test_pairs(args.data, val_cutoff, cutoff_test)
    queries = build_queries(base, pairs, args.min_train_works, args.min_cand_works, args.institution,
                            args.max_queries, args.seed)
    log(f"Query validasi: {len(queries):,}")
    if not queries:
        raise SystemExit("[ERROR] Tidak ada query validasi. Coba --test-years lebih besar.")
    hs = [float(x) if x not in ("inf", "0") else None for x in args.h_grid.split(",")]
    alphas = [float(x) for x in args.alpha_grid.split(",")]
    gammas = [float(x) for x in args.gamma_grid.split(",")]
    metric = args.metric
    rows = []
    for h in hs:
        kg = base.with_params(half_life=h)
        acc = defaultdict(list)
        for a, rel in queries:
            mask = kg.candidate_mask(a, True, args.institution, min_works=args.min_cand_works)
            comp = kg.component_scores(a, {"konten", "sosial", "teks"})
            acc[("konten", None, None)].append(rank_metrics(kg.compose(comp, "konten", mask), rel)[metric])
            # sama dengan kg.compose(..., "hibrida"), tetapi min-max dihitung sekali per query
            mk, ms, mt = (minmax(comp[c], mask) for c in ("konten", "sosial", "teks"))
            for g in gammas:
                graph = (1 - g) * mk + g * ms
                for al in alphas:
                    s = al * graph + (1 - al) * mt
                    s[~mask] = -np.inf
                    acc[("hibrida", al, g)].append(rank_metrics(s, rel)[metric])
        for (m, al, g), vals in acc.items():
            rows.append({"half_life": h if h else "inf", "metode": m, "alpha": al if al is not None else "",
                         "gamma": g if g is not None else "", metric: round(float(np.mean(vals)), 4)})
        best_h = max((r for r in rows if r["half_life"] == (h if h else "inf")), key=lambda r: r[metric])
        log(f"  h={h if h else 'inf':>4}: konten={np.mean(acc[('konten', None, None)]):.4f}  "
            f"terbaik hibrida={best_h[metric]:.4f} (alpha={best_h['alpha']}, gamma={best_h['gamma']})")
    write_csv(out_dir / "sensitivity.csv", rows, ["half_life", "metode", "alpha", "gamma", metric])
    hib = [r for r in rows if r["metode"] == "hibrida"]
    best = max(hib, key=lambda r: r[metric])
    best_params = {"half_life": None if best["half_life"] == "inf" else best["half_life"],
                   "alpha": best["alpha"], "gamma": best["gamma"], "metric": metric,
                   "validation_score": best[metric], "val_cutoff": val_cutoff, "n_queries": len(queries)}
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        hlabels = [str(r) for r in dict.fromkeys(r["half_life"] for r in rows)]
        kon = [next(r[metric] for r in rows if r["metode"] == "konten" and str(r["half_life"]) == hl) for hl in hlabels]
        hb = [max(r[metric] for r in hib if str(r["half_life"]) == hl) for hl in hlabels]
        axes[0].plot(hlabels, kon, marker="o", label="konten (M2-K)")
        axes[0].plot(hlabels, hb, marker="s", label="hibrida terbaik (M3)")
        axes[0].set_xlabel("half-life h (tahun)")
        axes[0].set_ylabel(metric)
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        bh = str(best["half_life"])
        for g in gammas:
            ys = [next(r[metric] for r in hib if str(r["half_life"]) == bh and r["alpha"] == al and r["gamma"] == g)
                  for al in alphas]
            axes[1].plot(alphas, ys, marker=".", label=f"gamma={g}")
        axes[1].set_xlabel("alpha (bobot graph vs teks)")
        axes[1].set_ylabel(metric)
        axes[1].set_title(f"h={bh}")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "sensitivity.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    log(f"\nParameter terbaik di validasi ({metric}={best[metric]:.4f}): h={best_params['half_life']}, "
        f"alpha={best_params['alpha']}, gamma={best_params['gamma']}")
    log(f"Tersimpan: {out_dir}/sensitivity.csv, sensitivity.png, best_params.json")
    log(f"Lanjut: python evaluate.py offline --data {args.data} --params {out_dir / 'best_params.json'} --ablation")


# --------------------------------------------------------------------------- #
# Perintah: expert-kit & expert-score
# --------------------------------------------------------------------------- #
EXPERT_GUIDE = """# Petunjuk Penilaian Pakar

Anda menerima `lembar_penilaian.csv`. Tiap baris berisi seorang **peneliti acuan** (dengan profil
singkat: topik/metode utama dan judul terbaru) dan seorang **kandidat** kolaborator.

Isi kolom `nilai` dengan:
- **2** = sangat relevan: kandidat jelas cocok diajak berkolaborasi dengan peneliti acuan
- **1** = cukup relevan: ada irisan minat, tapi tidak kuat
- **0** = tidak relevan

Nilai berdasarkan kecocokan minat/keahlian penelitian, bukan kedekatan pribadi.
Urutan baris diacak dan sumber rekomendasinya disembunyikan; mohon menilai tiap baris secara mandiri.
Kolom `catatan` boleh diisi alasan singkat. Simpan file dengan nama Anda, mis. `penilai_A.csv`.
"""


def profile_text(kg, b, n_titles=3):
    ents = kg.top_entities(b, per_type=3)
    parts = []
    for t in ("topik", "topik_oa", "metode", "dataset", "objek"):
        if t in ents:
            parts.append(", ".join(e["name"] for e in ents[t]))
    works = sorted(kg.A[b].indices, key=lambda w: -(kg.works[w]["year"] or 0))[:n_titles]
    titles = " | ".join(f"{kg.works[w]['title']} ({kg.works[w]['year']})" for w in works)
    return "; ".join(parts), titles


def cmd_expert_kit(args):
    load_params(args)
    h = args.half_life if args.half_life and args.half_life > 0 else None
    kg = KG(args.data, half_life=h, alpha=args.alpha, gamma=args.gamma)
    if args.queries:
        q_ids = [r["author_id"] for r in read_csv(args.queries) if r.get("author_id")]
    else:
        mask = kg.candidate_mask(None, institution=args.institution, min_works=args.min_query_works)
        idx = [i for i in np.argsort(-kg.n_works_author) if mask[i]]
        rng = random.Random(args.seed)
        top = idx[:max(args.n * 3, args.n)]
        q_ids = [kg.author_ids[i] for i in sorted(rng.sample(top, min(args.n, len(top))))]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rows, key_rows = [], []
    rng = random.Random(args.seed)
    for q in q_ids:
        a = kg.author_index(q)
        pooled = defaultdict(dict)
        mask = kg.candidate_mask(a, True, args.institution, min_works=args.min_cand_works)
        for m in methods:
            s, _ = kg.scores(a, m, mask)
            for r, b in enumerate(KG.top_k(s, args.k), 1):
                pooled[b][m] = r
        qprof, qtitles = profile_text(kg, a)
        cands = list(pooled)
        rng.shuffle(cands)
        for b in cands:
            cprof, ctitles = profile_text(kg, b)
            rows.append({"no": 0, "peneliti_acuan": f"{kg.names[a]} ({q})", "profil_acuan": qprof,
                         "judul_acuan": qtitles, "kandidat": f"{kg.names[b]} ({kg.author_ids[b]})",
                         "profil_kandidat": cprof, "judul_kandidat": ctitles, "nilai": "", "catatan": ""})
            key_rows.append({"no": 0, "query_id": q, "candidate_id": kg.author_ids[b],
                             "ranks": json.dumps(pooled[b])})
    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    key_rows = [key_rows[i] for i in order]
    for n, (r, k) in enumerate(zip(rows, key_rows), 1):
        r["no"] = k["no"] = n
    out_dir = Path(args.out or Path(args.data) / "eval" / "expert")
    write_csv(out_dir / "lembar_penilaian.csv", rows,
              ["no", "peneliti_acuan", "profil_acuan", "judul_acuan", "kandidat", "profil_kandidat",
               "judul_kandidat", "nilai", "catatan"], excel=True)
    write_csv(out_dir / "kunci.csv", key_rows, ["no", "query_id", "candidate_id", "ranks"])
    (out_dir / "PETUNJUK_PENILAIAN.md").write_text(EXPERT_GUIDE, encoding="utf-8")
    meta = {"methods": methods, "k": args.k, "half_life": h, "alpha": args.alpha, "gamma": args.gamma,
            "queries": q_ids}
    (out_dir / "kit_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"{len(q_ids)} peneliti acuan, {len(rows)} baris (gabungan top-{args.k} dari {', '.join(methods)}).")
    log(f"Bagikan ke penilai: {out_dir / 'lembar_penilaian.csv'} + PETUNJUK_PENILAIAN.md")
    log(f"JANGAN bagikan {out_dir / 'kunci.csv'} (kunci metode).")


def krippendorff_alpha_interval(units):
    """units: list of list nilai (per baris, dari beberapa penilai; tanpa nilai kosong)."""
    pairable = [u for u in units if len(u) >= 2]
    n = sum(len(u) for u in pairable)
    if n < 2:
        return float("nan")
    do = 0.0
    for u in pairable:
        m = len(u)
        do += sum((x - y) ** 2 for i, x in enumerate(u) for j, y in enumerate(u) if i != j) / (m - 1)
    do /= n
    vals = [x for u in pairable for x in u]
    de = sum((x - y) ** 2 for i, x in enumerate(vals) for j, y in enumerate(vals) if i != j) / (n * (n - 1))
    return 1.0 - do / de if de else float("nan")


def fleiss_kappa(units, categories=(0, 1, 2)):
    """Hanya bila semua baris dinilai jumlah penilai yang sama."""
    if not units or len({len(u) for u in units}) != 1 or len(units[0]) < 2:
        return float("nan")
    n = len(units[0])
    N = len(units)
    counts = np.array([[u.count(c) for c in categories] for u in units], dtype=float)
    p_j = counts.sum(axis=0) / (N * n)
    P_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


def cmd_expert_score(args):
    out_dir = Path(args.out or Path(args.data) / "eval" / "expert")
    key = {r["no"]: r for r in read_csv(args.key or out_dir / "kunci.csv")}
    ratings = defaultdict(list)
    for sheet in args.sheets:
        for r in read_csv(sheet):
            v = str(r.get("nilai", "")).strip().replace(",", ".")
            if v in ("0", "1", "2", "0.0", "1.0", "2.0"):
                ratings[r["no"]].append(int(float(v)))
    if not ratings:
        raise SystemExit("[ERROR] Tidak ada nilai (0/1/2) di lembar penilaian.")
    gains = defaultdict(dict)        # query -> candidate -> rata-rata nilai
    ranks = defaultdict(lambda: defaultdict(dict))   # method -> query -> rank -> candidate
    for no, k in key.items():
        if no not in ratings:
            continue
        g = float(np.mean(ratings[no]))
        gains[k["query_id"]][k["candidate_id"]] = g
        for m, r in json.loads(k["ranks"]).items():
            ranks[m][k["query_id"]][int(r)] = k["candidate_id"]
    kk = args.k
    rows = []
    for m, per_q in ranks.items():
        ndcgs, precs, means = [], [], []
        for q, by_rank in per_q.items():
            g_all = sorted(gains[q].values(), reverse=True)
            got = [gains[q].get(by_rank.get(r), 0.0) for r in range(1, kk + 1)]
            dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(got))
            idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(g_all[:kk]))
            ndcgs.append(dcg / idcg if idcg else 0.0)
            rated = [gains[q][by_rank[r]] for r in range(1, kk + 1) if by_rank.get(r) in gains[q]]
            precs.append(sum(1 for g in rated if g >= 1) / kk)
            means.append(np.mean(rated) if rated else 0.0)
        mn, ci = ci95(ndcgs)
        rows.append({"metode": m, "n_query": len(per_q), f"nDCG@{kk}": round(mn, 4), f"nDCG@{kk}_ci95": round(ci, 4),
                     f"P@{kk}": round(float(np.mean(precs)), 4), "rata2_nilai": round(float(np.mean(means)), 3)})
    units = [v for v in ratings.values()]
    alpha = krippendorff_alpha_interval(units)
    kappa = fleiss_kappa(units)
    write_csv(out_dir / "expert_results.csv", rows, list(rows[0].keys()))
    md = [f"# Penilaian pakar ({len(args.sheets)} penilai, {len(ratings)} baris dinilai)", "",
          f"| metode | nDCG@{kk} (graded) | P@{kk} (nilai>=1) | rata-rata nilai |", "|---|---:|---:|---:|"]
    md += [f"| {r['metode']} | {r[f'nDCG@{kk}']:.3f} ± {r[f'nDCG@{kk}_ci95']:.3f} | {r[f'P@{kk}']:.3f} | "
           f"{r['rata2_nilai']:.2f} |" for r in rows]
    md += ["", f"Kesepakatan antar-penilai: Krippendorff alpha (interval) = {alpha:.3f}; "
           f"Fleiss kappa = {kappa:.3f} (nan bila jumlah penilai per baris tidak sama).",
           "Acuan umum: alpha >= 0,80 baik; 0,667-0,80 boleh untuk kesimpulan sementara (Krippendorff)."]
    (out_dir / "expert_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("\n".join(md))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Evaluasi rekomendasi peneliti")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default="data")
        p.add_argument("--out", help="folder output")
        p.add_argument("--institution", help="batasi query & kandidat ke institusi (ID OpenAlex)")
        p.add_argument("--min-train-works", type=int, default=2, help="karya latih minimum peneliti query")
        p.add_argument("--min-cand-works", type=int, default=1, help="karya latih minimum kandidat")
        p.add_argument("--max-queries", type=int, default=2000)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--test-years", type=int, default=2, help="panjang periode uji (tahun)")
        p.add_argument("--cutoff", type=int, help="tahun batas latih T (default: tahun maks - test-years)")
        p.add_argument("--half-life", type=float, default=3.0, help="0 = tanpa decay")
        p.add_argument("--alpha", type=float, default=0.5)
        p.add_argument("--gamma", type=float, default=0.3)
        p.add_argument("--params", help="best_params.json dari `sensitivity`")

    p = sub.add_parser("offline", help="evaluasi offline split waktu")
    common(p)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--ablation", action="store_true")
    p.set_defaults(func=cmd_offline)

    p = sub.add_parser("sensitivity", help="grid h/alpha/gamma pada split validasi")
    common(p)
    p.add_argument("--h-grid", default="1,2,3,5,8,inf")
    p.add_argument("--alpha-grid", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    p.add_argument("--gamma-grid", default="0,0.15,0.3,0.5")
    p.add_argument("--metric", default="nDCG@10")
    p.set_defaults(func=cmd_sensitivity)

    p = sub.add_parser("expert-kit", help="lembar penilaian pakar (blind)")
    common(p)
    p.add_argument("--queries", help="CSV berkolom author_id (peneliti acuan)")
    p.add_argument("--n", type=int, default=10, help="jumlah peneliti acuan bila --queries kosong")
    p.add_argument("--min-query-works", type=int, default=3)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--methods", default="teks,graph,hibrida")
    p.set_defaults(func=cmd_expert_kit)

    p = sub.add_parser("expert-score", help="skor penilaian pakar + kesepakatan")
    p.add_argument("--data", default="data")
    p.add_argument("--out")
    p.add_argument("--sheets", nargs="+", required=True, help="CSV lembar yang sudah diisi tiap penilai")
    p.add_argument("--key", help="kunci.csv (default <data>/eval/expert/kunci.csv)")
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_expert_score)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
