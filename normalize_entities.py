#!/usr/bin/env python3
"""
normalize_entities.py - Normalisasi & entity resolution hasil ekstraksi supaya graph tidak
terpecah ("CNN", "Convolutional Neural Network", "jaringan saraf konvolusional" -> 1 node).

Input : data/extract/mentions.csv (extract_llm.py flatten)
Output: data/kg/entities.csv            entity_id, type, name, key, n_works, aliases, ...
        data/kg/work_entities.csv       work_id, entity_id, type, weight, rank
        data/kg/normalization_review.csv  klaster hasil penggabungan (untuk dicek manual)
        data/kg/normalization_report.txt  angka sebelum/sesudah (BAB IV 4.3)

Tahapan (berurutan, semuanya per tipe entitas):
  1. kunci dasar  : nama kanonik (canonical_en dari LLM) -> huruf kecil, ASCII, tanda baca,
                    awalan/akhiran generik ("metode", "algorithm", "classifier"), ejaan UK->US
  2. jamak & rapat: "machines" -> "machine" bila bentuk tunggalnya ada di korpus; kunci tanpa
                    spasi/tanda hubung/titik ("k-means" = "kmeans", "c4.5" = "c45")
  3. kamus        : alias di kamus_entitas.json -> nama baku (controlled vocabulary)
  4. singkatan    : "svm" -> "support vector machine" bila ekspansi dominan (>= 70%) di korpus
  5. fuzzy        : cosine char (2,3)-gram >= --threshold (default 0,88) di dalam blok
                    4 huruf awal; tidak digabung bila angka berbeda (yolov5 vs yolov8) atau
                    kunci terlalu pendek (< 6 karakter)
  6. override     : data/kg/entity_overrides.csv (type, dari, ke) dari pengecekan manual
  7. stoplist     : data/kg/entity_stoplist.csv (type, key) -> entitas generik dibuang

Contoh:
  python normalize_entities.py --data data
  python normalize_entities.py --data data --threshold 0.92 --no-kamus   # lebih konservatif
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from common import ascii_fold, clean_ws, log, read_csv, slugify, write_csv

TYPES = ["topik", "metode", "dataset", "objek"]
LEAD = re.compile(r"^(?:(?:metode|algoritma|teknik|pendekatan|model|the|a|an|method of|use of)\s+)+")
TRAIL = re.compile(r"(?:\s+(?:method|methods|algorithm|algorithms|approach|technique|techniques|classifier))+$")
SPELL = {"neighbour": "neighbor", "neighbours": "neighbors", "modelling": "modeling",
         "optimisation": "optimization", "visualisation": "visualization", "colour": "color",
         "behaviour": "behavior", "analyse": "analyze", "organisation": "organization"}
NO_SINGULAR = {"series", "species", "news", "analysis", "basis", "diagnosis", "physics", "statistics",
               "mathematics", "economics", "logistics", "analytics", "genetics", "robotics", "ethics",
               "bayes", "means", "medoids", "sales", "gas", "bus", "covid", "mass", "class", "process",
               "business", "access", "loss", "glass", "status", "virus", "corpus", "census", "focus",
               "kmeans", "kmedoids", "cifar", "aids", "msmes", "smes", "moora", "topsis"}
ACR_PAREN = re.compile(r"^(.*?)\s*\(\s*([A-Za-z][A-Za-z0-9\-]{1,9})\s*\)\s*$")
DEFAULT_STOP = {
    "*": ["data", "dataset", "datasets", "method", "model", "algorithm", "system", "analysis", "research",
          "study", "application", "approach", "technique", "process", "result", "performance", "accuracy",
          "evaluation", "implementation", "penelitian", "metode", "sistem"],
    "metode": ["machine learning", "deep learning", "data mining", "artificial intelligence",
               "classification", "clustering", "regression", "prediction", "statistical analysis"],
    "topik": ["data science", "artificial intelligence", "information technology"],
}


def singular_candidates(key):
    """Kemungkinan bentuk tunggal sebuah kunci (kata terakhir). Dipakai berbasis data: hanya
    digabung bila bentuk tunggal itu memang muncul di korpus (mis. 'svms' tidak, 'movielens' aman)."""
    toks = key.split()
    if not toks:
        return []
    last = toks[-1]
    if last in NO_SINGULAR or len(last) <= 3 or not last.isalpha() or not last.endswith("s"):
        return []
    cands = []
    if last.endswith("ies"):
        cands.append(last[:-3] + "y")
    if last.endswith("ses"):
        cands.append(last[:-2] + "is")         # analyses -> analysis
    if not last.endswith(("ss", "us", "is")):
        cands.append(last[:-1])
    return [" ".join(toks[:-1] + [c]) for c in cands]


def base_key(s):
    """Kunci dasar sebuah nama entitas."""
    s = ascii_fold(s or "").lower().replace("&", " and ")
    s = re.sub(r"\([^)]*\)", " ", s)                      # isi kurung (singkatan) ditangani terpisah
    s = re.sub(r"[^a-z0-9+#.\- ]+", " ", s)
    s = re.sub(r"(?<![a-z0-9])[.\-]|[.\-](?![a-z0-9])", " ", s)   # titik/tanda hubung lepas
    s = s.replace("-", " ")
    s = clean_ws(s)
    s = LEAD.sub("", s)
    s = TRAIL.sub("", s) or s
    return " ".join(SPELL.get(t, t) for t in s.split())


def compact(key):
    return re.sub(r"[\s.\-]+", "", key)


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
        return ra != rb


def load_kamus(path):
    index = {t: {} for t in TYPES}
    if not path or not Path(path).exists():
        return index
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    for t in TYPES:
        for e in vocab.get(t, []):
            canon = base_key(e["canonical"])
            for a in [e["canonical"]] + e.get("aliases", []) + ([e["acronym"]] if e.get("acronym") else []):
                index[t].setdefault(base_key(a), canon)
    return index


def fuzzy_pairs(keys, threshold):
    """Pasangan kunci mirip di dalam blok 4 huruf awal (cosine vektor char n-gram)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    blocks = defaultdict(list)
    for k in keys:
        if len(k) >= 6:
            blocks[compact(k)[:4]].append(k)
    out = []
    for block in blocks.values():
        if len(block) < 2:
            continue
        # tanpa IDF: blok kecil membuat IDF tidak stabil; (2,3)-gram memisahkan varian tulis
        # (0,89-0,96) dari entitas berbeda (<= 0,79) paling baik pada uji kami
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), use_idf=False)
        X = vec.fit_transform(block)
        S = (X @ X.T).tocoo()
        for i, j, v in zip(S.row, S.col, S.data):
            if i < j and v >= threshold:
                a, b = block[i], block[j]
                if re.findall(r"\d+", a) != re.findall(r"\d+", b):
                    continue
                out.append((a, b, float(v)))
    return out


def components_stats(work_ent):
    """work_ent: dict work_id -> set(entity). Hitung keterhubungan graph bipartit karya-entitas."""
    works = [w for w, es in work_ent.items() if es]
    if not works:
        return {"works_with_entity": 0, "works_sharing": 0, "components": 0, "largest_pct": 0.0}
    ents = sorted({e for w in works for e in work_ent[w]})
    eidx = {e: i for i, e in enumerate(ents)}
    rows, cols = [], []
    for wi, w in enumerate(works):
        for e in work_ent[w]:
            rows.append(wi)
            cols.append(len(works) + eidx[e])
    n = len(works) + len(ents)
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    work_labels = labels[:len(works)]
    counts = Counter(work_labels)
    df = Counter(e for w in works for e in work_ent[w])
    sharing = sum(1 for w in works if any(df[e] > 1 for e in work_ent[w]))
    return {"works_with_entity": len(works), "works_sharing": sharing,
            "components": len(counts), "largest_pct": 100 * max(counts.values()) / len(works)}


def main():
    ap = argparse.ArgumentParser(description="Normalisasi & entity resolution hasil ekstraksi")
    ap.add_argument("--data", default="data")
    ap.add_argument("--mentions", help="default <data>/extract/mentions.csv")
    ap.add_argument("--threshold", type=float, default=0.88, help="ambang kemiripan fuzzy (default 0.88)")
    ap.add_argument("--acronym-share", type=float, default=0.7,
                    help="porsi minimum ekspansi dominan sebuah singkatan (default 0.7)")
    ap.add_argument("--kamus", default=str(Path(__file__).resolve().parent / "kamus_entitas.json"))
    ap.add_argument("--no-kamus", action="store_true", help="jangan pakai kamus sebagai vocabulary baku")
    ap.add_argument("--no-fuzzy", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    kg = data / "kg"
    kg.mkdir(parents=True, exist_ok=True)
    mentions = read_csv(args.mentions or data / "extract" / "mentions.csv")
    if not mentions:
        raise SystemExit("[ERROR] mentions.csv kosong. Jalankan extract_llm.py flatten dulu.")

    over_path, stop_path = kg / "entity_overrides.csv", kg / "entity_stoplist.csv"
    if not over_path.exists():
        write_csv(over_path, [], ["type", "dari", "ke"])
    if not stop_path.exists():
        write_csv(stop_path, [{"type": t, "key": k} for t, ks in DEFAULT_STOP.items() for k in ks],
                  ["type", "key"])
        log(f"[INFO] Stoplist default dibuat: {stop_path} (boleh diedit)")
    overrides = [(r["type"], base_key(r["dari"]), base_key(r["ke"])) for r in read_csv(over_path)
                 if r.get("dari") and r.get("ke")]
    stop = defaultdict(set)
    for r in read_csv(stop_path):
        if r.get("key"):
            stop[r.get("type") or "*"].add(base_key(r["key"]))
    kamus = load_kamus(None if args.no_kamus else args.kamus)

    # ── kunci per mention ────────────────────────────────────────────────
    mention_key = []                         # (row, type, key)
    raw_work_ent = {t: defaultdict(set) for t in TYPES}
    key_count = {t: Counter() for t in TYPES}
    acr_map = {t: defaultdict(Counter) for t in TYPES}
    texts = {t: defaultdict(Counter) for t in TYPES}
    acrs = {t: defaultdict(Counter) for t in TYPES}
    for r in mentions:
        t = r["type"]
        if t not in TYPES:
            continue
        text = clean_ws(r.get("text", ""))
        canon = clean_ws(r.get("canonical_en", ""))
        key = base_key(canon or text)
        if not key:
            continue
        raw_work_ent[t][r["work_id"]].add(ascii_fold(text).lower() or key)
        mention_key.append((r, t, key))
        key_count[t][key] += 1
        texts[t][key][re.sub(r"\s*\([^)]*\)\s*", " ", text).strip()] += 1
        acr = clean_ws(r.get("acronym", ""))
        m = ACR_PAREN.match(text)
        if m and not acr:
            acr = m.group(2)
        if acr:
            acrs[t][key][acr] += 1
            a_key = base_key(acr)
            if a_key and a_key != key:
                acr_map[t][a_key][key] += 1

    # ── penggabungan per tipe ────────────────────────────────────────────
    cluster_of = {}
    review_rows, ent_rows, how_count = [], [], Counter()
    for t in TYPES:
        keys = list(key_count[t])
        uf = UF()
        how = {}
        for k in keys:
            uf.find(k)
        # 2a. jamak -> tunggal (hanya bila bentuk tunggal ada di korpus)
        for k in keys:
            for s in singular_candidates(k):
                if s in key_count[t] and uf.union(s, k):
                    how[k] = "plural"
                    how_count["plural"] += 1
                    break
        # 2b. kunci rapat
        by_compact = defaultdict(list)
        for k in keys:
            by_compact[compact(k)].append(k)
        for group in by_compact.values():
            for k in group[1:]:
                if uf.union(group[0], k):
                    how[k] = "compact"
                    how_count["compact"] += 1
        # 3. kamus
        for k in keys:
            c = kamus[t].get(k)
            if c and c != k:
                uf.find(c)
                if uf.union(c, k):
                    how[k] = "kamus"
                    how_count["kamus"] += 1
        # 4. singkatan
        for a_key, exps in acr_map[t].items():
            if a_key not in key_count[t]:
                continue
            exp, n = exps.most_common(1)[0]
            if n / sum(exps.values()) >= args.acronym_share and uf.union(exp, a_key):
                how[a_key] = "acronym"
                how_count["acronym"] += 1
        # 5. fuzzy
        sims = {}
        if not args.no_fuzzy:
            for a, b, v in fuzzy_pairs(keys, args.threshold):
                if uf.union(a, b):
                    how[b] = "fuzzy"
                    sims[b] = v
                    how_count["fuzzy"] += 1
        # 6. override
        for ot, dari, ke in overrides:
            if ot in (t, "*") and dari in key_count[t]:
                uf.find(ke)
                if uf.union(ke, dari):
                    how[dari] = "override"
                    how_count["override"] += 1
        # klaster -> entitas (anggota = kunci mention + nama baku kamus/override yang jadi tujuan)
        members = defaultdict(list)
        for k in list(uf.p):
            members[uf.find(k)].append(k)
        for root, all_ks in members.items():
            ks = [k for k in all_ks if k in key_count[t]]
            if not ks:
                continue
            mention_n = sum(key_count[t][k] for k in ks)
            targets = [k for k in all_ks if k not in key_count[t]]       # nama baku dari kamus/override
            kamus_keys = [k for k in all_ks if kamus[t].get(k) == k or k in targets]
            acronym_keys = {k for k in ks if k in acr_map[t]}
            plural_keys = {k for k in ks if any(s in all_ks for s in singular_candidates(k))}
            cand = [k for k in ks if k not in acronym_keys] or ks
            rep = max(kamus_keys, key=lambda k: key_count[t][k]) if kamus_keys else max(
                cand, key=lambda k: (key_count[t][k], k not in plural_keys, k.count(" "), -len(k), k))
            if rep in stop[t] or rep in stop["*"]:
                for k in ks:
                    cluster_of[(t, k)] = None
                how_count["stoplist"] += 1
                continue
            disp_counter = Counter()
            for k in ks:
                for txt, c in texts[t][k].items():
                    if base_key(txt) == rep:
                        disp_counter[txt] += c
            name = disp_counter.most_common(1)[0][0] if disp_counter else rep
            if name.isupper() and " " in name:      # judul kapital semua -> pakai kunci
                name = rep
            if name.islower():                        # "app reviews" -> "App reviews"
                name = name[0].upper() + name[1:]
            acronym = Counter()
            for k in ks:
                acronym.update(acrs[t][k])
            eid = f"{t}:{slugify(rep)}"
            for k in ks:
                cluster_of[(t, k)] = eid
            alias_counter = Counter()
            for k in ks:
                alias_counter.update(texts[t][k])
            ent_rows.append({"entity_id": eid, "type": t, "name": name, "key": rep,
                             "acronym": acronym.most_common(1)[0][0] if acronym else "",
                             "n_mentions": mention_n, "n_keys": len(ks),
                             "aliases": " | ".join(a for a, _ in alias_counter.most_common(10))})
            if len(ks) > 1:
                review_rows.append({"type": t, "entity_id": eid, "name": name, "n_keys": len(ks),
                                    "n_mentions": mention_n,
                                    "members": " | ".join(f"{k} [{how.get(k, 'rep')}"
                                                          + (f" {sims[k]:.2f}" if k in sims else "") + "]"
                                                          for k in sorted(ks, key=lambda x: -key_count[t][x]))})

    # ── relasi karya-entitas ─────────────────────────────────────────────
    we = {}
    for r, t, key in mention_key:
        eid = cluster_of.get((t, key))
        if not eid:
            continue
        k = (r["work_id"], eid)
        rank = int(r.get("rank") or 1)
        if k not in we or rank < we[k]["rank"]:
            we[k] = {"work_id": r["work_id"], "entity_id": eid, "type": t, "weight": 1.0, "rank": rank}
    n_works = Counter(v["entity_id"] for v in we.values())
    for e in ent_rows:
        e["n_works"] = n_works.get(e["entity_id"], 0)
    ent_rows.sort(key=lambda e: (e["type"], -e["n_works"], e["name"]))
    review_rows.sort(key=lambda r: (r["type"], -r["n_mentions"]))

    write_csv(kg / "entities.csv", ent_rows,
              ["entity_id", "type", "name", "key", "acronym", "n_works", "n_mentions", "n_keys", "aliases"])
    write_csv(kg / "work_entities.csv", we.values(), ["work_id", "entity_id", "type", "weight", "rank"])
    write_csv(kg / "normalization_review.csv", review_rows,
              ["type", "entity_id", "name", "n_keys", "n_mentions", "members"], excel=True)

    # ── laporan ──────────────────────────────────────────────────────────
    after_work_ent = {t: defaultdict(set) for t in TYPES}
    for v in we.values():
        after_work_ent[v["type"]][v["work_id"]].add(v["entity_id"])
    lines = ["LAPORAN NORMALISASI ENTITAS", "=" * 60,
             f"Mention dibaca: {len(mention_key):,}   ambang fuzzy: {args.threshold}   "
             f"kamus: {'tidak' if args.no_kamus else 'ya'}", "",
             f"{'tipe':<8} {'teks unik':>10} {'kunci':>8} {'entitas':>8} {'singleton':>10} "
             f"{'karya berbagi (sblm->ssdh)':>28} {'komponen (sblm->ssdh)':>24}"]
    for t in TYPES:
        raw_unique = len({e for es in raw_work_ent[t].values() for e in es})
        ents_t = [e for e in ent_rows if e["type"] == t]
        singles = sum(1 for e in ents_t if e["n_works"] == 1)
        b = components_stats(raw_work_ent[t])
        a = components_stats(after_work_ent[t])
        lines.append(f"{t:<8} {raw_unique:>10,} {len(key_count[t]):>8,} {len(ents_t):>8,} "
                     f"{100 * singles / max(len(ents_t), 1):>9.1f}% "
                     f"{b['works_sharing']:>12,} -> {a['works_sharing']:<12,} "
                     f"{b['components']:>9,} -> {a['components']:<9,}")
    lines += ["", "Penggabungan per cara: " + ", ".join(f"{k}={v:,}" for k, v in how_count.most_common()), "",
              "Keterangan:",
              "- teks unik  : variasi tulisan apa adanya (tanpa normalisasi apa pun)",
              "- kunci      : setelah normalisasi string dasar (langkah 1)",
              "- entitas    : node akhir setelah semua penggabungan",
              "- karya berbagi: karya yang punya >= 1 entitas yang juga muncul di karya lain",
              "- komponen   : jumlah komponen terhubung graph bipartit karya-entitas (makin sedikit = "
              "makin terhubung)",
              "Cek normalization_review.csv (klaster gabungan); koreksi lewat entity_overrides.csv / "
              "entity_stoplist.csv lalu jalankan ulang."]
    (kg / "normalization_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        log(line)
    log(f"\nTersimpan: {kg}/entities.csv ({len(ent_rows):,}), work_entities.csv ({len(we):,}), "
        "normalization_review.csv, normalization_report.txt")


if __name__ == "__main__":
    main()
