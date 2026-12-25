#!/usr/bin/env python3
"""
kgrec.py - Mesin rekomendasi peneliti berbasis Knowledge Graph publikasi (+ baseline teks).

Graph (heterogen):
  (Peneliti)-[:MENULIS]->(Publikasi)-[:MEMBAHAS]->(Topik OpenAlex | Topik ekstraksi)
                         (Publikasi)-[:MENGGUNAKAN_METODE]->(Metode)
                         (Publikasi)-[:MENGGUNAKAN_DATASET]->(Dataset)
                         (Publikasi)-[:MENELITI_OBJEK]->(Objek)
  (Peneliti)-[:MEMINATI {bobot}]->(Entitas)   <- turunan, dihitung di sini

Bobot temporal publikasi p (tahun t_p, tahun acuan T, half-life h tahun):
  w(p) = 0.5 ** ((T - t_p) / h)
Minat peneliti r pada entitas k (tipe tertentu):
  I(r, k) = sum_p  w(p) * bobot(p, k)          untuk p yang ditulis r
  X(r, :) = normalisasi_L2( I(r, :) * idf(k) ),  idf(k) = ln((1+N)/(1+df_k)) + 1

Metode (--method):
  random   : acak (batas bawah)
  populer  : peneliti paling produktif (baseline popularitas)
  teks     : M1  TF-IDF judul+abstrak per peneliti, cosine
  konten   : M2-K meta-path Peneliti-Publikasi-Entitas-Publikasi-Peneliti:
             sum_tipe beta_tipe * cos(X_tipe(a), X_tipe(b))
  sosial   : M2-S Adamic-Adar pada graph co-author (rekan dari rekan)
  graph    : M2  (1-gamma)*mm(konten) + gamma*mm(sosial)
  hibrida  : M3  alpha*graph + (1-alpha)*mm(teks)          [default]
  fastrp   : M4  embedding FastRP (random projection) graph Peneliti-Entitas-Peneliti, cosine
  (mm = normalisasi min-max per query atas kandidat)

Contoh CLI:
  python kgrec.py stats     --data data
  python kgrec.py search    --data data --q "santoso"
  python kgrec.py recommend --data data --author A5000000001 -k 10
  python kgrec.py explain   --data data --a A5000000001 --b A5000000007
  python kgrec.py query     --data data --text "analisis sentimen ulasan aplikasi IndoBERT"
  python kgrec.py similar   --data data --work W4000000001
  python kgrec.py export-interests --data data
"""
import argparse
import hashlib
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from common import ascii_fold, clean_ws, corpus_paths, log, read_csv, to_float, to_int, write_csv

ENTITY_TYPES = ["topik_oa", "topik", "metode", "dataset", "objek"]
TYPE_LABEL = {"topik_oa": "Topik (OpenAlex)", "topik": "Topik", "metode": "Metode",
              "dataset": "Dataset", "objek": "Objek"}
DEFAULT_BETA = {"topik_oa": 1.0, "topik": 1.0, "metode": 1.0, "dataset": 0.5, "objek": 0.5}
METHODS = ["random", "populer", "teks", "konten", "sosial", "graph", "hibrida", "fastrp"]
METHOD_LABEL = {"random": "Acak (batas bawah)", "populer": "Populer (produktivitas)", "teks": "Teks (TF-IDF)",
                "konten": "Graph konten (meta-path)", "sosial": "Rekan dari rekan (Adamic-Adar)",
                "graph": "Graph (konten + sosial)", "hibrida": "Hibrida (graph + teks)", "fastrp": "Embedding FastRP"}
CACHE_VERSION = 5

STOP_ID = set("""ada adalah agar akan antara atas atau bagaimana bagi bahwa baik banyak beberapa
belum berbagai berdasarkan berupa besar bisa dalam dan dapat dari daripada dengan di dilakukan
digunakan diharapkan dimana diperoleh disebut hal hanya harus hasil ia ialah ini itu jika juga
kami kemudian kepada ketika kita lain lebih maka masih melalui memiliki menggunakan menjadi
menunjukkan mereka merupakan metode nilai oleh pada para penelitian perlu sangat saat sampai
satu sebagai sebuah secara sedangkan sehingga sejak selain seperti serta setelah suatu sudah
tahap tanpa telah tentang terdapat terhadap tersebut tidak untuk yaitu yakni yang data sistem
model hasil proses studi analisis tujuan""".split())
STOP_EN = None  # diisi dari sklearn saat dibutuhkan
TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b"


def norm_text(s):
    s = ascii_fold(s or "").lower()
    s = re.sub(r"[^a-z0-9+#.]+", " ", s)
    return f" {clean_ws(s)} "


def rank_key(x):
    """Kunci pengurutan: dibulatkan 6 desimal (-inf tetap) agar urutan seri tidak bergantung derau
    floating point; web/preview_engine.js memakai aturan yang sama."""
    return np.round(np.asarray(x, dtype=np.float64), 6)


def minmax(s, mask):
    """Normalisasi min-max atas kandidat (mask); di luar kandidat = 0."""
    out = np.zeros_like(s, dtype=np.float64)
    if not mask.any():
        return out
    v = s[mask]
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return out
    out[mask] = (v - lo) / (hi - lo)
    return out


def l2_rows(M):
    M = sparse.csr_matrix(M, dtype=np.float64)
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ M


class KG:
    """Knowledge graph publikasi + model rekomendasi. Lihat docstring modul."""

    def __init__(self, data_dir, cutoff=None, ref_year=None, half_life=3.0, beta=None, gamma=0.3,
                 alpha=0.5, text_decay=False, min_df=2, max_df=0.5, seed=42):
        self.data_dir = Path(data_dir)
        self.cutoff = cutoff
        self.half_life = half_life
        self.beta = dict(DEFAULT_BETA, **(beta or {}))
        self.gamma, self.alpha = gamma, alpha
        self.text_decay = text_decay
        self.min_df, self.max_df = min_df, max_df
        self.seed = seed
        self._load()
        if ref_year:
            self.ref_year = ref_year
        elif cutoff:
            self.ref_year = cutoff
        else:
            known = self.years[~np.isnan(self.years)]
            self.ref_year = int(known.max()) if len(known) else 2025
        self._build()

    # ------------------------------------------------------------------ muat
    def _load(self):
        paths = corpus_paths(self.data_dir)
        self.corpus_kind = paths["kind"]
        works = []
        for r in read_csv(paths["works"]):
            y = to_int(r.get("year"))
            if self.cutoff is not None and (y is None or y > self.cutoff):
                continue
            works.append({"work_id": r["work_id"], "title": clean_ws(r.get("title", "")),
                          "abstract": clean_ws(r.get("abstract", "")), "year": y,
                          "venue": r.get("venue") or r.get("source_name", ""), "doi": r.get("doi", ""),
                          "url": r.get("url", ""), "language": r.get("language", "")})
        self.works = works
        self.widx = {w["work_id"]: i for i, w in enumerate(works)}
        self.years = np.array([w["year"] if w["year"] else np.nan for w in works], dtype=float)

        names, inst_count = {}, defaultdict(Counter)
        if paths["authors"].exists():
            for r in read_csv(paths["authors"]):
                names[r["author_id"]] = r.get("name") or r["author_id"]
        rows, cols = [], []
        aidx = {}
        for r in read_csv(paths["authorships"]):
            wi = self.widx.get(r["work_id"])
            if wi is None:
                continue
            a = r["author_id"]
            if a not in aidx:
                aidx[a] = len(aidx)
            rows.append(aidx[a])
            cols.append(wi)
            if a not in names:
                names[a] = r.get("author_name") or r.get("raw_author_name") or a
            for inst in (r.get("institution_ids") or "").split(";"):
                if inst.strip():
                    inst_count[a][inst.strip()] += 1
        self.aidx = aidx
        self.author_ids = [None] * len(aidx)
        for a, i in aidx.items():
            self.author_ids[i] = a
        self.names = [names.get(a, a) for a in self.author_ids]
        self.author_inst = [[i for i, _ in inst_count[a].most_common()] for a in self.author_ids]
        A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(aidx), len(works)))
        A.data[:] = 1.0
        A.sum_duplicates()
        A.data[:] = 1.0
        self.A = A
        self.At = A.T.tocsr()           # publikasi x peneliti (penulis per publikasi)
        self.At.sort_indices()
        self.n_works_author = np.asarray(A.sum(axis=1)).ravel()

        self.inst_names = {}
        inst_file = self.data_dir / "openalex" / "institutions.csv"
        if inst_file.exists():
            self.inst_names = {r["institution_id"]: r["name"] for r in read_csv(inst_file)}

        # entitas per tipe
        self.E, self.ent_ids, self.ent_names, self.ent_aliases = {}, {}, {}, {}
        oa = self.data_dir / "openalex"
        if (oa / "work_topics.csv").exists():
            tnames = {}
            if (oa / "topics.csv").exists():
                tnames = {r["topic_id"]: r["name"] for r in read_csv(oa / "topics.csv")}
            triples = [(r["work_id"], "topik_oa:" + r["topic_id"], to_float(r.get("score"), 1.0))
                       for r in read_csv(oa / "work_topics.csv")]
            self._add_entities("topik_oa", triples,
                               {f"topik_oa:{k}": v for k, v in tnames.items()}, {})
        kgdir = self.data_dir / "kg"
        if (kgdir / "work_entities.csv").exists() and (kgdir / "entities.csv").exists():
            ents = read_csv(kgdir / "entities.csv")
            enames = {e["entity_id"]: e["name"] for e in ents}
            ealias = {e["entity_id"]: [a for a in (e.get("aliases") or "").split(" | ") if a] + [e.get("key", "")]
                      for e in ents}
            by_type = defaultdict(list)
            for r in read_csv(kgdir / "work_entities.csv"):
                by_type[r["type"]].append((r["work_id"], r["entity_id"], to_float(r.get("weight"), 1.0)))
            for t in ("topik", "metode", "dataset", "objek"):
                if by_type.get(t):
                    self._add_entities(t, by_type[t], enames, ealias)
        self.types = [t for t in ENTITY_TYPES if t in self.E]

    def _add_entities(self, t, triples, names, aliases):
        ids, rows, cols, vals = {}, [], [], []
        for wid, eid, wgt in triples:
            wi = self.widx.get(wid)
            if wi is None:
                continue
            if eid not in ids:
                ids[eid] = len(ids)
            rows.append(wi)
            cols.append(ids[eid])
            vals.append(wgt)
        if not ids:
            return
        M = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.works), len(ids)))
        M.sum_duplicates()
        M.sort_indices()
        self.E[t] = M
        order = [None] * len(ids)
        for e, i in ids.items():
            order[i] = e
        self.ent_ids[t] = order
        self.ent_index = getattr(self, "ent_index", {})
        self.ent_index.update({e: (t, i) for e, i in ids.items()})
        self.ent_names[t] = [names.get(e, e.split(":", 1)[-1]) for e in order]
        self.ent_aliases[t] = [aliases.get(e, []) for e in order]

    # ------------------------------------------------------------------ model
    def time_weights(self, half_life=...):
        """Bobot temporal per publikasi. half_life=None -> tanpa decay (semua 1)."""
        h = self.half_life if half_life is ... else half_life
        if not h or h <= 0 or math.isinf(h):
            return np.ones(len(self.works))
        age = np.clip(self.ref_year - self.years, 0, None)
        w = np.power(0.5, age / h)
        w[np.isnan(w)] = 0.5          # tahun tidak diketahui -> bobot moderat
        return w

    def _build(self):
        n_a = len(self.author_ids)
        self.tw = self.time_weights()
        Dw = sparse.diags(self.tw)
        active = max(n_a, 1)
        self.X, self.I, self.idf = {}, {}, {}
        for t in self.types:
            I = (self.A @ Dw @ self.E[t]).tocsr()
            df = np.asarray((I > 0).sum(axis=0)).ravel()
            idf = np.log((1.0 + active) / (1.0 + df)) + 1.0
            I.sort_indices()
            X = l2_rows(I @ sparse.diags(idf))
            X.sort_indices()
            self.I[t] = I
            self.idf[t] = idf
            self.X[t] = X
        # graph co-author
        C = (self.A @ self.A.T).tocsr()
        C.setdiag(0)
        C.eliminate_zeros()
        C.sort_indices()
        self.C = C
        Cb = C.copy()
        Cb.data[:] = 1.0
        self.Cb = Cb
        deg = np.asarray(Cb.sum(axis=1)).ravel()
        self.deg = deg
        self.invlog = 1.0 / np.log(np.maximum(deg, 2))
        self._fastrp = None
        self._Ew = {}
        if not hasattr(self, "_tfidf"):
            self._tfidf = None
            self._R = {}

    def with_params(self, **kw):
        """Salinan model dengan parameter lain (half_life, beta, text_decay, alpha, gamma) tanpa
        membaca ulang CSV. Dipakai untuk ablasi & analisis sensitivitas."""
        import copy
        new = copy.copy(self)
        new.__dict__.pop("_inst_masks", None)
        for k, v in kw.items():
            setattr(new, k, dict(DEFAULT_BETA, **v) if k == "beta" else v)
        new._build()
        return new

    def _text_model(self):
        """(vectorizer, matriks TF-IDF publikasi, matriks teks peneliti)."""
        if self._tfidf is None:
            global STOP_EN
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
            if STOP_EN is None:
                STOP_EN = set(ENGLISH_STOP_WORDS)
            docs = [f"{w['title']} {w['abstract']}" for w in self.works]
            n = len(docs)
            vec = TfidfVectorizer(lowercase=True, token_pattern=TOKEN, stop_words=sorted(STOP_ID | STOP_EN),
                                  min_df=self.min_df if n > 50 else 1, max_df=self.max_df if n > 50 else 1.0,
                                  sublinear_tf=True, dtype=np.float64)
            self._tfidf = (vec, vec.fit_transform(docs).tocsr())
        vec, Wt = self._tfidf
        key = ("decay", self.half_life) if self.text_decay else ("flat",)
        if key not in self._R:
            tw = self.tw if self.text_decay else np.ones(len(self.works))
            self._R[key] = l2_rows(self.A @ sparse.diags(tw) @ Wt)
        return vec, Wt, self._R[key]

    def fastrp(self, dim=256, iteration_weights=(1.0, 1.0, 0.5), normalization_strength=0.0,
               social_weight=None):
        """Embedding FastRP (Chen dkk., 2019) pada graph Peneliti-Entitas (relasi MEMINATI berbobot
        temporal x IDF x beta) + Peneliti-Peneliti (KOLABORASI). Simpul publikasi tidak dipakai
        langsung: lewat publikasi, sinyal entitas bersama tenggelam oleh derau proyeksi acak."""
        social_weight = self.gamma if social_weight is None else social_weight
        key = (dim, tuple(iteration_weights), normalization_strength, social_weight)
        if self._fastrp is not None and self._fastrp[0] == key:
            return self._fastrp[1]
        n_a = len(self.author_ids)
        blocks, off = [], n_a
        for t in self.types:
            W = (self.I[t] @ sparse.diags(self.idf[t])) * self.beta.get(t, 1.0)
            blocks.append((W.tocoo(), off))
            off += W.shape[1]
        n = off
        rows, cols, vals = [], [], []
        for W, c0 in blocks:
            rows += [W.row, W.col + c0]
            cols += [W.col + c0, W.row]
            vals += [W.data, W.data]
        if social_weight:
            C = self.C.tocoo()
            rows.append(C.row)
            cols.append(C.col)
            vals.append(C.data * social_weight)
        M = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        deg = np.asarray(M.sum(axis=1)).ravel()
        P = sparse.diags(1.0 / np.maximum(deg, 1e-12)) @ M
        rng = np.random.default_rng(self.seed)
        s3 = 3.0
        R = rng.choice([-math.sqrt(s3), 0.0, math.sqrt(s3)], size=(n, dim),
                       p=[1 / (2 * s3), 1 - 1 / s3, 1 / (2 * s3)]).astype(np.float32)
        if normalization_strength:
            R *= np.power(np.maximum(deg, 1e-12), normalization_strength)[:, None].astype(np.float32)
        emb = np.zeros((n_a, dim), dtype=np.float32)
        cur = R
        for wgt in iteration_weights:
            cur = (P @ cur).astype(np.float32)
            norms = np.linalg.norm(cur, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            cur = cur / norms
            if wgt:
                emb += wgt * cur[:n_a]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms
        self._fastrp = (key, emb)
        return emb

    # ------------------------------------------------------------------ skor
    def same_name(self, a):
        """Peneliti lain dengan nama ternormalisasi identik dengan a (hampir pasti orang yang sama yang
        tercatat dua kali, mis. ID OpenAlex dan nama dari OAI)."""
        groups = self.__dict__.get("_name_groups")
        if groups is None:
            groups = defaultdict(list)
            for i, n in enumerate(self.names):
                groups[norm_text(n)].append(i)
            self._name_groups = groups
        return [i for i in groups[norm_text(self.names[a])] if i != a]

    def candidate_mask(self, a=None, exclude_coauthors=True, institution=None, min_works=1):
        mask = self.n_works_author >= min_works
        if institution:
            inst = frozenset(institution if isinstance(institution, (list, set, tuple)) else [institution])
            cache = self.__dict__.setdefault("_inst_masks", {})
            if inst not in cache:
                cache[inst] = np.array([bool(inst.intersection(x)) for x in self.author_inst])
            mask &= cache[inst]
        if a is not None:
            mask[a] = False
            mask[self.same_name(a)] = False
            if exclude_coauthors:
                mask[self.C[a].indices] = False
        return mask

    def component_scores(self, a, need):
        """Skor mentah per komponen untuk peneliti indeks a."""
        out = {}
        n_a = len(self.author_ids)
        if "konten" in need:
            s = np.zeros(n_a)
            for t in self.types:
                b = self.beta.get(t, 0.0)
                if b:
                    s += b * (self.X[t] @ self.X[t][a].T).toarray().ravel()
            out["konten"] = s
        if "sosial" in need:
            row = self.Cb[a].multiply(self.invlog[None, :])
            out["sosial"] = (row @ self.Cb).toarray().ravel()
        if "teks" in need:
            R = self._text_model()[2]
            out["teks"] = (R @ R[a].T).toarray().ravel()
        if "fastrp" in need:
            emb = self.fastrp().astype(np.float64)
            out["fastrp"] = emb @ emb[a]
        if "populer" in need:
            out["populer"] = np.log1p(self.n_works_author)
        if "random" in need:
            rng = np.random.default_rng(self.seed + a)
            out["random"] = rng.random(n_a)
        return out

    def compose(self, comp, method, mask, alpha=None, gamma=None):
        """Gabungkan skor komponen menjadi skor sebuah metode (rumus di docstring modul)."""
        alpha = self.alpha if alpha is None else alpha
        gamma = self.gamma if gamma is None else gamma
        if method in comp:
            s = comp[method].astype(np.float64)
        else:
            graph = (1 - gamma) * minmax(comp["konten"], mask) + gamma * minmax(comp["sosial"], mask)
            s = graph if method == "graph" else alpha * graph + (1 - alpha) * minmax(comp["teks"], mask)
        s = np.array(s, dtype=np.float64)
        s[~mask] = -np.inf
        return s

    def scores(self, a, method="hibrida", mask=None, alpha=None, gamma=None):
        if mask is None:
            mask = self.candidate_mask(a)
        comp = self.component_scores(a, needs(method))
        return self.compose(comp, method, mask, alpha, gamma), comp

    @staticmethod
    def top_k(s, k):
        """Indeks k skor tertinggi (skor turun, seri -> indeks naik). Skor dibulatkan 6 desimal
        dulu, sehingga selisih derau floating point tidak menentukan urutan; deterministik, termasuk
        untuk seri di batas peringkat ke-k, dan sama dengan web/preview_engine.js."""
        valid = np.isfinite(s)
        k = min(k, int(valid.sum()))
        if k <= 0:
            return np.array([], dtype=int)
        key = rank_key(s)
        kth = key[np.argpartition(-key, k - 1)[:k]].min()
        better = np.flatnonzero(key > kth)
        ties = np.flatnonzero(key == kth)[:k - len(better)]
        idx = np.concatenate([better, ties])
        return idx[np.lexsort((idx, -key[idx]))]

    # ------------------------------------------------------------------ API
    def author_index(self, author_id):
        if author_id not in self.aidx:
            raise KeyError(f"Peneliti {author_id} tidak ada di graph"
                           + (f" (tidak punya karya <= {self.cutoff})" if self.cutoff else ""))
        return self.aidx[author_id]

    def recommend(self, author_id, k=10, method="hibrida", exclude_coauthors=True, institution=None,
                  alpha=None, gamma=None, explain=False, min_works=1):
        a = self.author_index(author_id)
        mask = self.candidate_mask(a, exclude_coauthors, institution, min_works=min_works)
        s, comp = self.scores(a, method, mask, alpha, gamma)
        out = []
        for b in self.top_k(s, k):
            item = self.author_card(b)
            item["score"] = round(float(s[b]), 4)
            item["components"] = {c: round(float(v[b]), 4) for c, v in comp.items()}
            if explain:
                item["explanation"] = self.explain_idx(a, b)["sentences"]
            out.append(item)
        return out

    def author_card(self, b):
        insts = self.author_inst[b]
        years = self.years[self.A[b].indices]
        years = years[~np.isnan(years)]
        return {"author_id": self.author_ids[b], "name": self.names[b],
                "institution": self.inst_names.get(insts[0], insts[0]) if insts else "",
                "n_works": int(self.n_works_author[b]),
                "last_year": int(years.max()) if len(years) else None,
                "top_entities": self.top_entities(b, per_type=2)}

    def top_entities(self, b, per_type=5):
        out = {}
        for t in self.types:
            row = self.I[t][b]
            if row.nnz == 0:
                continue
            order = np.lexsort((row.indices, -rank_key(row.data)))[:per_type]
            out[t] = [{"entity_id": self.ent_ids[t][row.indices[i]], "name": self.ent_names[t][row.indices[i]],
                       "weight": round(float(row.data[i]), 3)} for i in order]
        return out

    def _entity_works(self, a, t, e):
        """Karya milik peneliti a yang memuat entitas e (tipe t)."""
        works_a = self.A[a].indices
        if not len(works_a):
            return []
        sub = self.E[t][works_a]
        return [w for w, has in zip(works_a, (sub[:, e].toarray().ravel() != 0)) if has]

    def work_entity_matrix(self, t):
        """Vektor entitas per publikasi (bobot IDF tingkat publikasi, dinormalisasi L2)."""
        if t not in self._Ew:
            df = np.asarray((self.E[t] > 0).sum(axis=0)).ravel()
            idf_w = np.log((1.0 + len(self.works)) / (1.0 + df)) + 1.0
            self._Ew[t] = (l2_rows(self.E[t] @ sparse.diags(idf_w)), idf_w)
        return self._Ew[t]

    def explain(self, a_id, b_id, per_type=3, works_per_entity=2):
        return self.explain_idx(self.author_index(a_id), self.author_index(b_id), per_type, works_per_entity)

    def explain_idx(self, a, b, per_type=3, works_per_entity=2):
        shared = {}
        nodes, edges = {}, []

        def add_node(nid, label, kind, **extra):
            if nid not in nodes:
                nodes[nid] = {"id": nid, "label": label, "kind": kind, **extra}

        add_node(self.author_ids[a], self.names[a], "peneliti", role="query")
        add_node(self.author_ids[b], self.names[b], "peneliti", role="kandidat")
        for t in self.types:
            contrib = self.X[t][a].multiply(self.X[t][b]).tocsr()
            if contrib.nnz == 0:
                continue
            order = np.lexsort((contrib.indices, -rank_key(contrib.data)))[:per_type]
            items = []
            for i in order:
                e = contrib.indices[i]
                wa, wb = self._entity_works(a, t, e), self._entity_works(b, t, e)
                ya = [self.works[w]["year"] for w in wa if self.works[w]["year"]]
                yb = [self.works[w]["year"] for w in wb if self.works[w]["year"]]
                eid = self.ent_ids[t][e]
                items.append({"entity_id": eid, "name": self.ent_names[t][e], "type": t,
                              "contribution": round(float(contrib.data[i]) * self.beta.get(t, 1.0), 4),
                              "a_works": len(wa), "b_works": len(wb),
                              "a_last_year": max(ya) if ya else None, "b_last_year": max(yb) if yb else None})
                add_node(eid, self.ent_names[t][e], t)
                for who, ws in ((a, wa), (b, wb)):
                    for w in sorted(ws, key=lambda x: -(self.works[x]["year"] or 0))[:works_per_entity]:
                        wid = self.works[w]["work_id"]
                        add_node(wid, self.works[w]["title"][:80], "publikasi", year=self.works[w]["year"])
                        edges.append({"from": self.author_ids[who], "to": wid, "label": "MENULIS"})
                        edges.append({"from": wid, "to": eid, "label": REL.get(t, "MEMBAHAS")})
            shared[t] = items
        common = self.Cb[a].multiply(self.Cb[b]).tocsr().indices
        co = []
        for z in sorted(common, key=lambda z: -self.invlog[z])[:5]:
            co.append({"author_id": self.author_ids[z], "name": self.names[z],
                       "with_a": int(self.C[a, z]), "with_b": int(self.C[b, z])})
            add_node(self.author_ids[z], self.names[z], "peneliti", role="perantara")
            edges.append({"from": self.author_ids[a], "to": self.author_ids[z], "label": "KOLABORASI"})
            edges.append({"from": self.author_ids[z], "to": self.author_ids[b], "label": "KOLABORASI"})
        seen, uniq_edges = set(), []
        for e in edges:
            k = (e["from"], e["to"], e["label"])
            if k not in seen:
                seen.add(k)
                uniq_edges.append(e)
        return {"a": self.author_ids[a], "b": self.author_ids[b], "shared": shared, "common_coauthors": co,
                "sentences": self.sentences(a, b, shared, co),
                "graph": {"nodes": list(nodes.values()), "edges": uniq_edges}}

    def sentences(self, a, b, shared, co):
        nb = self.names[b]
        out = []

        def names(t, n=2):
            return [x for x in shared.get(t, [])][:n]

        def fmt(items):
            parts = []
            for x in items:
                yrs = []
                if x["a_last_year"]:
                    yrs.append(f"Anda {x['a_last_year']}")
                if x["b_last_year"]:
                    yrs.append(f"{nb.split()[0]} {x['b_last_year']}")
                parts.append(f"**{x['name']}**" + (f" (terakhir: {', '.join(yrs)})" if yrs else ""))
            return " dan ".join(parts)

        topics = names("topik") or names("topik_oa")
        if topics:
            out.append(f"Sama-sama meneliti {fmt(topics)}.")
        if names("metode"):
            out.append(f"Sama-sama memakai metode {fmt(names('metode'))}.")
        if names("dataset"):
            out.append(f"Memakai data yang sama: {fmt(names('dataset', 1))}.")
        if names("objek"):
            out.append(f"Meneliti objek yang sama: {fmt(names('objek', 1))}.")
        if co:
            out.append("Terhubung lewat rekan penulis " + ", ".join(f"**{c['name']}**" for c in co[:2]) + ".")
        if not out:
            out.append("Kemiripan berasal dari kata-kata di judul/abstrak (tidak ada entitas bersama).")
        return out

    # ---- query teks (cold start, mis. mahasiswa baru)
    def _entity_forms(self):
        """Bentuk nama/alias ternormalisasi per entitas (dihitung sekali)."""
        forms = self.__dict__.get("_forms")
        if forms is None:
            forms = {t: [[f for f in {norm_text(x) for x in [name] + aliases} if len(f.strip()) >= 3]
                         for name, aliases in zip(self.ent_names[t], self.ent_aliases[t])] for t in self.types}
            self._forms = forms
        return forms

    def match_entities(self, text):
        """Entitas yang nama/aliasnya muncul utuh (batas kata) di teks."""
        q = norm_text(text)
        found = {}
        for t, per_entity in self._entity_forms().items():
            hits = [i for i, fs in enumerate(per_entity) if any(f in q for f in fs)]
            if hits:
                found[t] = hits
        return found

    def query_text(self, text, k=10, method="hibrida", institution=None, alpha=None, min_works=1):
        alpha = self.alpha if alpha is None else alpha
        mask = self.candidate_mask(None, institution=institution, min_works=min_works)
        matched = self.match_entities(text)
        konten = np.zeros(len(self.author_ids))
        for t, idxs in matched.items():
            q = np.zeros(len(self.ent_ids[t]))
            q[idxs] = self.idf[t][idxs]
            q /= np.linalg.norm(q) or 1.0
            konten += self.beta.get(t, 1.0) * (self.X[t] @ q)
        vec, _, R = self._text_model()
        qv = vec.transform([text])
        teks = (R @ qv.T).toarray().ravel()
        if method == "teks":
            s = teks
        elif method in ("konten", "graph"):
            s = konten
        else:
            s = alpha * minmax(konten, mask) + (1 - alpha) * minmax(teks, mask)
        s = s.astype(float)
        s[~mask] = -np.inf
        out = []
        for b in self.top_k(s, k):
            item = self.author_card(b)
            item["score"] = round(float(s[b]), 4)
            reasons, have_ids = [], []
            for t, idxs in matched.items():
                row = self.I[t][b]
                have = [i for i in idxs if row[0, i] > 0]
                if have:
                    reasons.append(f"{TYPE_LABEL[t]}: " + ", ".join(self.ent_names[t][i] for i in have[:3]))
                    have_ids += [self.ent_ids[t][i] for i in have]
            item["explanation"] = reasons or ["Kemiripan kata dengan judul/abstrak peneliti."]
            item["matched_entities"] = have_ids
            out.append(item)
        return {"matched": {t: [self.ent_names[t][i] for i in idxs] for t, idxs in matched.items()},
                "matched_ids": {t: [{"id": self.ent_ids[t][i], "name": self.ent_names[t][i]} for i in idxs]
                                for t, idxs in matched.items()},
                "results": out}

    # ---- paper serupa (ala "similar work" ResearchRabbit)
    def similar_works(self, work_id=None, text=None, k=10, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        vec, Wt, _ = self._text_model()
        n = len(self.works)
        ent_score = np.zeros(n)
        if work_id is not None:
            wi = self.widx[work_id]
            tv = Wt[wi]
            for t in self.types:
                Ew, _ = self.work_entity_matrix(t)
                ent_score += self.beta.get(t, 1.0) * (Ew @ Ew[wi].T).toarray().ravel()
        else:
            tv = vec.transform([text or ""])
            for t, idxs in self.match_entities(text or "").items():
                Ew, idf_w = self.work_entity_matrix(t)
                q = np.zeros(len(self.ent_ids[t]))
                q[idxs] = idf_w[idxs]
                q /= np.linalg.norm(q) or 1.0
                ent_score += self.beta.get(t, 1.0) * (Ew @ q)
        txt = (Wt @ tv.T).toarray().ravel()
        mask = np.ones(n, dtype=bool)
        if work_id is not None:
            mask[self.widx[work_id]] = False
        s = alpha * minmax(ent_score, mask) + (1 - alpha) * minmax(txt, mask)
        s[~mask] = -np.inf
        res = []
        for w in self.top_k(s, k):
            authors = [self.names[a] for a in self.At[w].indices[:4]]
            res.append({**{k_: self.works[w][k_] for k_ in ("work_id", "title", "year", "venue", "doi", "url")},
                        "authors": authors, "score": round(float(s[w]), 4)})
        return res

    def work_detail(self, work_id):
        w = self.widx[work_id]
        ents = {}
        for t in self.types:
            row = self.E[t][w]
            if row.nnz:
                ents[t] = [{"entity_id": self.ent_ids[t][e], "name": self.ent_names[t][e]} for e in row.indices]
        return {**self.works[w], "abstract": self.works[w]["abstract"][:1500],
                "authors": [{"author_id": self.author_ids[a], "name": self.names[a]} for a in self.At[w].indices],
                "entities": ents}

    def meta(self):
        """Ringkasan untuk antarmuka web (endpoint /api/meta dan pratinjau statis)."""
        return {"stats": self.stats(), "institutions": self.institutions(),
                "methods": [{"id": m, "label": METHOD_LABEL[m]} for m in METHODS if m != "random"],
                "type_labels": TYPE_LABEL,
                "params": {"half_life": self.half_life, "alpha": self.alpha, "gamma": self.gamma,
                           "ref_year": self.ref_year}}

    def institutions(self):
        cnt = Counter(i for insts in self.author_inst for i in insts[:1])
        return [{"id": i, "name": self.inst_names.get(i, i), "n_authors": n} for i, n in cnt.most_common()]

    # ---- profil & eksplorasi graph
    def profile(self, author_id, n_recent=8):
        a = self.author_index(author_id)
        works = sorted(self.A[a].indices, key=lambda w: -(self.works[w]["year"] or 0))
        co = self.C[a]
        order = np.lexsort((co.indices, -co.data))[:10]
        timeline = Counter(self.works[w]["year"] for w in works if self.works[w]["year"])
        return {**self.author_card(a), "top_entities": self.top_entities(a, per_type=6),
                "institutions": [self.inst_names.get(i, i) for i in self.author_inst[a]],
                "recent_works": [{k: self.works[w][k] for k in ("work_id", "title", "year", "venue", "doi")}
                                 for w in works[:n_recent]],
                "coauthors": [{"author_id": self.author_ids[co.indices[i]], "name": self.names[co.indices[i]],
                               "n_shared": int(co.data[i])} for i in order],
                "timeline": [{"year": y, "n": n} for y, n in sorted(timeline.items())]}

    def search_authors(self, q, limit=20, institution=None):
        toks = [t for t in norm_text(q).split() if t]
        if not toks:
            return []
        mask = self.candidate_mask(None, institution=institution)
        hits = []
        for i, name in enumerate(self.names):
            if not mask[i]:
                continue
            n = norm_text(name)
            if all(f" {t}" in n for t in toks):
                hits.append(i)
        hits.sort(key=lambda i: -self.n_works_author[i])
        return [self.author_card(i) for i in hits[:limit]]

    def neighbors(self, node_id, limit=12):
        """Tetangga sebuah node untuk eksplorasi graph (klik-untuk-buka di UI)."""
        nodes, edges = [], []
        if node_id in self.aidx:
            a = self.aidx[node_id]
            for w in sorted(self.A[a].indices, key=lambda w: -(self.works[w]["year"] or 0))[:limit]:
                nodes.append({"id": self.works[w]["work_id"], "label": self.works[w]["title"][:80],
                              "kind": "publikasi", "year": self.works[w]["year"]})
                edges.append({"from": node_id, "to": self.works[w]["work_id"], "label": "MENULIS"})
            co = self.C[a]
            for i in np.lexsort((co.indices, -co.data))[:limit // 2]:
                z = co.indices[i]
                nodes.append({"id": self.author_ids[z], "label": self.names[z], "kind": "peneliti"})
                edges.append({"from": node_id, "to": self.author_ids[z], "label": "KOLABORASI"})
        elif node_id in self.widx:
            w = self.widx[node_id]
            for a in self.At[w].indices:
                nodes.append({"id": self.author_ids[a], "label": self.names[a], "kind": "peneliti"})
                edges.append({"from": self.author_ids[a], "to": node_id, "label": "MENULIS"})
            for t in self.types:
                for e in self.E[t][w].indices:
                    eid = self.ent_ids[t][e]
                    nodes.append({"id": eid, "label": self.ent_names[t][e], "kind": t})
                    edges.append({"from": node_id, "to": eid, "label": REL.get(t, "MEMBAHAS")})
        elif node_id in getattr(self, "ent_index", {}):
            t, e = self.ent_index[node_id]
            col = self.I[t][:, e].tocoo()
            for i in np.lexsort((col.row, -rank_key(col.data)))[:limit]:
                a = col.row[i]
                nodes.append({"id": self.author_ids[a], "label": self.names[a], "kind": "peneliti",
                              "weight": round(float(col.data[i]), 3)})
                edges.append({"from": self.author_ids[a], "to": node_id, "label": "MEMINATI"})
        else:
            raise KeyError(node_id)
        return {"nodes": nodes, "edges": edges}

    # ---- statistik & ekspor
    def stats(self):
        n_a, n_w = self.A.shape
        s = {"peneliti": n_a, "publikasi": n_w, "menulis": int(self.A.nnz),
             "tahun_acuan": self.ref_year, "half_life": self.half_life, "korpus": self.corpus_kind,
             "entitas": {t: len(self.ent_ids[t]) for t in self.types},
             "relasi_entitas": {t: int(self.E[t].nnz) for t in self.types},
             "kolaborasi_pasangan": int(self.C.nnz // 2)}
        # komponen graph heterogen penuh
        n_e = sum(self.E[t].shape[1] for t in self.types)
        n = n_a + n_w + n_e
        rows, cols = [], []
        M = self.A.tocoo()
        rows.append(M.row)
        cols.append(M.col + n_a)
        off = n_a + n_w
        for t in self.types:
            M = self.E[t].tocoo()
            rows.append(M.row + n_a)
            cols.append(M.col + off)
            off += self.E[t].shape[1]
        G = sparse.csr_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(n, n))
        ncomp, labels = connected_components(G, directed=False)
        largest = Counter(labels).most_common(1)[0][1] if n else 0
        s["komponen_graph"] = int(ncomp)
        s["komponen_terbesar_pct"] = round(100 * largest / max(n, 1), 2)
        ncomp_c, lab_c = connected_components(self.C, directed=False)
        sizes = Counter(lab_c)
        s["komponen_coauthor"] = int(ncomp_c)
        s["komponen_coauthor_terbesar_pct"] = round(100 * max(sizes.values()) / max(n_a, 1), 2) if n_a else 0
        deg = self.n_works_author
        s["karya_per_peneliti"] = {"rata2": round(float(deg.mean()), 2) if n_a else 0,
                                   "median": float(np.median(deg)) if n_a else 0,
                                   "maks": int(deg.max()) if n_a else 0,
                                   "peneliti_1_karya_pct": round(100 * float((deg == 1).mean()), 1) if n_a else 0}
        s["rekan_per_peneliti_rata2"] = round(float(self.deg.mean()), 2) if n_a else 0
        return s

    def interests(self, min_weight=0.0):
        """Baris relasi MEMINATI (peneliti -> entitas) untuk impor Neo4j: bobot temporal,
        jumlah karya, dan tahun terakhir peneliti memakai entitas itu."""
        for t in self.types:
            E = self.E[t]
            I = self.I[t]
            for a in range(len(self.author_ids)):
                count, last = Counter(), {}
                for w in self.A[a].indices:
                    y = self.works[w]["year"]
                    for e in E.indices[E.indptr[w]:E.indptr[w + 1]]:
                        count[e] += 1
                        if y and y > last.get(e, 0):
                            last[e] = y
                row = I[a]
                xrow = self.X[t][a]
                xval = dict(zip(xrow.indices, xrow.data))
                for e, v in zip(row.indices, row.data):
                    if v <= min_weight:
                        continue
                    yield {"author_id": self.author_ids[a], "entity_id": self.ent_ids[t][e], "type": t,
                           "weight": round(float(v), 6), "weight_norm": round(float(xval.get(e, 0.0)), 6),
                           "n_works": count[e], "last_year": last.get(e, "")}


def needs(method):
    """Komponen skor yang dibutuhkan sebuah metode."""
    return {"graph": {"konten", "sosial"}, "hibrida": {"konten", "sosial", "teks"}}.get(method, {method})


REL = {"topik_oa": "MEMBAHAS", "topik": "MEMBAHAS", "metode": "MENGGUNAKAN_METODE",
       "dataset": "MENGGUNAKAN_DATASET", "objek": "MENELITI_OBJEK"}


# --------------------------------------------------------------------------- #
# Cache (untuk web app: membangun model sekali)
# --------------------------------------------------------------------------- #
def cache_key(data_dir, **cfg):
    data_dir = Path(data_dir)
    files = []
    for sub in ("merged", "openalex", "kg"):
        d = data_dir / sub
        if d.exists():
            files += sorted(p for p in d.glob("*.csv"))
    sig = [CACHE_VERSION, sorted(cfg.items())] + [(p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in files]
    return hashlib.sha1(json.dumps(sig, default=str).encode()).hexdigest()[:16]


def load_model(data_dir, use_cache=True, **cfg):
    data_dir = Path(data_dir)
    path = data_dir / "kg" / "cache" / f"model_{cache_key(data_dir, **cfg)}.pkl"
    if use_cache and path.exists():
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:  # noqa: BLE001 - cache rusak/beda versi: bangun ulang
            pass
    kg = KG(data_dir, **cfg)
    kg._text_model()
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("model_*.pkl"):
            old.unlink(missing_ok=True)
        with open(path, "wb") as f:
            pickle.dump(kg, f, protocol=pickle.HIGHEST_PROTOCOL)
    return kg


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def print_recs(recs):
    for i, r in enumerate(recs, 1):
        ents = "; ".join(f"{TYPE_LABEL[t]}: " + ", ".join(e["name"] for e in es)
                         for t, es in r.get("top_entities", {}).items())
        log(f"{i:>2}. {r['name']} ({r['author_id']}) skor={r['score']:.3f}  karya={r['n_works']}  {r['institution']}")
        if ents:
            log(f"     {ents}")
        for s in r.get("explanation", []):
            log(f"     - {s.replace('**', '')}")


def model_from_args(args):
    cfg = {"half_life": None if args.half_life <= 0 else args.half_life, "alpha": args.alpha,
           "gamma": args.gamma}
    return load_model(args.data, use_cache=not args.no_cache, **cfg)


def main():
    ap = argparse.ArgumentParser(description="Rekomendasi peneliti berbasis Knowledge Graph")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default="data")
        p.add_argument("--half-life", type=float, default=3.0, help="tahun; 0 = tanpa bobot waktu")
        p.add_argument("--alpha", type=float, default=0.5, help="bobot graph di hibrida")
        p.add_argument("--gamma", type=float, default=0.3, help="bobot sosial di graph")
        p.add_argument("--no-cache", action="store_true")

    p = sub.add_parser("stats", help="statistik graph (BAB IV)")
    common(p)
    p = sub.add_parser("search", help="cari peneliti berdasarkan nama")
    common(p)
    p.add_argument("--q", required=True)
    p = sub.add_parser("recommend", help="rekomendasi kolaborator untuk seorang peneliti")
    common(p)
    p.add_argument("--author", required=True)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--method", choices=METHODS, default="hibrida")
    p.add_argument("--institution", help="batasi kandidat ke institusi (ID OpenAlex)")
    p.add_argument("--include-coauthors", action="store_true", help="jangan buang rekan lama")
    p = sub.add_parser("explain", help="jelaskan kenapa b direkomendasikan untuk a")
    common(p)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = sub.add_parser("query", help="rekomendasi dari teks topik/abstrak (cold start)")
    common(p)
    p.add_argument("--text", required=True)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--institution")
    p = sub.add_parser("similar", help="publikasi serupa (dari ID karya atau teks)")
    common(p)
    p.add_argument("--work")
    p.add_argument("--text")
    p.add_argument("-k", type=int, default=10)
    p = sub.add_parser("export-interests", help="tulis relasi MEMINATI ke data/kg/interests.csv")
    common(p)
    args = ap.parse_args()

    kg = model_from_args(args)
    if args.cmd == "stats":
        s = kg.stats()
        log(json.dumps(s, indent=2, ensure_ascii=False))
        (Path(args.data) / "kg").mkdir(parents=True, exist_ok=True)
        (Path(args.data) / "kg" / "graph_stats.json").write_text(json.dumps(s, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")
    elif args.cmd == "search":
        for r in kg.search_authors(args.q):
            log(f"{r['author_id']:<16} {r['name']:<35} karya={r['n_works']:<4} {r['institution']}")
    elif args.cmd == "recommend":
        card = kg.author_card(kg.author_index(args.author))
        log(f"Rekomendasi untuk {card['name']} ({args.author}), metode={args.method}:\n")
        print_recs(kg.recommend(args.author, args.k, args.method, not args.include_coauthors,
                                args.institution, explain=True))
    elif args.cmd == "explain":
        e = kg.explain(args.a, args.b)
        for s in e["sentences"]:
            log("- " + s.replace("**", ""))
        log(json.dumps(e["shared"], indent=1, ensure_ascii=False))
    elif args.cmd == "query":
        res = kg.query_text(args.text, args.k, institution=args.institution)
        log("Entitas dikenali: " + json.dumps(res["matched"], ensure_ascii=False))
        print_recs(res["results"])
    elif args.cmd == "similar":
        if not (args.work or args.text):
            raise SystemExit("[ERROR] isi --work atau --text")
        for r in kg.similar_works(args.work, args.text, args.k):
            log(f"{r['score']:.3f}  {r['year']}  {r['title'][:90]}  ({', '.join(r['authors'][:2])})")
    elif args.cmd == "export-interests":
        out = Path(args.data) / "kg" / "interests.csv"
        n = write_csv(out, kg.interests(),
                      ["author_id", "entity_id", "type", "weight", "weight_norm", "n_works", "last_year"])
        log(f"{n:,} relasi MEMINATI (half-life={kg.half_life}, tahun acuan={kg.ref_year}) -> {out}")


if __name__ == "__main__":
    main()
