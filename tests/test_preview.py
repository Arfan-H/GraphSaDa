"""Uji pratinjau statis: mesin JavaScript (web/preview_engine.js) harus memberi hasil yang sama
dengan kgrec.py. Dijalankan dengan Node.js; dilewati bila `node` tidak tersedia."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT
from kgrec import KG

sys.path.insert(0, str(ROOT / "tools"))
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="node tidak tersedia")
METHODS = ["populer", "teks", "konten", "sosial", "graph", "hibrida", "fastrp"]

RUNNER = r"""
const fs = require("fs");
const E = require(process.argv[2]);
E.setup(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const reqs = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
const out = reqs.map((r) => {
  try { return { ok: E[r.fn](...r.args) }; } catch (e) { return { error: String(e.message) }; }
});
fs.writeFileSync(process.argv[5], JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def setup(syn_data, tmp_path_factory):
    import export_preview
    kg = KG(syn_data)
    d = tmp_path_factory.mktemp("preview")
    (d / "data.json").write_text(json.dumps(export_preview.build_bundle(kg)), encoding="utf-8")
    (d / "runner.js").write_text(RUNNER, encoding="utf-8")

    def js(calls):
        (d / "req.json").write_text(json.dumps(calls), encoding="utf-8")
        subprocess.run([NODE, str(d / "runner.js"), str(ROOT / "web" / "preview_engine.js"), str(d / "data.json"),
                        str(d / "req.json"), str(d / "res.json")], check=True)
        return json.loads((d / "res.json").read_text(encoding="utf-8"))
    return kg, js


def pick_authors(kg, n=10):
    order = np.argsort(-kg.n_works_author, kind="stable")
    busy = [kg.author_ids[i] for i in order[:n // 2]]
    rng = np.random.default_rng(3)
    rest = [kg.author_ids[i] for i in rng.choice(len(kg.author_ids), n - len(busy), replace=False)]
    return busy + rest


def same_recs(py, js):
    assert [r["author_id"] for r in py] == [r["author_id"] for r in js]
    for p, j in zip(py, js):
        assert abs(p["score"] - j["score"]) <= 2e-4
        assert p["explanation"] == j["explanation"]
        assert p["top_entities"].keys() == j["top_entities"].keys()


def test_recommend_all_methods(setup):
    kg, js = setup
    calls, expect = [], []
    for a in pick_authors(kg):
        for m in METHODS:
            for mw in (1, 2):
                calls.append({"fn": "recommend", "args": [a, 10, m, None, False, kg.alpha, kg.gamma, mw]})
                expect.append(kg.recommend(a, 10, m, True, None, explain=True, min_works=mw))
        calls.append({"fn": "recommend", "args": [a, 10, "hibrida", None, True, kg.alpha, kg.gamma, 1]})
        expect.append(kg.recommend(a, 10, "hibrida", False, None, explain=True))
        inst = (kg.author_inst[kg.aidx[a]] or [None])[0]
        if inst:
            calls.append({"fn": "recommend", "args": [a, 10, "graph", inst, False, kg.alpha, kg.gamma, 1]})
            expect.append(kg.recommend(a, 10, "graph", True, inst, explain=True))
    got = js(calls)
    for c, e, g in zip(calls, expect, got):
        assert "ok" in g, (c, g)
        same_recs(e, g["ok"])


def test_explain_profile_search(setup):
    kg, js = setup
    authors = pick_authors(kg, 6)
    calls, expect = [], []
    for a in authors:
        b = kg.recommend(a, 1, "konten")[0]["author_id"]
        calls.append({"fn": "explainIdx", "args": [kg.aidx[a], kg.aidx[b], 2, 1]})
        expect.append(("explain", kg.explain(a, b, 2, 1)))
        calls.append({"fn": "profile", "args": [a]})
        expect.append(("profile", kg.profile(a)))
    for q in ("nur", "ra", "santoso wijaya", "x"):
        calls.append({"fn": "search", "args": [q, 20, None]})
        expect.append(("search", kg.search_authors(q, 20)))
    for (kind, e), g in zip(expect, js(calls)):
        g = g["ok"]
        if kind == "explain":
            assert e["sentences"] == g["sentences"]
            assert {t: [x["entity_id"] for x in v] for t, v in e["shared"].items()} == \
                   {t: [x["entity_id"] for x in v] for t, v in g["shared"].items()}
            assert [n["id"] for n in e["graph"]["nodes"]] == [n["id"] for n in g["graph"]["nodes"]]
            assert e["graph"]["edges"] == g["graph"]["edges"]
            assert e["common_coauthors"] == g["common_coauthors"]
        elif kind == "profile":
            for key in ("author_id", "name", "institution", "n_works", "last_year", "institutions",
                        "recent_works", "coauthors", "timeline"):
                assert e[key] == g[key], key
            for t, items in e["top_entities"].items():
                assert [x["entity_id"] for x in items] == [x["entity_id"] for x in g["top_entities"][t]]
        else:
            assert [r["author_id"] for r in e] == [r["author_id"] for r in g]


def test_text_query_similar_neighbors_work(setup):
    kg, js = setup
    texts = ["Analisis sentimen ulasan aplikasi menggunakan IndoBERT dan data Twitter",
             "deteksi objek kendaraan dengan YOLO pada rekaman CCTV",
             "peramalan harga cabai", "topik yang tidak dikenal sama sekali"]
    calls, expect = [], []
    for t in texts:
        for mw in (1, 2):
            calls.append({"fn": "queryText", "args": [t, 10, None, kg.alpha, mw]})
            expect.append(("query", kg.query_text(t, 10, min_works=mw)))
        calls.append({"fn": "similarWorks", "args": [None, t, 8, kg.alpha]})
        expect.append(("similar", kg.similar_works(text=t, k=8)))
    a = pick_authors(kg, 2)[0]
    w = kg.works[kg.A[kg.aidx[a]].indices[0]]["work_id"]
    e = kg.ent_ids["metode"][0]
    calls.append({"fn": "similarWorks", "args": [w, None, 8, kg.alpha]})
    expect.append(("similar", kg.similar_works(work_id=w, k=8)))
    for node in (a, w, e):
        calls.append({"fn": "neighbors", "args": [node, 12]})
        expect.append(("neighbors", kg.neighbors(node, 12)))
    calls.append({"fn": "workDetail", "args": [w]})
    expect.append(("work", kg.work_detail(w)))
    for (kind, ex), g in zip(expect, js(calls)):
        g = g["ok"]
        if kind == "query":
            assert ex["matched"] == g["matched"]
            same = [(r["author_id"], r["explanation"], r["matched_entities"]) for r in ex["results"]]
            assert same == [(r["author_id"], r["explanation"], r["matched_entities"]) for r in g["results"]]
        elif kind == "similar":
            assert [(r["work_id"], r["authors"]) for r in ex] == [(r["work_id"], r["authors"]) for r in g]
        elif kind == "neighbors":
            assert ex["edges"] == g["edges"]
            assert [n["id"] for n in ex["nodes"]] == [n["id"] for n in g["nodes"]]
        else:
            assert ex["authors"] == g["authors"] and ex["entities"] == g["entities"]
            assert ex["abstract"] == g["abstract"] and ex["title"] == g["title"]
