"""Uji kgrec.py (model rekomendasi) dan evaluate.py (metrik & protokol)."""
import json

import numpy as np
import pytest

from conftest import run
from evaluate import fleiss_kappa, krippendorff_alpha_interval, rank_metrics
from kgrec import KG, METHODS, load_model, minmax


@pytest.fixture(scope="module")
def kg(syn_data):
    return KG(syn_data)


def busiest(kg):
    return kg.author_ids[int(np.argmax(kg.n_works_author))]


def test_temporal_weights(kg):
    tw = kg.time_weights(2.0)
    i_new = int(np.nanargmax(kg.years))
    i_old = int(np.nanargmin(kg.years))
    assert tw[i_new] == pytest.approx(0.5 ** ((kg.ref_year - kg.years[i_new]) / 2.0))
    assert tw[i_old] < tw[i_new]
    assert np.all(kg.time_weights(None) == 1.0)


@pytest.mark.parametrize("method", METHODS)
def test_recommend_excludes_self_and_coauthors(kg, method):
    a_id = busiest(kg)
    a = kg.aidx[a_id]
    recs = kg.recommend(a_id, k=10, method=method)
    ids = [r["author_id"] for r in recs]
    co = {kg.author_ids[z] for z in kg.C[a].indices}
    assert a_id not in ids and not (co & set(ids))
    assert len(ids) == len(set(ids)) == 10
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_is_convex_combination(kg):
    a = kg.aidx[busiest(kg)]
    mask = kg.candidate_mask(a)
    comp = kg.component_scores(a, {"konten", "sosial", "teks"})
    s1 = kg.compose(comp, "hibrida", mask, alpha=1.0, gamma=0.0)
    s0 = kg.compose(comp, "hibrida", mask, alpha=0.0, gamma=0.0)
    assert np.allclose(s1[mask], minmax(comp["konten"], mask)[mask])
    assert np.allclose(s0[mask], minmax(comp["teks"], mask)[mask])
    assert np.all(np.isneginf(s1[~mask]))


def test_explanation_has_shared_entities_and_graph(kg):
    a_id = busiest(kg)
    b_id = kg.recommend(a_id, k=1, method="konten")[0]["author_id"]
    e = kg.explain(a_id, b_id)
    assert e["sentences"] and any(e["shared"].values())
    node_ids = {n["id"] for n in e["graph"]["nodes"]}
    assert {a_id, b_id} <= node_ids
    assert all(ed["from"] in node_ids and ed["to"] in node_ids for ed in e["graph"]["edges"])


def test_query_text_cold_start(kg):
    res = kg.query_text("analisis sentimen ulasan aplikasi dengan IndoBERT", k=5)
    assert "topik" in res["matched"] and res["results"]
    sims = kg.similar_works(text="peramalan harga cabai dengan LSTM", k=3)
    assert len(sims) == 3


def test_with_params_does_not_touch_original(kg):
    v = kg.with_params(half_life=None, beta={"metode": 0.0})
    assert kg.half_life == 3.0 and kg.beta["metode"] == 1.0
    assert v.half_life is None and v.beta["metode"] == 0.0


def test_work_authors_match_authorships(kg, syn_data):
    from collections import defaultdict
    from common import read_csv
    truth = defaultdict(set)
    for r in read_csv(syn_data / "merged" / "authorships.csv"):
        truth[r["work_id"]].add(r["author_id"])
    multi = [w for w, aus in truth.items() if len(aus) >= 2 and w in kg.widx][:25]
    assert multi
    for w in multi:
        got = {x["author_id"] for x in kg.work_detail(w)["authors"]}
        assert got == truth[w]
        nb = {n["id"] for n in kg.neighbors(w)["nodes"] if n["kind"] == "peneliti"}
        assert nb == truth[w]
    sims = kg.similar_works(work_id=multi[0], k=5)
    for r in sims:
        assert set(r["authors"]) <= {kg.names[kg.aidx[a]] for a in truth[r["work_id"]]}


def test_top_k_ties_are_deterministic():
    s = np.array([1.0, 3.0, 2.0, 2.0, 2.0, -np.inf, 2.0])
    assert list(KG.top_k(s, 3)) == [1, 2, 3]
    assert list(KG.top_k(s, 10)) == [1, 2, 3, 4, 6, 0]


def test_cutoff_hides_future(syn_data):
    kg = KG(syn_data, cutoff=2020)
    assert np.nanmax(kg.years) <= 2020 and kg.ref_year == 2020


def test_cache_roundtrip(syn_data):
    m1 = load_model(syn_data, half_life=3.0)
    m2 = load_model(syn_data, half_life=3.0)
    a = busiest(m1)
    assert [r["author_id"] for r in m1.recommend(a, 5)] == [r["author_id"] for r in m2.recommend(a, 5)]


def test_stats_and_interests(syn_data):
    out = run("kgrec.py", "stats", "--data", syn_data, "--no-cache")
    s = json.loads(out[out.index("{"):])
    assert s["peneliti"] > 0 and s["komponen_graph"] >= 1
    run("kgrec.py", "export-interests", "--data", syn_data, "--no-cache")
    assert (syn_data / "kg" / "interests.csv").exists()


# ---- metrik evaluasi
def test_rank_metrics_by_hand():
    s = np.array([0.9, 0.8, 0.7, 0.6, -np.inf, 0.5])
    m = rank_metrics(s, {1, 5}, ks=(2, 5))
    assert m["P@2"] == 0.5 and m["R@2"] == 0.5 and m["HR@2"] == 1.0
    assert m["nDCG@2"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert m["R@5"] == 1.0
    assert m["MRR"] == pytest.approx(0.5)


def test_mrr_ties_are_averaged():
    s = np.array([1.0, 1.0, 1.0, 0.0])
    assert rank_metrics(s, {2}, ks=(1,))["MRR"] == pytest.approx(1 / 2.0)


def test_agreement_extremes():
    assert krippendorff_alpha_interval([[2, 2], [0, 0], [1, 1]]) == pytest.approx(1.0)
    assert fleiss_kappa([[2, 2], [0, 0], [1, 1]]) == pytest.approx(1.0)


def test_offline_and_sensitivity_cli(syn_data):
    out = run("evaluate.py", "sensitivity", "--data", syn_data, "--h-grid", "2,inf", "--alpha-grid", "0,0.5,1",
              "--gamma-grid", "0,0.3", "--min-train-works", "1")
    assert "Parameter terbaik" in out
    params = syn_data / "eval" / "sensitivity" / "best_params.json"
    out = run("evaluate.py", "offline", "--data", syn_data, "--params", params, "--ablation",
              "--min-train-works", "1")
    res_dir = next((syn_data / "eval").glob("offline_T*"))
    assert (res_dir / "results.csv").exists() and (res_dir / "significance.csv").exists()
    assert "konten (tanpa decay)" in (res_dir / "results.md").read_text(encoding="utf-8")
