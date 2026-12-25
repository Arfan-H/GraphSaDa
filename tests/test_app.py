"""Uji API prototipe web (FastAPI TestClient)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(syn_data):
    return TestClient(create_app(syn_data, use_cache=False))


def test_index_and_static(client):
    assert "GraphSaDa" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/vendor/vis-network.min.js").status_code == 200


def test_meta(client):
    m = client.get("/api/meta").json()
    assert m["stats"]["peneliti"] > 0 and m["institutions"] and any(x["id"] == "hibrida" for x in m["methods"])


def test_researcher_flow(client):
    hits = client.get("/api/search", params={"q": "nur"}).json()
    assert hits
    a = hits[0]["author_id"]
    prof = client.get("/api/researcher", params={"id": a}).json()
    assert prof["name"] == hits[0]["name"] and prof["timeline"]
    recs = client.get("/api/recommend", params={"id": a, "k": 5, "method": "hibrida", "min_works": 2}).json()
    assert len(recs) == 5 and all(r["n_works"] >= 2 for r in recs) and recs[0]["explanation"]
    ex = client.get("/api/explain", params={"a": a, "b": recs[0]["author_id"]}).json()
    assert ex["graph"]["nodes"] and ex["sentences"]
    nb = client.get("/api/neighbors", params={"node": a}).json()
    assert nb["nodes"]
    w = nb["nodes"][0]["id"]
    assert client.get("/api/work", params={"id": w}).json()["authors"]
    assert client.get("/api/similar", params={"work_id": w}).json()


def test_query_and_errors(client):
    res = client.post("/api/query", json={"text": "deteksi objek kendaraan dengan YOLO"}).json()
    assert res["results"] and res["similar_works"] and "metode" in res["matched"]
    assert client.get("/api/researcher", params={"id": "A0"}).status_code == 404
    assert client.get("/api/recommend", params={"id": "A0"}).status_code == 404
    assert client.get("/api/recommend", params={"id": "A5000000001", "method": "x"}).status_code == 400
    assert client.post("/api/query", json={"text": ""}).status_code == 422
