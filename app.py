#!/usr/bin/env python3
"""
app.py - Prototipe web GraphSaDa: peta kolaborasi riset berbasis Knowledge Graph.

Fitur:
  - Cari peneliti -> profil (minat utama berbobot waktu, linimasa, karya terbaru)
  - Rekomendasi kolaborator (metode teks / konten / sosial / graph / hibrida / FastRP)
    + kalimat penjelasan + graph jalur bukti
  - Mulai dari topik/abstrak (cold start, mis. mahasiswa baru): peneliti relevan & publikasi serupa
  - Jelajah graph: klik node untuk membuka tetangganya

Jalankan (dari folder repo):
  pip install fastapi uvicorn
  python app.py --data data                  # buka http://localhost:8000
  python app.py --data demo_data --port 8080 # data sintetis (tools/make_synthetic.py)

Model dibangun sekali lalu disimpan di <data>/kg/cache/ (otomatis dibangun ulang bila CSV berubah).
"""
import argparse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kgrec import METHODS, TYPE_LABEL, load_model

WEB = Path(__file__).resolve().parent / "web"
METHOD_LABEL = {"random": "Acak (batas bawah)", "populer": "Populer (produktivitas)", "teks": "Teks (TF-IDF)",
                "konten": "Graph konten (meta-path)", "sosial": "Rekan dari rekan (Adamic-Adar)",
                "graph": "Graph (konten + sosial)", "hibrida": "Hibrida (graph + teks)", "fastrp": "Embedding FastRP"}


class TextQuery(BaseModel):
    text: str = Field(min_length=3, max_length=5000)
    k: int = Field(10, ge=1, le=50)
    institution: str | None = None
    alpha: float | None = Field(None, ge=0, le=1)
    min_works: int = Field(1, ge=1, le=50)


def create_app(data_dir, half_life=3.0, alpha=0.5, gamma=0.3, use_cache=True):
    kg = load_model(data_dir, use_cache=use_cache, half_life=half_life, alpha=alpha, gamma=gamma)
    app = FastAPI(title="GraphSaDa", description="Rekomendasi kolaborator riset berbasis Knowledge Graph")
    app.state.kg = kg

    def not_found(e):
        raise HTTPException(status_code=404, detail=str(e).strip("'\""))

    @app.get("/api/meta")
    def meta():
        s = kg.stats()
        return {"stats": s, "institutions": kg.institutions(), "methods": [
            {"id": m, "label": METHOD_LABEL[m]} for m in METHODS if m != "random"],
            "type_labels": TYPE_LABEL, "params": {"half_life": kg.half_life, "alpha": kg.alpha, "gamma": kg.gamma,
                                                  "ref_year": kg.ref_year}}

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=2, max_length=100), institution: str | None = None,
               limit: int = Query(20, ge=1, le=100)):
        return kg.search_authors(q, limit, institution or None)

    @app.get("/api/researcher")
    def researcher(id: str):
        try:
            return kg.profile(id)
        except KeyError as e:
            not_found(e)

    @app.get("/api/recommend")
    def recommend(id: str, k: int = Query(10, ge=1, le=50), method: str = "hibrida",
                  institution: str | None = None, include_coauthors: bool = False,
                  alpha: float | None = Query(None, ge=0, le=1), gamma: float | None = Query(None, ge=0, le=1),
                  min_works: int = Query(1, ge=1, le=50)):
        if method not in METHODS:
            raise HTTPException(status_code=400, detail=f"metode tidak dikenal: {method}")
        try:
            return kg.recommend(id, k, method, not include_coauthors, institution or None, alpha, gamma,
                                explain=True, min_works=min_works)
        except KeyError as e:
            not_found(e)

    @app.get("/api/explain")
    def explain(a: str, b: str, per_type: int = Query(2, ge=1, le=5), works: int = Query(1, ge=1, le=3)):
        try:
            return kg.explain(a, b, per_type, works)
        except KeyError as e:
            not_found(e)

    @app.post("/api/query")
    def query(body: TextQuery):
        res = kg.query_text(body.text, body.k, institution=body.institution or None, alpha=body.alpha,
                            min_works=body.min_works)
        res["similar_works"] = kg.similar_works(text=body.text, k=8, alpha=body.alpha)
        return res

    @app.get("/api/similar")
    def similar(work_id: str, k: int = Query(8, ge=1, le=30)):
        try:
            return kg.similar_works(work_id=work_id, k=k)
        except KeyError as e:
            not_found(e)

    @app.get("/api/work")
    def work(id: str):
        try:
            return kg.work_detail(id)
        except KeyError as e:
            not_found(e)

    @app.get("/api/neighbors")
    def neighbors(node: str, limit: int = Query(12, ge=1, le=60)):
        try:
            return kg.neighbors(node, limit)
        except KeyError as e:
            not_found(e)

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    return app


def main():
    ap = argparse.ArgumentParser(description="Prototipe web GraphSaDa")
    ap.add_argument("--data", default="data")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--half-life", type=float, default=3.0, help="0 = tanpa bobot waktu")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--params", help="best_params.json dari evaluate.py sensitivity")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    if args.params:
        import json
        p = json.loads(Path(args.params).read_text(encoding="utf-8"))
        args.half_life = p.get("half_life") or 0
        args.alpha, args.gamma = p.get("alpha", args.alpha), p.get("gamma", args.gamma)
    import uvicorn
    print(f"Membangun/memuat model dari {args.data} ...", flush=True)
    app = create_app(args.data, None if args.half_life <= 0 else args.half_life, args.alpha, args.gamma,
                     use_cache=not args.no_cache)
    print(f"Buka http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
