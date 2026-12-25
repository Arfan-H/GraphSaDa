#!/usr/bin/env python3
"""
upload_aura.py - Muat Knowledge Graph publikasi ke Neo4j (Desktop/Docker lokal atau AuraDB).

Skema:
  (:Peneliti {id, nama, orcid, id_type, n_karya})
  (:Publikasi {id, judul, tahun, doi, venue, sumber, bahasa, url})
  (:Institusi {id, nama, negara, tipe})   (:Venue {nama})
  (:Entitas:Topik:TopikOpenAlex {id=T..., nama, subfield, field})
  (:Entitas:Topik:TopikEkstraksi | :Entitas:Metode | :Entitas:Dataset | :Entitas:Objek {id, nama, idf})
  (Peneliti)-[:MENULIS {posisi}]->(Publikasi)-[:TERBIT_DI]->(Venue)
  (Peneliti)-[:BERAFILIASI {n}]->(Institusi)
  (Publikasi)-[:MEMBAHAS {skor, utama, sumber}]->(Topik)
  (Publikasi)-[:MENGGUNAKAN_METODE|MENGGUNAKAN_DATASET|MENELITI_OBJEK]->(Entitas)
  (Peneliti)-[:MEMINATI {bobot, bobot_norm, tipe, n_karya, tahun_terakhir}]->(Entitas)   <- kgrec.py
  (Peneliti)-[:MIRIP {skor, metode, peringkat}]->(Peneliti)         <- opsional --similar-k

Sumber data:
  --data data          korpus lengkap (data/merged atau data/openalex) + data/kg (entitas, MEMINATI)
  --subset data/subset keluaran make_subset.py (untuk AuraDB Free)

Koneksi (argumen atau variabel lingkungan):
  --uri NEO4J_URI (default bolt://localhost:7687; AuraDB: neo4j+s://xxxx.databases.neo4j.io)
  --user NEO4J_USER (default neo4j)   --password NEO4J_PASSWORD   --database NEO4J_DATABASE

Contoh:
  python upload_aura.py --data data --dry-run                 # hitung node/relasi saja
  python upload_aura.py --data data --wipe --yes              # kosongkan DB lalu muat
  python upload_aura.py --subset data/subset --interests data/kg/interests.csv
  python upload_aura.py --data data --recommend A5000000001   # demo query Cypher
"""
import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

from common import corpus_paths, log, read_csv, to_float, to_int

BATCH = 2000
ENTITY_LABEL = {"topik": "Topik:TopikEkstraksi", "metode": "Metode", "dataset": "Dataset", "objek": "Objek"}
WORK_REL = {"topik": "MEMBAHAS", "metode": "MENGGUNAKAN_METODE", "dataset": "MENGGUNAKAN_DATASET",
            "objek": "MENELITI_OBJEK"}
DEFAULT_BETA = {"topik_oa": 1.0, "topik": 1.0, "metode": 1.0, "dataset": 0.5, "objek": 0.5}

CONSTRAINTS = [
    "CREATE CONSTRAINT peneliti_id IF NOT EXISTS FOR (n:Peneliti) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT publikasi_id IF NOT EXISTS FOR (n:Publikasi) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT institusi_id IF NOT EXISTS FOR (n:Institusi) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT entitas_id IF NOT EXISTS FOR (n:Entitas) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT venue_nama IF NOT EXISTS FOR (n:Venue) REQUIRE n.nama IS UNIQUE",
    "CREATE INDEX publikasi_tahun IF NOT EXISTS FOR (n:Publikasi) ON (n.tahun)",
    "CREATE INDEX peneliti_nama IF NOT EXISTS FOR (n:Peneliti) ON (n.nama)",
]

# Rekomendasi konten (M2-K) persis seperti kgrec.py: sum_tipe beta * cos(X_a, X_b)
Q_RECOMMEND = """
MATCH (a:Peneliti {id: $id})-[m1:MEMINATI]->(e:Entitas)<-[m2:MEMINATI]-(b:Peneliti)
WHERE b <> a AND toLower(b.nama) <> toLower(a.nama)
  AND NOT EXISTS { (a)-[:MENULIS]->(:Publikasi)<-[:MENULIS]-(b) }
WITH b, e, m1, m2, coalesce($beta[m1.tipe], 1.0) * m1.bobot_norm * m2.bobot_norm AS kontribusi
ORDER BY kontribusi DESC
WITH b, sum(kontribusi) AS skor,
     collect({entitas: e.nama, tipe: m1.tipe, tahun_a: m1.tahun_terakhir, tahun_b: m2.tahun_terakhir})[0..3] AS bukti
RETURN b.id AS id, b.nama AS nama, round(skor, 4) AS skor, bukti
ORDER BY skor DESC, id LIMIT $k
"""

# Rekan dari rekan (M2-S, Adamic-Adar) - tanpa GDS; derajat = jumlah rekan unik perantara
Q_SOCIAL = """
MATCH (a:Peneliti {id: $id})-[:MENULIS]->(:Publikasi)<-[:MENULIS]-(z:Peneliti)
WHERE z <> a
WITH a, collect(DISTINCT z) AS rekan
UNWIND rekan AS z
MATCH (z)-[:MENULIS]->(:Publikasi)<-[:MENULIS]-(y:Peneliti)
WHERE y <> z
WITH a, rekan, z, collect(DISTINCT y) AS tetangga
UNWIND tetangga AS b
WITH a, rekan, z, size(tetangga) AS derajat, b
WHERE b <> a AND NOT b IN rekan AND toLower(b.nama) <> toLower(a.nama)
WITH b, sum(1.0 / log(CASE WHEN derajat < 2 THEN 2.0 ELSE toFloat(derajat) END)) AS adamic_adar,
     collect(DISTINCT z.nama)[0..3] AS lewat
RETURN b.id AS id, b.nama AS nama, round(adamic_adar, 4) AS skor, lewat
ORDER BY skor DESC, id LIMIT $k
"""

# Jalur penjelasan antara dua peneliti lewat entitas bersama
Q_EXPLAIN = """
MATCH (a:Peneliti {id: $a})-[:MENULIS]->(w1:Publikasi)-[r1]->(e:Entitas)<-[r2]-(w2:Publikasi)<-[:MENULIS]-(b:Peneliti {id: $b})
WHERE type(r1) = type(r2)
RETURN e.nama AS entitas, [l IN labels(e) WHERE l <> 'Entitas'][0] AS jenis,
       w1.judul AS karya_a, w1.tahun AS tahun_a, w2.judul AS karya_b, w2.tahun AS tahun_b
ORDER BY coalesce(w1.tahun, 0) + coalesce(w2.tahun, 0) DESC LIMIT 10
"""


def connect(args):
    try:
        from neo4j import GraphDatabase
    except ImportError:
        raise SystemExit("[ERROR] Library neo4j belum terpasang: pip install neo4j")
    uri = args.uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = args.user or os.environ.get("NEO4J_USER", "neo4j")
    pw = args.password or os.environ.get("NEO4J_PASSWORD")
    if not pw:
        raise SystemExit("[ERROR] Password Neo4j belum diisi: --password atau set NEO4J_PASSWORD")
    driver = GraphDatabase.driver(uri, auth=(user, pw))
    driver.verify_connectivity()
    return driver, (args.database or os.environ.get("NEO4J_DATABASE") or "neo4j"), uri


def run_batches(driver, db, query, rows, what, **params):
    rows = list(rows)
    for i in range(0, len(rows), BATCH):
        driver.execute_query(query, rows=rows[i:i + BATCH], database_=db, **params)
    log(f"  {what:<34} {len(rows):>9,}")
    return len(rows)


# --------------------------------------------------------------------------- #
# Kumpulkan baris dari CSV
# --------------------------------------------------------------------------- #
def collect(args):
    if args.subset:
        base = Path(args.subset)
        paths = {"works": base / "works.csv", "authorships": base / "authorships.csv",
                 "authors": base / "authors.csv", "oa": base, "kg": None}
    else:
        cp = corpus_paths(args.data)
        paths = {"works": cp["works"], "authorships": cp["authorships"], "authors": cp["authors"],
                 "oa": Path(args.data) / "openalex", "kg": Path(args.data) / "kg"}
    g = defaultdict(list)
    for r in read_csv(paths["works"]):
        g["works"].append({"id": r["work_id"], "judul": r.get("title", ""), "tahun": to_int(r.get("year")),
                           "doi": r.get("doi", ""), "venue": r.get("venue") or r.get("source_name", ""),
                           "sumber": r.get("source", "openalex"), "bahasa": r.get("language", ""),
                           "url": r.get("url", ""),
                           **({"abstrak": r.get("abstract", "")} if args.with_abstract else {})})
    work_ids = {w["id"] for w in g["works"]}
    names = {}
    if paths["authors"] and Path(paths["authors"]).exists():
        for r in read_csv(paths["authors"]):
            names[r["author_id"]] = r
    affil = Counter()
    n_karya = Counter()
    for r in read_csv(paths["authorships"]):
        if r["work_id"] not in work_ids:
            continue
        a = r["author_id"]
        n_karya[a] += 1
        g["menulis"].append({"a": a, "w": r["work_id"], "posisi": r.get("author_position", "")})
        if a not in names:
            names[a] = {"name": r.get("author_name") or r.get("raw_author_name") or a}
        for inst in (r.get("institution_ids") or "").split(";"):
            if inst.strip():
                affil[(a, inst.strip())] += 1
    g["authors"] = [{"id": a, "nama": names[a].get("name", a), "orcid": names[a].get("orcid", ""),
                     "id_type": names[a].get("id_type", "name" if a.startswith("NAME:") else "openalex"),
                     "n_karya": n} for a, n in n_karya.items()]
    insts = {}
    if (paths["oa"] / "institutions.csv").exists():
        insts = {r["institution_id"]: r for r in read_csv(paths["oa"] / "institutions.csv")}
    used_inst = {i for _, i in affil}
    g["institutions"] = [{"id": i, "nama": insts.get(i, {}).get("name", i), "negara": insts.get(i, {}).get("country_code", ""),
                          "tipe": insts.get(i, {}).get("type", "")} for i in used_inst]
    g["affil"] = [{"a": a, "i": i, "n": n} for (a, i), n in affil.items()]
    # topik OpenAlex
    if (paths["oa"] / "topics.csv").exists() and (paths["oa"] / "work_topics.csv").exists():
        topics = {r["topic_id"]: r for r in read_csv(paths["oa"] / "topics.csv")}
        used = set()
        for r in read_csv(paths["oa"] / "work_topics.csv"):
            if r["work_id"] in work_ids and r["topic_id"] in topics:
                used.add(r["topic_id"])
                g["membahas_oa"].append({"w": r["work_id"], "t": r["topic_id"], "skor": to_float(r.get("score"), 0.0),
                                         "utama": str(r.get("is_primary")) == "1"})
        g["topics_oa"] = [{"id": t, "nama": topics[t].get("name", t), "subfield": topics[t].get("subfield_name", ""),
                           "field": topics[t].get("field_name", "")} for t in used]
    # entitas hasil ekstraksi + normalisasi
    if paths["kg"] and (paths["kg"] / "entities.csv").exists() and (paths["kg"] / "work_entities.csv").exists():
        ents = {r["entity_id"]: r for r in read_csv(paths["kg"] / "entities.csv")}
        used = set()
        for r in read_csv(paths["kg"] / "work_entities.csv"):
            if r["work_id"] in work_ids and r["entity_id"] in ents:
                used.add(r["entity_id"])
                g[f"rel_{r['type']}"].append({"w": r["work_id"], "e": r["entity_id"]})
        for e in used:
            g[f"ent_{ents[e]['type']}"].append({"id": e, "nama": ents[e]["name"], "alias": ents[e].get("aliases", ""),
                                               "n_karya": to_int(ents[e].get("n_works"), 0)})
    # MEMINATI: mode --data selalu dihitung ulang dari graph terbaru (kecuali --interests diberikan)
    interests = Path(args.interests) if args.interests else (paths["kg"] / "interests.csv" if paths["kg"] else None)
    if interests and not args.interests and not args.subset and not args.no_interests:
        log("Menghitung relasi MEMINATI dengan kgrec.py ...")
        from kgrec import KG
        from common import write_csv
        kg = KG(args.data, half_life=None if args.half_life <= 0 else args.half_life)
        write_csv(interests, kg.interests(),
                  ["author_id", "entity_id", "type", "weight", "weight_norm", "n_works", "last_year"])
    if interests and interests.exists() and not args.no_interests:
        author_set = set(n_karya)
        ent_set = {e["id"] for k, v in g.items() if k.startswith("ent_") for e in v} | {
            "topik_oa:" + t["id"] for t in g.get("topics_oa", [])}
        for r in read_csv(interests):
            if r["author_id"] in author_set and r["entity_id"] in ent_set:
                eid = r["entity_id"][len("topik_oa:"):] if r["entity_id"].startswith("topik_oa:") else r["entity_id"]
                g["meminati"].append({"a": r["author_id"], "e": eid, "tipe": r["type"],
                                      "bobot": to_float(r["weight"]), "bobot_norm": to_float(r.get("weight_norm")),
                                      "n_karya": to_int(r.get("n_works"), 0), "tahun": to_int(r.get("last_year"))})
    return g


def sizes(g):
    nodes = (len(g["works"]) + len(g["authors"]) + len(g["institutions"]) + len(g.get("topics_oa", []))
             + sum(len(v) for k, v in g.items() if k.startswith("ent_")) + len({w["venue"] for w in g["works"] if w["venue"]}))
    rels = (len(g["menulis"]) + len(g["affil"]) + len(g.get("membahas_oa", [])) + len(g.get("meminati", []))
            + sum(len(v) for k, v in g.items() if k.startswith("rel_")) + sum(1 for w in g["works"] if w["venue"]))
    return nodes, rels


# --------------------------------------------------------------------------- #
# Muat ke Neo4j
# --------------------------------------------------------------------------- #
def wipe(driver, db):
    total = 0
    while True:
        rec, _, _ = driver.execute_query("MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS c",
                                         database_=db)
        c = rec[0]["c"]
        total += c
        if not c:
            break
    log(f"  dihapus {total:,} node")


def load(driver, db, g):
    for q in CONSTRAINTS:
        driver.execute_query(q, database_=db)
    log("Node:")
    run_batches(driver, db, """UNWIND $rows AS r MERGE (n:Publikasi {id: r.id})
        SET n.judul = r.judul, n.tahun = r.tahun, n.doi = r.doi, n.venue = r.venue, n.sumber = r.sumber,
            n.bahasa = r.bahasa, n.url = r.url, n.abstrak = r.abstrak""", g["works"], "Publikasi")
    run_batches(driver, db, """UNWIND $rows AS r MERGE (n:Peneliti {id: r.id})
        SET n.nama = r.nama, n.orcid = r.orcid, n.id_type = r.id_type, n.n_karya = r.n_karya""",
                g["authors"], "Peneliti")
    run_batches(driver, db, """UNWIND $rows AS r MERGE (n:Institusi {id: r.id})
        SET n.nama = r.nama, n.negara = r.negara, n.tipe = r.tipe""", g["institutions"], "Institusi")
    run_batches(driver, db, """UNWIND $rows AS r MERGE (n:Entitas {id: r.id}) SET n:Topik:TopikOpenAlex,
        n.nama = r.nama, n.subfield = r.subfield, n.field = r.field""", g.get("topics_oa", []), "Topik (OpenAlex)")
    for t, label in ENTITY_LABEL.items():
        run_batches(driver, db, f"""UNWIND $rows AS r MERGE (n:Entitas {{id: r.id}}) SET n:{label},
            n.nama = r.nama, n.alias = r.alias, n.n_karya = r.n_karya""", g.get(f"ent_{t}", []), label.split(":")[-1])
    venues = sorted({w["venue"] for w in g["works"] if w["venue"]})
    run_batches(driver, db, "UNWIND $rows AS r MERGE (:Venue {nama: r})", venues, "Venue")
    log("Relasi:")
    run_batches(driver, db, """UNWIND $rows AS r MATCH (a:Peneliti {id: r.a}), (w:Publikasi {id: r.w})
        MERGE (a)-[m:MENULIS]->(w) SET m.posisi = r.posisi""", g["menulis"], "MENULIS")
    run_batches(driver, db, """UNWIND $rows AS r MATCH (a:Peneliti {id: r.a}), (i:Institusi {id: r.i})
        MERGE (a)-[m:BERAFILIASI]->(i) SET m.n = r.n""", g["affil"], "BERAFILIASI")
    run_batches(driver, db, """UNWIND $rows AS r MATCH (w:Publikasi {id: r.id}), (v:Venue {nama: r.venue})
        MERGE (w)-[:TERBIT_DI]->(v)""", [w for w in g["works"] if w["venue"]], "TERBIT_DI")
    run_batches(driver, db, """UNWIND $rows AS r MATCH (w:Publikasi {id: r.w}), (t:Entitas {id: r.t})
        MERGE (w)-[m:MEMBAHAS]->(t) SET m.skor = r.skor, m.utama = r.utama, m.sumber = 'openalex'""",
                g.get("membahas_oa", []), "MEMBAHAS (OpenAlex)")
    for t, rel in WORK_REL.items():
        run_batches(driver, db, f"""UNWIND $rows AS r MATCH (w:Publikasi {{id: r.w}}), (e:Entitas {{id: r.e}})
            MERGE (w)-[m:{rel}]->(e) SET m.sumber = 'ekstraksi'""", g.get(f"rel_{t}", []), f"{rel} ({t})")
    run_batches(driver, db, """UNWIND $rows AS r MATCH (a:Peneliti {id: r.a}), (e:Entitas {id: r.e})
        MERGE (a)-[m:MEMINATI]->(e) SET m.bobot = r.bobot, m.bobot_norm = r.bobot_norm, m.tipe = r.tipe,
            m.n_karya = r.n_karya, m.tahun_terakhir = r.tahun""", g.get("meminati", []), "MEMINATI")


def load_similar(driver, db, args):
    from kgrec import KG
    kg = KG(args.data, half_life=None if args.half_life <= 0 else args.half_life)
    rows = []
    for a in range(len(kg.author_ids)):
        if kg.n_works_author[a] < args.similar_min_works:
            continue
        s, _ = kg.scores(a, args.similar_method, kg.candidate_mask(a))
        for rank, b in enumerate(KG.top_k(s, args.similar_k), 1):
            rows.append({"a": kg.author_ids[a], "b": kg.author_ids[b], "skor": round(float(s[b]), 4), "p": rank})
    run_batches(driver, db, """UNWIND $rows AS r MATCH (a:Peneliti {id: r.a}), (b:Peneliti {id: r.b})
        MERGE (a)-[m:MIRIP]->(b) SET m.skor = r.skor, m.peringkat = r.p, m.metode = $metode""",
                rows, f"MIRIP ({args.similar_method})", metode=args.similar_method)


def db_stats(driver, db):
    labels, _, _ = driver.execute_query("CALL db.labels() YIELD label RETURN label", database_=db)
    log("Label:")
    for r in sorted(labels, key=lambda r: r["label"]):
        c, _, _ = driver.execute_query(f"MATCH (n:`{r['label']}`) RETURN count(n) AS c", database_=db)
        log(f"  {r['label']:<20} {c[0]['c']:>9,}")
    types, _, _ = driver.execute_query("CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t",
                                       database_=db)
    log("Relasi:")
    for r in sorted(types, key=lambda r: r["t"]):
        c, _, _ = driver.execute_query(f"MATCH ()-[x:`{r['t']}`]->() RETURN count(x) AS c", database_=db)
        log(f"  {r['t']:<22} {c[0]['c']:>9,}")


def demo(driver, db, author_id, k):
    rec, _, _ = driver.execute_query("MATCH (a:Peneliti {id: $id}) RETURN a.nama AS nama", id=author_id, database_=db)
    if not rec:
        raise SystemExit(f"[ERROR] Peneliti {author_id} tidak ada di database.")
    log(f"\nRekomendasi konten (MEMINATI, Cypher) untuk {rec[0]['nama']}:")
    recs, _, _ = driver.execute_query(Q_RECOMMEND, id=author_id, k=k, beta=DEFAULT_BETA, database_=db)
    for i, r in enumerate(recs, 1):
        bukti = "; ".join(f"{b['entitas']} ({b['tipe']}, {b['tahun_a']}/{b['tahun_b']})" for b in r["bukti"])
        log(f"{i:>2}. {r['nama']} ({r['id']}) skor={r['skor']}  bukti: {bukti}")
    log("\nRekan dari rekan (Adamic-Adar, Cypher):")
    soc, _, _ = driver.execute_query(Q_SOCIAL, id=author_id, k=k, database_=db)
    for i, r in enumerate(soc, 1):
        log(f"{i:>2}. {r['nama']} ({r['id']}) skor={r['skor']}  lewat: {', '.join(r['lewat'])}")
    if recs:
        log(f"\nJalur penjelasan ke {recs[0]['nama']}:")
        ex, _, _ = driver.execute_query(Q_EXPLAIN, a=author_id, b=recs[0]["id"], database_=db)
        for r in ex:
            log(f"  [{r['jenis']}] {r['entitas']}: '{r['karya_a'][:50]}' ({r['tahun_a']}) <-> "
                f"'{r['karya_b'][:50]}' ({r['tahun_b']})")
    return recs, soc


def main():
    ap = argparse.ArgumentParser(description="Muat Knowledge Graph ke Neo4j / AuraDB")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--data", default="data", help="folder data lengkap (default data)")
    src.add_argument("--subset", help="folder keluaran make_subset.py")
    ap.add_argument("--uri")
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--database")
    ap.add_argument("--interests", help="CSV MEMINATI siap pakai (default: dihitung ulang ke <data>/kg/interests.csv)")
    ap.add_argument("--no-interests", action="store_true")
    ap.add_argument("--half-life", type=float, default=3.0, help="untuk menghitung MEMINATI (0 = tanpa decay)")
    ap.add_argument("--with-abstract", action="store_true", help="simpan abstrak di node Publikasi")
    ap.add_argument("--similar-k", type=int, default=0, help="simpan top-k relasi MIRIP per peneliti (0 = tidak)")
    ap.add_argument("--similar-method", default="hibrida")
    ap.add_argument("--similar-min-works", type=int, default=2)
    ap.add_argument("--wipe", action="store_true", help="hapus SEMUA isi database dulu")
    ap.add_argument("--yes", action="store_true", help="konfirmasi --wipe tanpa bertanya")
    ap.add_argument("--dry-run", action="store_true", help="hanya hitung node/relasi, tanpa koneksi")
    ap.add_argument("--recommend", metavar="AUTHOR_ID", help="jalankan demo query Cypher untuk peneliti ini")
    ap.add_argument("--stats", action="store_true", help="tampilkan isi database")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    if not (args.recommend or args.stats) or args.dry_run:
        g = collect(args)
        n_nodes, n_rels = sizes(g)
        log(f"Akan dimuat: ~{n_nodes:,} node, ~{n_rels:,} relasi (MEMINATI: {len(g.get('meminati', [])):,})")
        uri = args.uri or os.environ.get("NEO4J_URI", "")
        if "databases.neo4j.io" in uri:
            from make_subset import SAFE_NODES, SAFE_RELS
            if n_nodes > SAFE_NODES or n_rels > SAFE_RELS:
                log(f"[PERINGATAN] Melebihi batas aman AuraDB Free ({SAFE_NODES:,} node / {SAFE_RELS:,} relasi). "
                    "Pakai make_subset.py --max-works lebih kecil.")
        if args.dry_run:
            return
    driver, db, uri = connect(args)
    log(f"Terhubung ke {uri} (database {db})")
    try:
        if args.wipe:
            if not args.yes and input("Hapus SEMUA node di database ini? ketik 'ya': ").strip().lower() != "ya":
                raise SystemExit("Dibatalkan.")
            wipe(driver, db)
        if not (args.recommend or args.stats):
            load(driver, db, g)
            if args.similar_k and not args.subset:
                load_similar(driver, db, args)
            log("Selesai. Buka Neo4j Browser dan coba query di cypher/queries.cypher")
        if args.stats:
            db_stats(driver, db)
        if args.recommend:
            demo(driver, db, args.recommend, args.k)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
