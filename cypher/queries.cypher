// =====================================================================================
// queries.cypher - Kumpulan query untuk Neo4j Browser / AuraDB (setelah upload_aura.py)
// Ganti nilai parameter di bawah, jalankan baris :param dulu, lalu query yang diinginkan.
// Bagian A-E sudah diuji pada Neo4j 5.26 Community. Bagian F (GDS) opsional dan BELUM diuji
// (butuh plugin Graph Data Science).
// =====================================================================================

:param id => 'A5000000004';
:param target => 'A5000000341';
:param k => 10;
:param beta => {topik_oa: 1.0, topik: 1.0, metode: 1.0, dataset: 0.5, objek: 0.5};

// ---------------------------------------------------------------- A. Eksplorasi skema
// A1. Skema graph (gambar label & relasi)
CALL db.schema.visualization();

// A2. Profil seorang peneliti: karya dan entitas yang dibahas
MATCH (a:Peneliti {id: $id})-[:MENULIS]->(w:Publikasi)-[r]->(e:Entitas)
RETURN a, w, r, e LIMIT 60;

// A3. Minat utama peneliti (MEMINATI berbobot temporal)
MATCH (a:Peneliti {id: $id})-[m:MEMINATI]->(e:Entitas)
RETURN m.tipe AS tipe, e.nama AS entitas, round(m.bobot, 3) AS bobot, m.n_karya AS karya,
       m.tahun_terakhir AS tahun_terakhir
ORDER BY bobot DESC LIMIT 20;

// ---------------------------------------------------------------- B. Rekomendasi
// B1. Rekomendasi konten (meta-path Peneliti-Entitas-Peneliti), sama dengan kgrec.py --method konten
MATCH (a:Peneliti {id: $id})-[m1:MEMINATI]->(e:Entitas)<-[m2:MEMINATI]-(b:Peneliti)
WHERE b <> a AND toLower(b.nama) <> toLower(a.nama)
  AND NOT EXISTS { (a)-[:MENULIS]->(:Publikasi)<-[:MENULIS]-(b) }
WITH b, e, m1, m2, coalesce($beta[m1.tipe], 1.0) * m1.bobot_norm * m2.bobot_norm AS kontribusi
ORDER BY kontribusi DESC
WITH b, sum(kontribusi) AS skor, collect(e.nama)[0..3] AS bukti
RETURN b.id AS id, b.nama AS nama, round(skor, 4) AS skor, bukti
ORDER BY skor DESC, id LIMIT $k;

// B2. Rekan dari rekan (Adamic-Adar), sama dengan kgrec.py --method sosial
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
ORDER BY skor DESC, id LIMIT $k;

// B3. Rekomendasi tersimpan (relasi MIRIP, dibuat dengan upload_aura.py --similar-k 10)
MATCH (a:Peneliti {id: $id})-[m:MIRIP]->(b:Peneliti)
RETURN b.nama AS nama, m.skor AS skor, m.peringkat AS peringkat, m.metode AS metode
ORDER BY peringkat;

// B4. Hanya kandidat dari institusi yang sama dengan peneliti acuan (internal kampus)
MATCH (a:Peneliti {id: $id})-[:BERAFILIASI]->(i:Institusi)<-[:BERAFILIASI]-(b:Peneliti)
MATCH (a)-[m1:MEMINATI]->(e:Entitas)<-[m2:MEMINATI]-(b)
WHERE b <> a AND toLower(b.nama) <> toLower(a.nama)
  AND NOT EXISTS { (a)-[:MENULIS]->(:Publikasi)<-[:MENULIS]-(b) }
WITH b, i, sum(coalesce($beta[m1.tipe], 1.0) * m1.bobot_norm * m2.bobot_norm) AS skor
RETURN b.nama AS nama, i.nama AS institusi, round(skor, 4) AS skor
ORDER BY skor DESC LIMIT $k;

// ---------------------------------------------------------------- C. Penjelasan (explainability)
// C1. Jalur bukti antara dua peneliti: karya mereka yang berbagi entitas yang sama
MATCH (a:Peneliti {id: $id})-[:MENULIS]->(w1:Publikasi)-[r1]->(e:Entitas)<-[r2]-(w2:Publikasi)<-[:MENULIS]-(b:Peneliti {id: $target})
WHERE type(r1) = type(r2)
RETURN e.nama AS entitas, [l IN labels(e) WHERE l <> 'Entitas'][0] AS jenis,
       w1.judul AS karya_a, w1.tahun AS tahun_a, w2.judul AS karya_b, w2.tahun AS tahun_b
ORDER BY coalesce(w1.tahun, 0) + coalesce(w2.tahun, 0) DESC LIMIT 10;

// C2. Versi visual (tampilkan sebagai graph di Neo4j Browser)
MATCH p = (a:Peneliti {id: $id})-[:MENULIS]->(:Publikasi)-[]->(e:Entitas)<-[]-(:Publikasi)<-[:MENULIS]-(b:Peneliti {id: $target})
RETURN p LIMIT 25;

// C3. Jalur terpendek antara dua peneliti (lewat apa pun)
MATCH p = shortestPath((a:Peneliti {id: $id})-[*..6]-(b:Peneliti {id: $target}))
RETURN p;

// ---------------------------------------------------------------- D. Peta riset kampus
// D1. Metode paling populer per tahun (tren)
MATCH (w:Publikasi)-[:MENGGUNAKAN_METODE]->(m:Metode)
WHERE w.tahun IS NOT NULL
RETURN w.tahun AS tahun, m.nama AS metode, count(*) AS karya
ORDER BY tahun DESC, karya DESC;

// D2. Pakar sebuah entitas (siapa yang paling banyak & paling baru memakai IndoBERT, dst.)
MATCH (b:Peneliti)-[m:MEMINATI]->(e:Entitas)
WHERE toLower(e.nama) CONTAINS toLower('indobert')
RETURN e.nama AS entitas, b.nama AS peneliti, round(m.bobot, 3) AS bobot, m.n_karya AS karya,
       m.tahun_terakhir AS tahun_terakhir
ORDER BY bobot DESC LIMIT 15;

// D3. Entitas yang menjembatani paling banyak peneliti (hub)
MATCH (b:Peneliti)-[:MEMINATI]->(e:Entitas)
RETURN [l IN labels(e) WHERE l <> 'Entitas'][0] AS jenis, e.nama AS entitas, count(b) AS peneliti
ORDER BY peneliti DESC LIMIT 20;

// ---------------------------------------------------------------- E. Statistik (BAB IV)
// E1. Jumlah node per label
MATCH (n) UNWIND labels(n) AS label
RETURN label, count(*) AS jumlah ORDER BY jumlah DESC;

// E2. Jumlah relasi per tipe
MATCH ()-[r]->() RETURN type(r) AS relasi, count(*) AS jumlah ORDER BY jumlah DESC;

// E3. Sebaran jumlah karya per peneliti
MATCH (a:Peneliti) RETURN a.n_karya AS karya, count(*) AS peneliti ORDER BY karya;

// ---------------------------------------------------------------- F. OPSIONAL - Graph Data Science
// BELUM DIUJI: butuh plugin GDS (Neo4j Desktop: Plugins > Graph Data Science; AuraDB: AuraDS).
// Nama prosedur mengikuti GDS 2.x; cek dokumentasi versi GDS yang terpasang bila ada error.
// F1. Proyeksi graph Peneliti-Entitas berbobot
CALL gds.graph.project('kg_minat', ['Peneliti', 'Entitas'],
  {MEMINATI: {orientation: 'UNDIRECTED', properties: 'bobot_norm'}});

// F2. FastRP lalu kNN antar peneliti (padanan kgrec.py --method fastrp)
CALL gds.fastRP.mutate('kg_minat', {embeddingDimension: 256, iterationWeights: [1.0, 1.0, 0.5],
  relationshipWeightProperty: 'bobot_norm', mutateProperty: 'emb', randomSeed: 42});
CALL gds.knn.stream('kg_minat', {nodeLabels: ['Peneliti'], nodeProperties: ['emb'], topK: 10})
YIELD node1, node2, similarity
WITH gds.util.asNode(node1) AS a, gds.util.asNode(node2) AS b, similarity
WHERE a.id = $id
RETURN b.nama AS nama, round(similarity, 4) AS kemiripan ORDER BY kemiripan DESC;

// F3. GraphSAGE (induktif) memakai embedding FastRP sebagai fitur awal
CALL gds.beta.graphSage.train('kg_minat', {modelName: 'sage_minat', featureProperties: ['emb'],
  embeddingDimension: 128, aggregator: 'mean', epochs: 10, randomSeed: 42});
CALL gds.beta.graphSage.stream('kg_minat', {modelName: 'sage_minat'}) YIELD nodeId, embedding
RETURN gds.util.asNode(nodeId).nama AS node, embedding LIMIT 5;

// F4. Bersihkan
CALL gds.graph.drop('kg_minat');
