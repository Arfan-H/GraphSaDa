# GraphSaDa — Knowledge Graph Publikasi Data Science & Rekomendasi Kolaborator

Pipeline lengkap untuk skripsi: dari pengumpulan publikasi (OpenAlex, OAI-PMH, PDF open
access) sampai knowledge graph di Neo4j, rekomendasi kolaborator berbasis graph dengan
pembobotan waktu, evaluasi, dan prototipe web.

```mermaid
flowchart LR
  A[harvest_openalex.py] --> D[merge_dedup.py]
  B[harvest_oai.py] --> D
  C[harvest_pdf.py] --> D
  D --> E[extract_llm.py]
  E --> F[normalize_entities.py]
  F --> G[kgrec.py]
  G --> H[evaluate.py]
  G --> I[upload_aura.py → Neo4j]
  G --> J[app.py → web]
```

| Skrip | Fungsi |
|---|---|
| `harvest_openalex.py` | Harvest OpenAlex API: ID penulis & institusi sudah didisambiguasi, topik terklasifikasi |
| `harvest_oai.py` | Harvest OAI-PMH jurnal OJS / repository: jurnal nasional non-DOI, abstrak dwibahasa |
| `harvest_pdf.py` | Unduh PDF open access + abstrak/kata kunci dari halaman depan & meta tag |
| `merge_dedup.py` | Gabung OpenAlex + OAI + PDF, buang duplikat (DOI/judul), isi abstrak kosong |
| `extract_llm.py` | Ekstraksi entitas **topik, metode, dataset, objek** (Claude API / Ollama lokal / kamus) + evaluasi P/R/F1 |
| `normalize_entities.py` | Normalisasi & entity resolution ("SVM" = "Support Vector Machine" = "mesin vektor pendukung") |
| `kgrec.py` | Model knowledge graph + rekomendasi (teks, graph konten, sosial, hibrida, FastRP) + penjelasan |
| `evaluate.py` | Evaluasi offline split waktu, ablasi, sensitivitas, kit & skor penilaian pakar |
| `upload_aura.py` | Muat graph ke Neo4j lokal / AuraDB; `cypher/queries.cypher` berisi query siap pakai |
| `app.py` + `web/` | Prototipe web: cari peneliti, rekomendasi + jalur bukti, mulai dari topik/abstrak, jelajah graph |
| `make_subset.py` | Potong data agar muat di AuraDB Free |
| `tools/make_synthetic.py` | Data **sintetis** untuk uji & demo (bukan data penelitian) |

Panduan langkah demi langkah di laptop (PowerShell): **[docs/PANDUAN_LOKAL.md](docs/PANDUAN_LOKAL.md)**.
Draf skripsi yang selaras dengan kode: [BAB I](docs/BAB1_PENDAHULUAN.md),
[BAB II](docs/BAB2_TINJAUAN_PUSTAKA.md), [BAB III](docs/BAB3_METODOLOGI.md).

## 1. Persiapan

```bash
pip install -r requirements.txt
```

Buat API key OpenAlex gratis di https://openalex.org/settings/api (wajib sejak Feb 2026), lalu:

```bash
export OPENALEX_API_KEY=isi_key_kamu        # Linux/Mac
set OPENALEX_API_KEY=isi_key_kamu           # Windows CMD
$env:OPENALEX_API_KEY="isi_key_kamu"        # Windows PowerShell
```

Kredensial Claude API (hanya untuk `extract_llm.py --provider anthropic`):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## 2. Jalur A — OpenAlex

```bash
# (a) Cari kandidat topik dari kata kunci -> data/topics_candidates.csv
python harvest_openalex.py topics --out data --mailto email@kamu.ac.id

# (b) BUKA data/topics_candidates.csv, review kolom `include` (1 = ambil, 0 = buang).
#     Topik dari field Computer Science/Mathematics/Decision Sciences sudah diberi 1
#     otomatis, tapi tetap periksa satu per satu. Simpan daftar final ini:
#     ini akan jadi lampiran metodologi skripsimu.

# (c) Cek jumlah & estimasi biaya dulu
python harvest_openalex.py count --out data --country ID --from-year 2018

# (d) Harvest (bisa dihentikan & dilanjutkan kapan saja)
python harvest_openalex.py harvest --out data --country ID --from-year 2018 --mailto email@kamu.ac.id

# (e) Ubah ke CSV
python harvest_openalex.py flatten --out data
```

Opsi berguna:
- `--subfields 1702,1707` : pakai subfield langsung, tanpa file topik (1702 = Artificial Intelligence).
- `--primary-only` : hanya cocokkan primary topic (lebih presisi, lebih sedikit hasil).
- `--institution I123456789` : batasi ke satu kampus (cari ID-nya di https://api.openalex.org/institutions?search=nama+kampus).
- `--require-abstract` : hanya works yang punya abstrak di OpenAlex.
- `--max-records 500` : uji coba kecil dulu.
- `--country ''` : tanpa batasan negara (hasil bisa sangat besar, cek `count` dulu).

Biaya: sekitar US$0,0001 per halaman (100 works). Kuota gratis ≈ US$1/hari per key,
setara kira-kira sampai ratusan ribu works per hari. Jika kuota habis, jalankan lagi
besok; skrip melanjutkan dari posisi terakhir.

## 3. Jalur B — OAI-PMH jurnal nasional

```bash
# (a) Isi journals.txt (lihat petunjuk di dalam file). Pola OJS 3:
#     https://<domain>/index.php/<kode-jurnal>/oai | Nama Jurnal
# (b) Uji semua endpoint
python harvest_oai.py check --journals journals.txt
# (c) Harvest + tandai artikel data science
python harvest_oai.py harvest --journals journals.txt --out data --mailto email@kamu.ac.id
```

Semua artikel disimpan; artikel data science ditandai `ds_match=1` berdasarkan
`keywords_ds.txt`. Kalau penandaan kurang tepat, ubah daftar kata kunci lalu:

```bash
python harvest_oai.py flatten --out data --min-matches 2
```

Tips memilih jurnal: ambil jurnal informatika/ilmu komputer/statistika dari daftar
SINTA (misalnya S1–S4), sehingga filter kata kunci bekerja pada korpus yang sudah relevan.

## 4. Jalur C — PDF lengkap + halaman depan (`harvest_pdf.py`)

`works.csv` dari OpenAlex belum menyimpan URL PDF, jadi langkah `resolve` menanyakan ulang
status open access ke OpenAlex per 100 ID (~1.200 request untuk 116 ribu works, sangat murah).
Works OAI digabung lewat DOI, karena halaman OJS sering punya PDF walau OpenAlex tidak.

```bash
python harvest_pdf.py resolve  --out data --mailto email@kamu.ac.id
python harvest_pdf.py download --out data --mailto email@kamu.ac.id --limit 50   # uji coba
python harvest_pdf.py download --out data --mailto email@kamu.ac.id              # semua (resumable)
python harvest_pdf.py extract  --out data
python harvest_pdf.py stats    --out data
```

Opsi berguna:
- `resolve --only-ids data/subset/works.csv` : hanya works di subset (hemat waktu & disk).
- `resolve --from-year 2020` : batasi tahun.
- `download --workers 4 --delay 1.5` : thread & jeda minimum per host (jangan terlalu agresif).
- `download --retry-failed` : ulangi yang gagal (mis. jaringan putus).
- `extract --delete-pdf` : simpan teksnya saja, hapus PDF (hemat disk).

Output di `data/pdf/`:

| File | Isi |
|---|---|
| `candidates.csv` | work_id, status OA, lisensi, kandidat URL PDF & halaman artikel |
| `files/<work_id>.pdf` | PDF hasil unduhan (hanya open access) |
| `download_log.csv` | status per work: ok, closed, robots_blocked, http_403, html_no_pdf_link, ... |
| `landing_meta.jsonl` | meta tag halaman artikel (citation_title/author/abstract/keywords, DC.*) |
| `pdf_front.csv` | abstrak & kata kunci EN/ID dari halaman depan PDF + judul/penulis/afiliasi/abstrak dari halaman artikel |
| `text/<work_id>.txt` | teks lengkap PDF (halaman dipisah `\f`) |
| `pdf_report.txt` | statistik keberhasilan per oa_status, tahun, dan host (untuk BAB IV) |

Catatan:
- Karya tertutup (`is_oa=0`) tidak diunduh. Proteksi bot, login, dan CAPTCHA tidak ditembus;
  host yang terus membalas 403/429 dihentikan otomatis pada run itu.
- PDF hasil scan tidak punya lapisan teks (`text_layer=0`) dan butuh OCR terpisah.
- Pemotongan abstrak dari PDF bersifat heuristik; validasi dengan sampel manual.
- PDF tetap milik penerbit/penulisnya: pakai untuk analisis teks, jangan didistribusikan ulang.

## 5. Gabungkan & deduplikasi

```bash
python merge_dedup.py --data data                 # -> data/merged/ + merge_report.txt
python merge_dedup.py --data data --link-names    # opsional: gabung nama OAI ke ID OpenAlex (cocok tepat 1)
```

## 6. Ekstraksi entitas (`extract_llm.py`)

```bash
python extract_llm.py sample   --data data --n 100        # template gold standard + petunjuk anotasi
python extract_llm.py estimate --data data                # perkiraan biaya per model (tanpa API)
python extract_llm.py run      --data data --provider kamus            # baseline gratis
python extract_llm.py run      --data data --limit 30                  # pilot Claude (default claude-opus-5-6)
python extract_llm.py report   --data data                             # biaya asli per karya + proyeksi
python extract_llm.py run      --data data --mode batch                # sisanya via Batches API (-50%)
python extract_llm.py fetch    --data data --wait
python extract_llm.py evaluate --data data --gold data/extract/gold_annotated.csv
python extract_llm.py flatten  --data data                             # -> data/extract/mentions.csv
```

- Model default `claude-opus-5-6` (butuh retensi data 30 hari di organisasi API-mu). Pilih model
  lain dengan `--model claude-sonnet-5-6` atau `--model claude-haiku-5-5`; bandingkan dulu
  kualitasnya dengan `evaluate` pada data anotasi sebelum memakai model yang lebih murah.
- Mode sync mengaktifkan *server-side fallback* (`fallbacks="default"`) untuk Opus/Sonnet;
  Batches API tidak mendukung fallback, jadi karya yang ditolak tercatat `stop_reason:refusal`.
- Gratis: `--provider ollama --model qwen2.5:7b` (butuh Ollama) atau `--provider kamus`.
- `--only-ids <csv>` membatasi ke karya tertentu (mis. karya gold standard).

## 7. Normalisasi entitas

```bash
python normalize_entities.py --data data
```

Periksa `data/kg/normalization_review.csv`, koreksi lewat `data/kg/entity_overrides.csv`
(`type,dari,ke`) dan `data/kg/entity_stoplist.csv`, lalu jalankan ulang. Angka sebelum/sesudah
ada di `normalization_report.txt`.

## 8. Knowledge graph & rekomendasi (`kgrec.py`)

```bash
python kgrec.py stats     --data data                                   # statistik graph (BAB IV)
python kgrec.py search    --data data --q "santoso"
python kgrec.py recommend --data data --author A5012345678 -k 10 --method hibrida
python kgrec.py explain   --data data --a A5012345678 --b A5087654321
python kgrec.py query     --data data --text "analisis sentimen ulasan aplikasi IndoBERT"
python kgrec.py similar   --data data --work W4321
python kgrec.py export-interests --data data                            # relasi MEMINATI
```

Metode: `teks` (M1, TF-IDF), `konten` (M2-K, meta-path), `sosial` (M2-S, Adamic–Adar),
`graph` (M2), `hibrida` (M3, default), `fastrp` (M4), `populer`, `random`.
Bobot waktu: `w(p) = 0.5 ** ((T - tahun_p) / h)`, default `--half-life 3` (0 = tanpa).

## 9. Evaluasi (`evaluate.py`)

```bash
python evaluate.py sensitivity --data data                       # pilih h/alpha/gamma di split VALIDASI
python evaluate.py offline --data data --params data/eval/sensitivity/best_params.json --ablation
python evaluate.py offline --data data --institution I4210110001 # internal satu kampus
python evaluate.py expert-kit   --data data --institution I4210110001 --n 10
python evaluate.py expert-score --data data --sheets penilai_A.csv penilai_B.csv
```

Hasil di `data/eval/` (CSV, Markdown, PNG) siap dipindah ke BAB IV.

## 10. Neo4j / AuraDB

```bash
$env:NEO4J_PASSWORD="password_kamu"
python upload_aura.py --data data --dry-run                       # hitung node/relasi
python upload_aura.py --data data --wipe --yes                    # Neo4j Desktop / Docker
python upload_aura.py --data data --recommend A5012345678         # demo query Cypher
python make_subset.py --data data --max-works 4000                # AuraDB Free
python upload_aura.py --subset data/subset --uri neo4j+s://xxxx.databases.neo4j.io --interests data/kg/interests.csv
```

Query untuk Neo4j Browser ada di `cypher/queries.cypher` (rekomendasi, jalur bukti, tren
metode, statistik; GDS FastRP/GraphSAGE opsional). Rekomendasi Cypher menghasilkan urutan
yang sama dengan `kgrec.py --method konten` (diuji otomatis).

## 11. Prototipe web

```bash
python app.py --data data --params data/eval/sensitivity/best_params.json
# buka http://localhost:8000
```

Ingin mencoba tanpa data asli? Jalankan pipeline pada data sintetis:

```bash
python tools/make_synthetic.py --out demo_data
python merge_dedup.py --data demo_data --link-names
python extract_llm.py run --data demo_data --provider kamus
python extract_llm.py flatten --data demo_data --provider kamus
python normalize_entities.py --data demo_data
python app.py --data demo_data
```

Pratinjau statis tanpa server (mesin rekomendasi diporting ke JavaScript, hasilnya diuji sama
dengan Python):

```bash
python tools/export_preview.py --data demo_data --out preview --single   # preview/graphsada_preview.html
```

## 12. Struktur output

```
data/
├── openalex/                # harvest_openalex.py flatten
├── oai/                     # harvest_oai.py
├── pdf/                     # harvest_pdf.py (pdf_front.csv, pdf_report.txt, ...)
├── merged/                  # merge_dedup.py: works, authorships, authors, merge_map, merge_report.txt
├── extract/                 # extract_llm.py: raw/*.jsonl, mentions.csv, gold_template.csv, eval/
├── kg/                      # normalize_entities.py + kgrec.py: entities, work_entities, interests,
│                            #   normalization_report.txt, graph_stats.json, cache/
└── eval/                    # evaluate.py: offline_T*/, sensitivity/, expert/
```

## 13. Pengujian

```bash
pip install pytest
python -m pytest tests -q
# uji integrasi Neo4j (MENGHAPUS isi DB tujuan):
NEO4J_TEST_URI=bolt://localhost:7687 NEO4J_TEST_PASSWORD=... python -m pytest tests/test_neo4j.py
```

## 14. Etika & batasan

- OpenAlex (CC0) dan OAI-PMH memang disediakan untuk diambil mesin; tetap gunakan jeda
  (`--delay`) dan cantumkan email di `--mailto`.
- Jangan menambahkan scraping Google Scholar ke pipeline ini (dilarang ToS Google).
- Penulis dari OAI hanya berupa nama (ID `NAME:...`), sehingga nama yang sama belum tentu
  orang yang sama, dan satu orang bisa muncul dengan beberapa ejaan. Laporkan ini sebagai
  keterbatasan, atau cocokkan manual ke ID OpenAlex/SINTA untuk peneliti di kampusmu.
- Penandaan data science di jalur OAI berbasis kata kunci; validasi dengan sampel manual
  dan laporkan presisinya.
- Abstrak dikirim ke Claude API bila memakai `--provider anthropic`; abstrak publikasi bersifat
  publik, tetapi sebutkan pemrosesan ini di BAB III. Alternatif lokal: `--provider ollama`.
- Data sintetis (`tools/make_synthetic.py`) hanya untuk uji & demo, jangan dilaporkan sebagai hasil.
