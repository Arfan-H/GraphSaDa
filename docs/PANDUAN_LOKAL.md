# Panduan Menjalankan Pipeline di Laptop (Windows PowerShell)

Panduan ini melanjutkan dari kondisi sekarang: `data/openalex/` sudah ada (±116 ribu karya)
dan `harvest_pdf.py resolve` sudah/sedang berjalan. Semua perintah dijalankan dari folder
repo (mis. `C:\Users\HTL\Downloads\ds_harvester1\ds_harvester`), yang berisi folder `data`.

> Perintah di bawah memakai sintaks PowerShell. Untuk CMD, ganti `$env:NAMA="nilai"` dengan
> `set NAMA=nilai`.

## 0. Persiapan sekali

```powershell
git pull                              # ambil versi terbaru dari branch skripsi
python --version                      # minimal 3.10
pip install -r requirements.txt
python -m pytest tests -q             # opsional: pastikan semuanya hijau (butuh: pip install pytest)
```

Kalau ingin mencoba alurnya dulu tanpa menyentuh data asli, jalankan semua langkah pada data
sintetis (`demo_data`) seperti di README bagian 11. Data sintetis hanya untuk mencoba, bukan
untuk dilaporkan.

## 1. Lengkapi korpus (opsional tapi disarankan)

```powershell
python harvest_oai.py harvest --journals journals.txt --out data --mailto email@kamu   # jurnal OJS
python harvest_pdf.py download --out data --mailto email@kamu                          # PDF open access
python harvest_pdf.py extract --out data
```

Tujuannya mengisi abstrak yang kosong. Kalau waktu terbatas, langkah ini boleh dilewati.

## 2. Gabung & deduplikasi

```powershell
python merge_dedup.py --data data
```

**Cek:** `data/merged/merge_report.txt`. Angka di file ini masuk Tabel 4.1 (statistik data):
jumlah karya, persentase berabstrak, sumber, dan penulis berbasis nama.

## 3. Gold standard ekstraksi (kerjakan paralel dengan langkah 4)

```powershell
python extract_llm.py sample --data data --n 100
```

Buka `data/extract/gold_template.csv` di Excel, baca `PETUNJUK_ANOTASI.md`, isi kolom
entitas, lalu simpan sebagai `gold_annotated.csv`. Idealnya dua orang menganotasi secara
terpisah, lalu hitung kesepakatannya:

```powershell
python extract_llm.py evaluate --data data --gold anotator_A.csv --gold2 anotator_B.csv
```

## 4. Ekstraksi entitas

```powershell
# a. baseline gratis (detik-menit)
python extract_llm.py run --data data --provider kamus

# b. kredensial Claude API (lihat README bagian 1), lalu perkiraan biaya
python extract_llm.py estimate --data data

# c. pilot kecil pada karya gold standard -> biaya asli & kualitas
python extract_llm.py run --data data --only-ids data/extract/gold_annotated.csv
python extract_llm.py report --data data
python extract_llm.py evaluate --data data --gold data/extract/gold_annotated.csv
python extract_llm.py evaluate --data data --provider kamus --gold data/extract/gold_annotated.csv
```

Bandingkan F1 LLM dengan kamus (Tabel 4.2). Bila ingin menghemat, ulangi langkah (c) dengan
`--model claude-sonnet-5-6` atau `--model claude-haiku-5-5`, lalu pilih model berdasarkan F1
**dan** proyeksi biaya dari `report`. Keputusan model ada di tanganmu; catat alasannya di BAB III.

```powershell
# d. sisa korpus lewat Batches API (biaya 50%, selesai <= 24 jam)
python extract_llm.py run --data data --mode batch
python extract_llm.py fetch --data data --wait          # boleh dihentikan & dijalankan lagi nanti
python extract_llm.py run --data data --mode batch --retry-failed   # ulangi yang gagal, jika ada
python extract_llm.py flatten --data data
```

Pakai `--model` yang sama di semua perintah ini bila kamu memilih model selain default.

## 5. Normalisasi entitas

```powershell
python normalize_entities.py --data data
```

**Cek:** buka `data/kg/normalization_review.csv` (gabungan entitas), urutkan dari `n_mentions`
terbesar, dan periksa 50–100 klaster teratas. Gabungan yang salah dipisahkan dengan menambah
baris di `entity_stoplist.csv` atau `entity_overrides.csv`, lalu jalankan ulang perintah di
atas. Angka sebelum/sesudah ada di `normalization_report.txt` (Tabel 4.3).

## 6. Statistik graph & coba rekomendasi

```powershell
python kgrec.py stats --data data
python kgrec.py search --data data --q "nama dosen"
python kgrec.py recommend --data data --author <ID dari search> -k 10
python kgrec.py query --data data --text "deteksi hoaks berita online dengan IndoBERT"
```

`data/kg/graph_stats.json` dipakai untuk Tabel 4.4. ID institusi kampusmu dapat dilihat di
`data/openalex/institutions.csv` (kolom `institution_id`).

## 7. Evaluasi

```powershell
python evaluate.py sensitivity --data data
python evaluate.py offline --data data --params data/eval/sensitivity/best_params.json --ablation
python evaluate.py offline --data data --params data/eval/sensitivity/best_params.json --institution <ID kampus> --out data/eval/offline_kampus
```

Hasilnya ada di `data/eval/offline_T*/`. `results.md` berisi tabel utama dan ablasi beserta
uji Wilcoxon, `ndcg_vs_k.png` dan `recall_vs_k.png` adalah grafik, dan
`sensitivity/sensitivity.png` berisi kurva *half-life* dan alpha.

**Penilaian pakar:**

```powershell
python evaluate.py expert-kit --data data --params data/eval/sensitivity/best_params.json --institution <ID kampus> --n 10
```

Bagikan `lembar_penilaian.csv` dan `PETUNJUK_PENILAIAN.md` ke 3–5 dosen. **Jangan** bagikan
`kunci.csv`. Setelah kembali, jalankan:

```powershell
python evaluate.py expert-score --data data --sheets penilai_A.csv penilai_B.csv penilai_C.csv
```

## 8. Neo4j

Neo4j Desktop (gratis) atau Docker: buat database, catat password, lalu:

```powershell
$env:NEO4J_PASSWORD="password_kamu"
python upload_aura.py --data data --dry-run
python upload_aura.py --data data --wipe --yes
python upload_aura.py --data data --recommend <ID peneliti>
```

Relasi `MIRIP` (rekomendasi tersimpan, untuk visual di Neo4j Bloom/Browser) bersifat opsional:
tambahkan `--similar-k 10 --similar-min-works 3` pada perintah muat. Untuk korpus penuh,
langkah ini bisa makan 10–20 menit karena rekomendasi dihitung untuk setiap peneliti.

Untuk AuraDB Free, data harus dipotong dulu:
`python make_subset.py --data data --max-works 4000`, lalu
`python upload_aura.py --subset data/subset --uri neo4j+s://xxxx.databases.neo4j.io --interests data/kg/interests.csv`.

Buka Neo4j Browser dan jalankan query dari `cypher/queries.cypher` untuk tangkapan layar BAB IV.

## 9. Prototipe web

```powershell
python app.py --data data --params data/eval/sensitivity/best_params.json
```

Buka http://localhost:8000. Pemuatan pertama membangun model (lalu disimpan di
`data/kg/cache/`), sehingga pemuatan berikutnya lebih cepat.

Untuk demo tanpa server (mis. di laptop penguji), buat satu file HTML yang berjalan offline:
`python tools/export_preview.py --data data --out preview --single`. File ini memuat seluruh
data (nama, judul, abstrak), jadi pertimbangkan siapa yang menerimanya.

## Peta hasil ke BAB IV

| BAB IV | Sumber |
|---|---|
| 4.1 Statistik data | `data/merged/merge_report.txt`, `data/pdf/pdf_report.txt` |
| 4.2 Kualitas ekstraksi (E1) | `data/extract/eval/*_eval.md`, `*_errors.csv` |
| 4.3 Normalisasi | `data/kg/normalization_report.txt`, `normalization_review.csv` |
| 4.4 Knowledge graph | `data/kg/graph_stats.json`, tangkapan layar Neo4j Browser |
| 4.5 Rekomendasi (E2) | `data/eval/offline_T*/results.md`, `significance.csv`, grafik PNG |
| 4.6 Pengaruh temporal (RQ3) | bagian ablasi `results.md`, `data/eval/sensitivity/` |
| 4.7 Penilaian pakar (E3) | `data/eval/expert/expert_results.md` |
| 4.8 Studi kasus | `kgrec.py explain`, panel "jalur bukti" di web |
| 4.9 Prototipe | tangkapan layar `app.py`, uji kotak hitam |

## Perkiraan waktu (diukur pada data sintetis ±91 ribu karya, ±51 ribu penulis)

| Langkah | Waktu |
|---|---|
| merge_dedup | ±10 detik |
| ekstraksi kamus | ±45 detik |
| normalisasi | ±10 detik |
| kgrec stats | ±8 detik |
| export-interests | ±40 detik |
| evaluasi offline (2.000 query, 8 metode) | ±1 menit |
| sensitivitas (500 query, 6 h × 44 kombinasi alpha/gamma) | ±1,5 menit (2.000 query: ±6 menit) |
| membangun model untuk web (`app.py`, pertama kali) | ±10 detik, memori puncak ±850 MB |
| satu rekomendasi di web | 5–25 milidetik |

Laptop yang lebih lambat bisa butuh 2–3 kali lipat. Ekstraksi LLM bergantung pada API
(mode batch: beberapa jam).

## Masalah umum

- **`[ERROR] Kredensial ditolak`:** jalankan `ant auth login` atau set `ANTHROPIC_API_KEY`.
- **`stop_reason:refusal` pada sebagian karya:** wajar dalam jumlah kecil. Ulangi dengan
  `run --retry-failed` (mode sync memakai fallback otomatis).
- **Evaluasi: "Query < 10":** tahun data terlalu sedikit. Coba `--test-years 3` atau
  `--min-train-works 1`.
- **Hasil rekomendasi didominasi mahasiswa satu karya:** naikkan `--min-works` atau filter
  "Min. karya" di web.
- **Neo4j `ServiceUnavailable`:** pastikan database sudah *Start* dan URI/password benar.
