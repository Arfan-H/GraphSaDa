# BAB III METODOLOGI PENELITIAN (draf)

> Draf ini ditulis mengikuti implementasi di repositori ini. Setiap rumus, parameter, dan
> skenario evaluasi di bawah sama dengan yang dijalankan skrip, sehingga BAB IV tinggal
> mengisi angka. Bagian bertanda **[ISI]** diisi setelah data asli diproses. Sesuaikan gaya
> selingkung dengan pedoman skripsi prodi.

## 3.1 Kerangka Penelitian

Penelitian ini merupakan penelitian terapan (*applied research*) dengan pendekatan kuantitatif.
Sebuah sistem dibangun, lalu kinerjanya diukur dan dibandingkan dengan pembanding (*baseline*)
memakai protokol evaluasi yang dapat diulang. Alur penelitian ditunjukkan pada Gambar 3.1.

```mermaid
flowchart LR
  A[Pengumpulan data<br/>OpenAlex API, OAI-PMH, PDF OA] --> B[Penggabungan &<br/>deduplikasi]
  B --> C[Ekstraksi entitas<br/>LLM: topik, metode,<br/>dataset, objek]
  C --> D[Normalisasi &<br/>entity resolution]
  D --> E[Konstruksi<br/>knowledge graph]
  E --> F[Pembobotan<br/>temporal]
  F --> G[Model rekomendasi<br/>M1-M4 + penjelasan]
  G --> H[Evaluasi<br/>E1-E4]
  G --> I[Prototipe web<br/>+ Neo4j]
```

*Gambar 3.1 Alur penelitian.*

Pemetaan tahap ke artefak yang dihasilkan:

| Tahap | Skrip | Keluaran utama |
|---|---|---|
| Pengumpulan data | `harvest_openalex.py`, `harvest_oai.py`, `harvest_pdf.py` | `data/openalex/*.csv`, `data/oai/*.csv`, `data/pdf/pdf_front.csv` |
| Penggabungan & deduplikasi | `merge_dedup.py` | `data/merged/*.csv`, `merge_report.txt` |
| Ekstraksi entitas | `extract_llm.py` | `data/extract/mentions.csv` |
| Normalisasi entitas | `normalize_entities.py` | `data/kg/entities.csv`, `work_entities.csv`, `normalization_report.txt` |
| Konstruksi KG & rekomendasi | `kgrec.py`, `upload_aura.py` | model, `interests.csv`, basis data Neo4j |
| Evaluasi | `extract_llm.py evaluate`, `evaluate.py` | `data/eval/**` |
| Prototipe | `app.py`, `web/` | aplikasi web |

## 3.2 Pengumpulan Data

### 3.2.1 OpenAlex

Sumber utama adalah OpenAlex (Priem dkk., 2022), indeks ilmiah terbuka berlisensi CC0 yang
menyediakan ID penulis dan institusi yang sudah didisambiguasi serta klasifikasi topik.
Pengambilan dilakukan lewat API dengan kriteria:

1. **Topik:** daftar topik OpenAlex bidang data science, dipilih dari hasil pencarian
   kata kunci (mis. *machine learning*, *text mining*, *recommender system*) lalu
   ditinjau manual. Daftar final dilampirkan (Lampiran **[ISI]**).
2. **Afiliasi:** minimal satu penulis berafiliasi dengan institusi di Indonesia
   (`authorships.institutions.country_code:ID`).
3. **Tahun:** 2018 sampai **[ISI]**; jenis karya *article*.

Pengambilan memakai *cursor pagination* dan dapat dilanjutkan bila terputus. Hasilnya
diratakan menjadi tabel `works`, `authors`, `authorships`, `institutions`, `topics`, dan
`work_topics`. Abstrak OpenAlex disimpan sebagai *inverted index* sehingga direkonstruksi
dengan mengurutkan kata menurut posisinya.

### 3.2.2 OAI-PMH jurnal nasional

Banyak jurnal nasional (terutama yang tidak ber-DOI) tidak lengkap di OpenAlex, dan
abstraknya sering kosong. Karena itu metadata jurnal OJS diambil dengan protokol OAI-PMH
(Lagoze dkk., 2002), memakai verb `ListRecords` dan format Dublin Core (`oai_dc`). Elemen
`dc:description` berisi abstrak, sering dalam dua bahasa. Artikel bertopik data science
ditandai dengan pencocokan kata kunci, dan presisi penandaan ini diperiksa pada sampel
**[ISI: n]** artikel.

### 3.2.3 PDF open access dan halaman artikel

Untuk karya yang abstraknya masih kosong, dicari URL PDF *open access* lewat OpenAlex
(`best_oa_location`, `locations`) dan halaman artikel OJS (meta `citation_pdf_url`).
Pengunduhan mematuhi `robots.txt`, memberi jeda per server, dan tidak menembus proteksi
akses. Bagian abstrak dan kata kunci diambil dari halaman depan PDF dengan heuristik penanda
bagian ("Abstrak", "Abstract", "Kata kunci", "Keywords"), sedangkan meta tag halaman artikel
(`citation_*`, `DC.*`) memberi abstrak alternatif.

### 3.2.4 Etika dan perlindungan data

Data yang diambil hanya metadata publikasi yang tersedia publik. Email dalam teks PDF
disamarkan, dan sistem tidak menampilkan data pribadi selain nama penulis dan afiliasi
yang memang tercantum di publikasi. Pengolahan nama tetap tunduk pada UU No. 27 Tahun 2022
tentang Pelindungan Data Pribadi, sehingga izin penggunaan dari **[ISI: prodi/perpustakaan]**
dilampirkan.

## 3.3 Penggabungan dan Deduplikasi

Record OAI dicocokkan ke karya OpenAlex secara berurutan:

1. **DOI**, setelah dinormalisasi (huruf kecil, tanpa awalan `https://doi.org/`);
2. bila DOI tidak ada atau tidak cocok, **judul ternormalisasi** (huruf kecil, hanya
   alfanumerik) dengan selisih tahun paling banyak satu, dan hanya bila kandidatnya tunggal.

Record yang cocok mengisi abstrak OpenAlex yang kosong (abstrak dipilih sesuai bahasa
karya). Record yang tidak cocok menjadi karya baru. Penulis dari OAI hanya berupa nama,
sehingga diberi ID `NAME:<nama ternormalisasi>` setelah gelar akademik dibuang (mis.
"Santoso, Budi, S.Kom., M.Kom." menjadi "Budi Santoso"). Penggabungan nama ke ID OpenAlex
hanya dilakukan bila nama lengkap (minimal dua kata, tanpa inisial) cocok dengan tepat satu
penulis OpenAlex. Jumlahnya dilaporkan sebagai keterbatasan disambiguasi. Abstrak yang
masih kosong diisi dari PDF lalu dari halaman artikel. Statistik tiap langkah dicatat di
`merge_report.txt` (Tabel 4.1).

## 3.4 Ekstraksi Entitas

### 3.4.1 Skema entitas

Dari judul, kata kunci, dan abstrak setiap karya diekstrak empat tipe entitas:

| Tipe | Definisi | Contoh |
|---|---|---|
| Topik | tugas/masalah penelitian yang dikerjakan | analisis sentimen, klasifikasi citra |
| Metode | algoritma, model, atau teknik yang dipakai, diusulkan, atau dibandingkan | SVM, IndoBERT, K-Means, AHP |
| Dataset | dataset bernama atau sumber data konkret | Twitter, ulasan Google Play, data BPS |
| Objek | objek, populasi, atau domain dunia nyata yang diteliti | ulasan aplikasi, harga cabai, UMKM |

Metrik evaluasi, perangkat lunak, dan istilah payung (*machine learning*, *data mining*)
tidak dihitung sebagai metode bila metode yang lebih spesifik disebut. Hasil penelitian
(mis. "akurasi 92%") sengaja tidak dijadikan node, karena nilainya unik per karya dan tidak
menghubungkan dua peneliti.

### 3.4.2 Ekstraksi dengan LLM

Ekstraksi memakai *large language model* (LLM) dengan keluaran terstruktur (*structured
output*): model dipaksa menghasilkan JSON yang sesuai skema. Tiap entitas memuat tiga
medan:

- `text`: entitas persis seperti tertulis;
- `canonical_en`: nama baku bahasa Inggris (huruf kecil, bentuk tunggal, singkatan
  diekspansi);
- `acronym`: singkatan bila ada.

Medan `canonical_en` membuat abstrak berbahasa Indonesia dan Inggris berbagi node yang sama
(mis. "jaringan saraf konvolusional" dan "CNN" sama-sama menjadi "convolutional neural
network").

Instruksi (*system prompt*) memuat definisi tipe, aturan ekstraksi, dan dua contoh (satu
abstrak berbahasa Indonesia, satu berbahasa Inggris). Pengaturan yang dipakai:
model **[ISI: mis. claude-opus-5-6]**, tingkat *effort* **[ISI: low]**, maksimal 5 entitas per
tipe, dan *prompt caching* untuk bagian instruksi. Pemrosesan massal memakai *Message
Batches API*. Respons dengan alasan berhenti selain `end_turn` (mis. keluaran terpotong atau
gagal memenuhi skema) dikirim ulang paling banyak dua kali.

Sebagai pembanding, ekstraksi juga dijalankan dengan dua cara lain:
(a) **kamus**, yaitu pencocokan daftar istilah data science dwibahasa (`kamus_entitas.json`,
201 entri); dan (b) opsional, **model lokal** via Ollama.

### 3.4.3 Gold standard

Sebanyak **[ISI: 100]** karya diambil secara terstratifikasi menurut bahasa dan periode tiga
tahun, lalu dianotasi manual oleh **[ISI: dua]** anotator dengan pedoman yang sama dengan
instruksi LLM (`PETUNJUK_ANOTASI.md`). Kesepakatan antaranotator dihitung dengan F1
(anotator A sebagai acuan, B sebagai pembanding), dan selisihnya didiskusikan untuk membentuk
gold standard final.

## 3.5 Normalisasi dan *Entity Resolution*

Hasil ekstraksi dinormalisasi per tipe secara berurutan:

1. **Kunci dasar:** huruf kecil, ASCII, tanda baca, buang awalan/akhiran generik
   ("metode", "algoritma", "algorithm", "classifier"), ejaan Inggris Britania ke Amerika.
2. **Bentuk jamak & kunci rapat:** "machines" digabung ke "machine" hanya bila bentuk
   tunggalnya ada di korpus; kunci tanpa spasi/tanda hubung/titik menyatukan "k-means" dan
   "kmeans", juga "C4.5" dan "C45".
3. **Kosakata baku (kamus):** alias di kamus dipetakan ke nama bakunya.
4. **Singkatan:** sebuah singkatan digabung ke ekspansinya bila ekspansi itu dominan
   (≥ 70% kemunculan bersama).
5. **Kemiripan string:** cosine vektor karakter 2–3-gram ≥ 0,88, dibandingkan di dalam blok
   empat huruf awal. Penggabungan dibatalkan bila angka di kedua nama berbeda (YOLOv5 ≠
   YOLOv8) atau nama lebih pendek dari enam karakter.
6. **Koreksi manual:** daftar `entity_overrides.csv` dan `entity_stoplist.csv` hasil
   peninjauan `normalization_review.csv`.

Dampak normalisasi diukur dengan jumlah entitas sebelum dan sesudah normalisasi, proporsi
entitas yang hanya muncul di satu karya (*singleton*), jumlah karya yang berbagi entitas
dengan karya lain, dan jumlah komponen terhubung graph bipartit karya–entitas (Tabel 4.3).

## 3.6 Konstruksi Knowledge Graph

Knowledge graph dimodelkan sebagai *labeled property graph* (Gambar 3.2) dan disimpan di
Neo4j.

```mermaid
graph LR
  P((Peneliti)) -- MENULIS --> W[Publikasi]
  P -- BERAFILIASI --> I[Institusi]
  W -- TERBIT_DI --> V[Venue]
  W -- MEMBAHAS --> T1[Topik OpenAlex]
  W -- MEMBAHAS --> T2[Topik]
  W -- MENGGUNAKAN_METODE --> M[Metode]
  W -- MENGGUNAKAN_DATASET --> D[Dataset]
  W -- MENELITI_OBJEK --> O[Objek]
  P -. "MEMINATI {bobot, tahun_terakhir}" .-> M
```

*Gambar 3.2 Skema knowledge graph. Relasi MEMINATI adalah relasi turunan (Subbab 3.7).*

Publikasi menjadi pusat (*hub*): yang memakai metode adalah publikasinya, bukan topiknya.
Relasi peneliti ke entitas diturunkan dari publikasi. Keunikan node dijaga dengan
*constraint* pada ID. Statistik graph yang dilaporkan meliputi jumlah node dan relasi per
tipe, sebaran jumlah karya per peneliti, dan komponen terhubung (Tabel 4.4).

## 3.7 Pembobotan Temporal

Minat peneliti berubah seiring waktu, sehingga publikasi baru diberi bobot lebih besar
dengan peluruhan eksponensial berbasis *half-life* (lihat Ding & Li, 2005):

$$w(p) = 0{,}5^{\,(T - t_p)/h}$$

dengan $t_p$ tahun publikasi, $T$ tahun acuan (tahun batas data latih pada evaluasi, atau
tahun terbaru pada sistem), dan $h$ *half-life* dalam tahun. Publikasi berumur $h$ tahun
berbobot 0,5, berumur $2h$ tahun berbobot 0,25, dan seterusnya. Bila $h = \infty$, semua
bobot bernilai 1 (tanpa peluruhan).

Minat peneliti $r$ terhadap entitas $k$ bertipe $\tau$ adalah

$$I_\tau(r,k) = \sum_{p \in P(r)} w(p)\, a(p,k)$$

dengan $P(r)$ himpunan karya $r$ dan $a(p,k)$ bobot relasi karya–entitas (skor topik
OpenAlex, atau 1 untuk entitas hasil ekstraksi). Entitas generik diturunkan bobotnya dengan
IDF tingkat peneliti:

$$\mathrm{idf}_\tau(k) = \ln\frac{1+N}{1+\mathrm{df}_\tau(k)} + 1$$

dengan $N$ jumlah peneliti dan $\mathrm{df}_\tau(k)$ jumlah peneliti yang berminat pada $k$.
Vektor minat ternormalisasi $X_\tau(r) = \frac{I_\tau(r)\odot \mathrm{idf}_\tau}{\lVert I_\tau(r)\odot \mathrm{idf}_\tau \rVert_2}$
disimpan sebagai relasi `MEMINATI` (properti `bobot` = $I$, `bobot_norm` = $X$).

## 3.8 Metode Rekomendasi

Untuk peneliti acuan $a$ dan kandidat $b$ ($b \ne a$, $b$ belum pernah menjadi rekan penulis
$a$), dihitung skor berikut. Kandidat yang namanya identik dengan $a$ setelah normalisasi juga
disingkirkan, karena hampir pasti orang yang sama yang tercatat dua kali (ID OpenAlex dan nama
dari OAI). Urutan akhir memakai skor yang dibulatkan enam desimal, dan skor seri dipecah berdasarkan
indeks, sehingga hasilnya deterministik.

**B0, B1 (batas bawah).** Acak, dan popularitas $\log(1+|P(b)|)$.

**M1, teks.** Tiap publikasi direpresentasikan dengan TF-IDF (Salton & Buckley, 1988) atas
judul dan abstrak (unigram, *sublinear tf*, stopword Indonesia+Inggris, `min_df` = 2,
`max_df` = 0,5). Profil peneliti adalah jumlah vektor publikasinya, dinormalisasi L2.
Skornya $S_{\text{teks}}(a,b) = \cos(R_a, R_b)$. Inilah pendekatan yang umum dipakai
penelitian rekomendasi dosen pembimbing.

**M2-K, graph konten (meta-path).** Kemiripan lewat jalur
Peneliti–Publikasi–Entitas–Publikasi–Peneliti, dihitung per tipe entitas lalu dijumlahkan
dengan bobot tipe $\beta_\tau$ (Sun dkk., 2011):

$$S_{\text{konten}}(a,b) = \sum_{\tau} \beta_\tau \, X_\tau(a)\cdot X_\tau(b)$$

dengan $\beta$ = {topik OpenAlex: 1; topik: 1; metode: 1; dataset: 0,5; objek: 0,5}.

**M2-S, graph sosial.** Indeks Adamic–Adar pada graph co-author (Adamic & Adar, 2003;
Liben-Nowell & Kleinberg, 2007), yang menangkap pola "rekan dari rekan":

$$S_{\text{sosial}}(a,b) = \sum_{z \in \Gamma(a)\cap\Gamma(b)} \frac{1}{\ln \max(|\Gamma(z)|, 2)}$$

**M2, graph.** $S_{\text{graph}} = (1-\gamma)\,\mathrm{mm}(S_{\text{konten}}) + \gamma\,\mathrm{mm}(S_{\text{sosial}})$,
dengan $\mathrm{mm}$ normalisasi min–max per query atas himpunan kandidat.

**M3, hibrida.** $S_{\text{hibrida}} = \alpha\, S_{\text{graph}} + (1-\alpha)\,\mathrm{mm}(S_{\text{teks}})$.

**M4, embedding FastRP.** Embedding *Fast Random Projection* (Chen dkk., 2019) berdimensi 256
pada graph Peneliti–Entitas (bobot `MEMINATI` × $\beta$) ditambah Peneliti–Peneliti (bobot
γ × jumlah karya bersama). Bobot iterasi yang dipakai [1; 1; 0,5], dan skornya
$\cos(e_a, e_b)$. M4 mewakili keluarga *graph embedding* yang lebih ringan daripada GNN.
GraphSAGE (Hamilton dkk., 2017) disediakan sebagai eksperimen opsional lewat Neo4j GDS.

**Mode query teks (*cold start*).** Untuk pengguna yang belum punya publikasi (mis.
mahasiswa baru), teks bebas dicocokkan ke node entitas lewat nama dan aliasnya, lalu
dibentuk vektor minat semu $q_\tau$ (bobot IDF) dan dihitung
$\alpha\,\mathrm{mm}(\sum_\tau \beta_\tau q_\tau \cdot X_\tau(b)) + (1-\alpha)\,\mathrm{mm}(\cos(\text{tfidf}(q), R_b))$.
Fitur yang sama dipakai untuk mencari publikasi serupa.

**Pembentukan penjelasan.** Untuk pasangan $(a,b)$ diambil entitas dengan kontribusi
$\beta_\tau X_\tau(a,k) X_\tau(b,k)$ terbesar per tipe, beserta tahun terakhir masing-masing
peneliti memakainya, serta rekan penulis bersama. Hasilnya diubah menjadi kalimat, mis.
"Sama-sama memakai metode **IndoBERT** (terakhir: Anda 2024, X 2025)", dan subgraph jalur
buktinya ditampilkan.

Parameter $h$, $\alpha$, dan $\gamma$ dipilih pada split validasi (Subbab 3.9.2), bukan pada
data uji.

## 3.9 Skenario Evaluasi

### 3.9.1 E1: kualitas ekstraksi

Prediksi dibandingkan dengan gold standard per tipe entitas memakai *precision*, *recall*,
dan F1. Pencocokan dilakukan satu-satu dalam dua mode:
**exact**, yaitu sama setelah normalisasi ringan (huruf kecil, tanda baca, jamak, singkatan
dalam kurung); dan **lenient**, yaitu juga diterima bila himpunan kata saling memuat atau
Jaccard ≥ 0,5. Entitas cocok bila salah satu dari teks, nama baku, atau singkatannya cocok.
Dilaporkan nilai per tipe, mikro, dan makro, ditambah analisis kesalahan (FP/FN). LLM
dibandingkan dengan baseline kamus.

### 3.9.2 E2: evaluasi offline dengan split waktu

Mengikuti protokol prediksi tautan temporal (Liben-Nowell & Kleinberg, 2007):

- **Data latih:** karya dengan tahun ≤ $T$; graph, TF-IDF, IDF, dan embedding hanya dibangun
  dari data ini, dengan tahun acuan peluruhan = $T$.
- **Data uji:** karya pada $(T, T+H]$ dengan $H$ = 2 tahun.
- **Kebenaran:** untuk peneliti $a$, himpunan peneliti $b$ yang berkolaborasi dengan $a$
  pada periode uji, sudah aktif sebelum $T$, dan belum pernah berkolaborasi dengan $a$
  sebelum $T$.
- **Query:** peneliti dengan ≥ 2 karya latih dan ≥ 1 kolaborator baru, maksimal 2.000 query
  (acak, *seed* 42). Evaluasi internal kampus membatasi query dan kandidat pada satu
  institusi.
- **Metrik** untuk $k \in \{5, 10, 20\}$: P@k, R@k, nDCG@k (Järvelin & Kekäläinen, 2002),
  HR@k, dan MRR (peringkat setara dirata-ratakan), disertai interval kepercayaan 95%.
- **Uji signifikansi:** Wilcoxon *signed-rank* berpasangan per query (Wilcoxon, 1945) pada
  nDCG@10 dan R@10, α = 0,05.
- **Penyetelan parameter:** grid $h \in \{1,2,3,5,8,\infty\}$, $\alpha \in \{0; 0,1; \dots; 1\}$,
  $\gamma \in \{0; 0,15; 0,3; 0,5\}$ dijalankan pada **split validasi** (latih ≤ $T-H$,
  validasi $(T-H, T]$). Parameter terbaik menurut nDCG@10 validasi lalu dipakai pada data uji.

Kolaborasi baru adalah proksi relevansi. Mahasiswa yang hanya punya satu karya (umumnya
bersama pembimbing) disaring lewat syarat minimal karya latih, dan hasilnya dilengkapi
penilaian pakar (E3).

### 3.9.3 Ablasi

Untuk menjawab RQ3 dan memisahkan sumber peningkatan, dibandingkan:
M2-K, M2, dan M3 dengan dan tanpa peluruhan; M2 tanpa komponen sosial; M2-K tanpa
masing-masing tipe entitas; serta M1 dengan peluruhan sebagai kontrol. Kontrol ini
memastikan bahwa peningkatan graph tidak semata-mata berasal dari pembobotan waktu.

### 3.9.4 E3: penilaian pakar

Sebanyak **[ISI: 10]** peneliti acuan dipilih dari **[ISI: institusi]** (≥ 3 karya). Top-5
dari M1, M2, dan M3 digabung, diacak, dan disajikan **tanpa** label metode dan tanpa kalimat
penjelasan (*blind*), bersama profil singkat dan judul terbaru. **[ISI: 3–5]** dosen menilai
tiap pasangan dengan skala 0 (tidak relevan), 1 (cukup relevan), dan 2 (sangat relevan).
Dilaporkan nDCG@5 bergradasi (gain $2^{g}-1$, $g$ rata-rata nilai), P@5 (nilai ≥ 1),
serta kesepakatan antarpenilai dengan Krippendorff's α (interval) dan Fleiss' κ.

### 3.9.5 E4: konsistensi implementasi dan uji fungsional

Rekomendasi Cypher di Neo4j (memakai `bobot_norm` relasi `MEMINATI`) dibandingkan dengan
keluaran model Python untuk peneliti yang sama, dan harus menghasilkan urutan identik.
Fitur prototipe diuji dengan uji kotak hitam (Tabel 4.**[ISI]**). Opsional, kegunaan
prototipe diukur dengan *System Usability Scale* (Brooke, 1996).

## 3.10 Perancangan Sistem

**Arsitektur.** Pipeline Python menghasilkan berkas CSV dan model. Model rekomendasi
(matriks jarang SciPy) dilayani oleh backend FastAPI, sementara knowledge graph juga dimuat ke
Neo4j untuk eksplorasi, kueri Cypher, dan demonstrasi. Antarmuka web (HTML + JavaScript,
vis-network) menyediakan:

1. **Cari peneliti:** profil (minat utama berbobot waktu, linimasa karya, karya terbaru)
   dan rekomendasi kolaborator baru, dengan pilihan metode, filter institusi, filter
   jumlah karya minimal, dan kalimat penjelasan;
2. **Jalur bukti:** subgraph peneliti–publikasi–entitas yang menghubungkan dua peneliti;
3. **Dari topik/abstrak:** peneliti relevan dan publikasi serupa untuk teks bebas;
4. **Jelajah graph:** klik node untuk membuka tetangganya.

Fitur 3 dan 4 terinspirasi alat penemuan literatur seperti ResearchRabbit, tetapi berpusat
pada peneliti di lingkup kampus dan memakai relasi metode/dataset/objek.

**Diagram use case, aktivitas, dan wireframe:** **[ISI dari tangkapan layar prototipe]**.

## 3.11 Lingkungan Pengembangan

| Komponen | Versi |
|---|---|
| Python | 3.10+ (diuji 3.13) |
| NumPy / SciPy / scikit-learn | **[ISI dari `pip freeze`]** |
| Neo4j | 5.26 Community (Docker) / AuraDB |
| Driver neo4j (Python) | **[ISI]** |
| FastAPI / Uvicorn | **[ISI]** |
| Anthropic Python SDK | **[ISI]** |
| vis-network | 10.1.7 |
| Perangkat keras | **[ISI: CPU, RAM]** |
