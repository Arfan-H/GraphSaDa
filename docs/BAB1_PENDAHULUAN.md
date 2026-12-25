# BAB I PENDAHULUAN (draf)

> Draf untuk dikembangkan. Bagian bertanda **[ISI]** atau **[VERIFIKASI]** perlu dilengkapi
> atau dicek ke sumber aslinya. Lihat catatan di awal `BAB2_TINJAUAN_PUSTAKA.md` tentang
> status setiap rujukan.

**Usulan judul:**

1. *Sistem Rekomendasi Kolaborator Penelitian Berbasis Knowledge Graph dengan Pembobotan
   Temporal (Studi Kasus: Publikasi Data Science di Indonesia)*
2. *Pemodelan Knowledge Graph Publikasi Ilmiah untuk Rekomendasi Peneliti Berdasarkan
   Keterkaitan Topik, Metode, dan Dataset Menggunakan Neo4j*

## 1.1 Latar Belakang

Kolaborasi penelitian memperluas keahlian yang dapat dikerahkan untuk satu masalah dan
berkaitan dengan produktivitas serta dampak publikasi. Namun, di perguruan tinggi, informasi
tentang siapa meneliti apa tersebar di banyak tempat: repositori institusi, jurnal yang
dikelola program studi, profil SINTA, dan indeks internasional seperti OpenAlex. Akibatnya,
dosen sulit menemukan rekan lintas program studi yang memakai metode atau data yang sama,
dan mahasiswa sulit menemukan calon pembimbing yang paling sesuai dengan topiknya.

Penelitian rekomendasi dosen pembimbing di Indonesia umumnya mengukur kemiripan teks antara
judul atau abstrak mahasiswa dan publikasi dosen, misalnya dengan BM25, TF-IDF dan *cosine
similarity*, atau pengelompokan abstrak **[VERIFIKASI: rujuk 2–3 studi lokal, mis. FILKOM UB
(BM25), UGM (DBSCAN), STMIK Banjarbaru (TF-IDF)]**. Pendekatan ini sederhana dan efektif,
tetapi punya tiga keterbatasan. Pertama, ia tidak memakai relasi: dua peneliti yang memakai
metode atau dataset yang sama, atau yang terhubung lewat rekan penulis bersama, tidak
terdeteksi kecuali kosakata abstrak mereka mirip. Kedua, ia tidak memperhitungkan waktu:
publikasi sepuluh tahun lalu dianggap sama pentingnya dengan publikasi tahun ini, padahal
minat peneliti berubah. Ketiga, rekomendasinya sulit dijelaskan, karena skor kemiripan
kosinus tidak mengatakan *mengapa* dua orang cocok. Pada korpus dwibahasa, abstrak
berbahasa Indonesia dan Inggris dengan topik yang sama juga dapat tampak tidak mirip.

Alat penemuan literatur seperti ResearchRabbit menunjukkan nilai representasi berbentuk
graph: pengguna menelusuri paper serupa, paper rujukan, dan paper yang merujuk, dalam peta
jaringan. Namun alat semacam itu berpusat pada paper dan bertumpu pada graph sitasi global,
sehingga cakupannya tipis untuk jurnal nasional non-DOI dan karya mahasiswa, dan tidak
menjawab pertanyaan "siapa di kampus ini yang cocok diajak bekerja sama".

*Knowledge graph* (KG) merepresentasikan entitas dan relasinya secara eksplisit (Hogan dkk.,
2021), sehingga cocok untuk menyatukan peneliti, publikasi, topik, metode, dataset, dan objek
penelitian dalam satu struktur yang dapat ditelusuri. Kemiripan antarpeneliti lalu dapat
dihitung lewat jalur (*meta-path*) seperti Peneliti → Publikasi → Metode → Publikasi →
Peneliti (Sun dkk., 2011), atau lewat struktur kolaborasi seperti indeks Adamic–Adar
(Adamic & Adar, 2003; Liben-Nowell & Kleinberg, 2007). Jalur yang sama sekaligus menjadi
penjelasan rekomendasi. Kendala utamanya adalah membentuk node metode, dataset, dan objek
dari teks abstrak. *Large language model* (LLM) dengan keluaran terstruktur kini dapat
mengekstrak entitas semacam itu dan menuliskan nama bakunya dalam bahasa Inggris, sehingga
abstrak berbahasa Indonesia dan Inggris dapat terhubung ke node yang sama (Dagdelen dkk.,
2024; Xu dkk., 2024).

Pergeseran minat ditangani dengan pembobotan peluruhan eksponensial berbasis *half-life*,
pendekatan yang lazim pada sistem rekomendasi yang sadar waktu (Ding & Li, 2005).

Berdasarkan hal tersebut, penelitian ini membangun knowledge graph publikasi data science
berafiliasi Indonesia dari OpenAlex dan OAI-PMH jurnal nasional (sekitar 116 ribu karya,
**[ISI: angka final]**). Entitas topik, metode, dataset, dan objek diekstrak dengan LLM lalu
dinormalisasi, dan di atasnya dibangun rekomendasi kolaborator berbasis graph dengan
pembobotan temporal dan penjelasan berbasis jalur. Kinerjanya dibandingkan dengan pendekatan
berbasis teks melalui evaluasi offline dengan split waktu dan penilaian pakar, lalu
diwujudkan dalam prototipe web dan basis data graph Neo4j.

## 1.2 Rumusan Masalah

1. Bagaimana membangun knowledge graph publikasi yang merepresentasikan peneliti,
   publikasi, topik, metode, dataset, dan objek penelitian dari data OpenAlex dan OAI-PMH,
   dan seberapa akurat ekstraksi entitas berbasis LLM yang dipakai?
2. Bagaimana kinerja rekomendasi kolaborator berbasis struktur graph (meta-path konten dan
   struktur kolaborasi) serta kombinasinya dengan teks, dibandingkan rekomendasi berbasis
   kemiripan teks?
3. Bagaimana pengaruh pembobotan temporal terhadap kualitas rekomendasi?

Rumusan sengaja dibuat netral ("bagaimana kinerja ...") supaya hasil apa pun, termasuk
bila graph tidak lebih baik dari teks, tetap dapat dilaporkan dengan jujur.

## 1.3 Tujuan Penelitian

1. Membangun knowledge graph publikasi beserta pipeline ekstraksi dan normalisasi entitas,
   serta mengukur kualitas ekstraksi (precision, recall, F1) terhadap anotasi manual.
2. Membandingkan rekomendasi berbasis teks, graph, hibrida, dan embedding graph dengan
   metrik P@k, R@k, nDCG@k, dan MRR pada evaluasi offline, serta dengan penilaian pakar.
3. Mengukur pengaruh pembobotan temporal melalui ablasi dan analisis sensitivitas
   *half-life*.

## 1.4 Batasan Masalah

1. Data: publikasi bertopik data science (daftar topik OpenAlex terlampir) dengan minimal satu
   penulis berafiliasi Indonesia, tahun 2018–**[ISI]**, ditambah artikel jurnal OJS yang
   diambil lewat OAI-PMH dari **[ISI: daftar jurnal]**.
2. Entitas yang diekstrak dibatasi pada empat tipe: topik, metode, dataset, dan objek. Sumber
   ekstraksi adalah judul, kata kunci, dan abstrak, bukan teks lengkap.
3. Teks lengkap hanya diambil dari karya *open access*; tidak ada akses ke karya tertutup.
4. Disambiguasi penulis mengandalkan ID OpenAlex. Penulis yang hanya tercatat di OAI
   diidentifikasi dengan nama.
5. Evaluasi offline memakai kolaborasi baru sebagai proksi relevansi, dilengkapi penilaian
   pakar.
6. Penelitian tidak mengembangkan arsitektur GNN baru. Embedding graph memakai FastRP, dan
   GraphSAGE bersifat eksperimen opsional.
7. Sistem berupa prototipe web dan basis data Neo4j, bukan sistem produksi.

## 1.5 Manfaat Penelitian

- **Mahasiswa:** menemukan calon pembimbing atau rekan dari topik atau abstrak, beserta
  alasannya.
- **Dosen:** menemukan kolaborator lintas program studi dengan metode, dataset, atau objek
  yang sama.
- **Institusi:** memetakan kekuatan dan tren riset (metode yang sedang naik, pakar per
  entitas) untuk perencanaan riset.
- **Keilmuan:** bukti empiris tentang kapan struktur graph dan pembobotan temporal
  meningkatkan rekomendasi dibanding teks pada korpus dwibahasa Indonesia–Inggris.

## 1.6 Sistematika Penulisan

BAB I memuat latar belakang, rumusan masalah, tujuan, batasan, dan manfaat. BAB II membahas
penelitian terkait dan landasan teori. BAB III menjelaskan metodologi: pengumpulan data,
ekstraksi dan normalisasi entitas, konstruksi knowledge graph, metode rekomendasi, skenario
evaluasi, dan perancangan sistem. BAB IV menyajikan hasil dan pembahasan. BAB V berisi
kesimpulan dan saran.
