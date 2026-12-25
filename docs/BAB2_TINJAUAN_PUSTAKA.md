# BAB II TINJAUAN PUSTAKA (draf)

> **Status rujukan.** Daftar pustaka di bawah disusun dari pengetahuan, bukan dari
> penelusuran langsung saat draf ini ditulis. Rujukan klasik (mis. Adamic & Adar 2003,
> Liben-Nowell & Kleinberg 2007, Hamilton dkk. 2017) sangat mungkin benar, tetapi **setiap
> entri tetap wajib dicek** ke sumber aslinya (DOI, Google Scholar, atau situs penerbit)
> sebelum dipakai. Entri bertanda **[VERIFIKASI]** belum lengkap atau kurang pasti
> detailnya. Target akhir: 20–25 rujukan, sebagian besar terbitan lima tahun terakhir.

## 2.1 Penelitian Terkait

### 2.1.1 Rekomendasi dosen/pakar berbasis teks di Indonesia

Penelitian rekomendasi dosen pembimbing di Indonesia umumnya mencocokkan teks judul/abstrak
mahasiswa dengan publikasi dosen. Pendekatan yang dipakai antara lain BM25, pengelompokan
abstrak dengan DBSCAN lalu rekomendasi dosen dari klaster terdekat, dan TF-IDF dengan
*cosine similarity* **[VERIFIKASI: tiga studi lokal, lengkapi penulis, tahun, jurnal, dan
angka hasilnya]**. Kesamaan ketiganya: relevansi diukur dari kemiripan kata, tanpa relasi
antarentitas, tanpa aspek waktu, dan dievaluasi pada data kecil (puluhan dokumen uji).

### 2.1.2 Expert finding dan rekomendasi kolaborator

Kajian sistematis Husain dkk. (2019) menunjukkan bahwa sebagian besar sistem *expert
finding* diterapkan di domain akademik dan mengelompokkan sumber keahlian menjadi tekstual,
jejaring sosial, dan hibrida. Balog dkk. (2006) memformalkan *expert finding* sebagai
pemodelan bahasa atas dokumen kandidat. ExpFinder (Kang dkk., 2023) menggabungkan model ruang
vektor n-gram dengan model graph CO-HITS dan melaporkan keunggulan kombinasi teks–graph
**[VERIFIKASI]**. Untuk rekomendasi kolaborator, Zhu & Yaseen (2022) memakai GraphSAGE dan
*Temporal Graph Network* pada data MEDLINE serta mengevaluasinya secara otomatis dan lewat
penilaian pengguna **[VERIFIKASI]**. Liben-Nowell & Kleinberg (2007) menjadikan prediksi
tautan pada jaringan co-author dengan pembagian waktu sebagai protokol baku, dan menunjukkan
heuristik topologi (common neighbors, Adamic–Adar) sebagai pembanding kuat.

### 2.1.3 Knowledge graph akademik dan ekstraksi entitas dengan LLM

OpenAlex (Priem dkk., 2022) menyediakan graph karya–penulis–institusi–topik terbuka yang
menjadi sumber data utama penelitian ini. Georgia Tech membangun knowledge graph kolaborasi
riset di Neo4j dengan pipeline data dari OpenAlex **[VERIFIKASI: PEARC '24, "Research
Collaboration Discovery through Neo4j Knowledge Graph", lengkapi penulis]**. Pada sisi
ekstraksi, Dagdelen dkk. (2024) menunjukkan LLM dapat mengekstrak informasi terstruktur dari
teks ilmiah, dan survei Xu dkk. (2024) merangkum ekstraksi informasi generatif berbasis LLM.
Contoh skema entitas akademik (bidang, masalah, metode, tugas) yang diekstrak LLM antara lain
NLP-AKG **[VERIFIKASI: arXiv 2502.14192, lengkapi penulis]**.

### 2.1.4 Alat penemuan literatur berbasis graph

ResearchRabbit dan Connected Papers memvisualisasikan paper serupa, rujukan, dan sitasi
sebagai peta jaringan untuk penelusuran literatur **[rujuk situs, dengan tanggal akses]**.
Alat ini berpusat pada paper dan graph sitasi global, sedangkan penelitian ini berpusat pada
peneliti, memakai relasi metode/dataset/objek hasil ekstraksi, dan menjangkau jurnal lokal
lewat OAI-PMH.

### 2.1.5 Tabel perbandingan

| Penelitian | Data | Metode | Evaluasi | Catatan terhadap penelitian ini |
|---|---|---|---|---|
| Studi lokal 1 **[VERIFIKASI]** | judul skripsi | BM25 | precision@k | berbasis teks; tanpa relasi & waktu |
| Studi lokal 2 **[VERIFIKASI]** | abstrak | DBSCAN + klaster terdekat | uji abstrak | berbasis teks |
| Studi lokal 3 **[VERIFIKASI]** | judul/abstrak | TF-IDF + cosine | kecocokan dg. pembimbing fakultas | berbasis teks |
| Balog dkk. (2006) | korpus perusahaan | model bahasa | TREC Enterprise | expert finding berbasis teks |
| Liben-Nowell & Kleinberg (2007) | arXiv co-author | heuristik topologi | split waktu | protokol evaluasi yang diadopsi |
| Zhu & Yaseen (2022) **[VERIFIKASI]** | MEDLINE | GraphSAGE, TGN | otomatis + pengguna | GNN; skala besar |
| Kang dkk. (2023) **[VERIFIKASI]** | data keahlian teks | VSM + CO-HITS | ranking pakar | hibrida teks–graph |
| PEARC '24 **[VERIFIKASI]** | OpenAlex | Neo4j KG | studi kasus | arsitektur serupa |
| Penelitian ini | OpenAlex + OAI-PMH (ID/EN) | KG + meta-path + Adamic–Adar + temporal + FastRP | split waktu, ablasi, pakar | relasi metode/dataset/objek, waktu, penjelasan |

**Celah penelitian.** Belum ada penelitian di konteks Indonesia yang (1) membangun knowledge
graph publikasi dengan node metode, dataset, dan objek hasil ekstraksi LLM dari abstrak
dwibahasa, (2) merekomendasikan kolaborator lewat struktur graph dengan pembobotan waktu
beserta penjelasan berbasis jalur, dan (3) mengevaluasinya dengan protokol split waktu, ablasi,
dan penilaian pakar.

## 2.2 Landasan Teori

### 2.2.1 Expert finding dan sistem rekomendasi

Sistem rekomendasi berbasis konten mencocokkan profil item/pengguna dari atributnya (Lops
dkk., 2011). Sistem kolaboratif memakai pola interaksi, dan sistem hibrida menggabungkan
keduanya (Burke, 2002). Rekomendasi kolaborator adalah rekomendasi orang-ke-orang: profil
peneliti dibentuk dari publikasinya, dan relevansi dapat berasal dari kemiripan isi maupun
struktur jejaring.

### 2.2.2 Knowledge graph

Knowledge graph adalah graph yang node-nya entitas dan sisinya relasi bertipe (Hogan dkk.,
2021; Ehrlinger & Wöß, 2016; Ji dkk., 2022). Ada dua model utama: RDF (triple
subjek–predikat–objek) dan *labeled property graph*, yaitu node dan relasi berlabel yang
dapat memiliki properti. Penelitian ini memakai model kedua karena relasi perlu menyimpan
bobot (mis. `MEMINATI {bobot, tahun_terakhir}`).

### 2.2.3 Graph database, Neo4j, dan Cypher

Graph database menyimpan relasi sebagai struktur kelas satu, sehingga penelusuran multi-hop
tidak memerlukan *join* berulang (Angles & Gutierrez, 2008; Robinson dkk., 2015). Neo4j
memakai bahasa deklaratif Cypher dengan pola ASCII-art, misalnya
`(a:Peneliti)-[:MENULIS]->(p:Publikasi)` (Francis dkk., 2018).

### 2.2.4 Sumber data: OpenAlex dan OAI-PMH

OpenAlex menyediakan entitas *works*, *authors*, *institutions*, dan *topics* lewat REST API
dengan relasi *authorship* yang menghubungkan penulis, institusi, dan karya (Priem dkk.,
2022). OAI-PMH adalah protokol panen metadata repositori dengan verb seperti `ListRecords`,
format Dublin Core, dan `resumptionToken` untuk paginasi (Lagoze dkk., 2002).

### 2.2.5 Ekstraksi informasi dengan LLM

LLM dapat diarahkan mengekstrak entitas sesuai skema dengan instruksi dan contoh. Fitur
*structured output* membatasi keluaran ke JSON yang sah menurut skema (Xu dkk., 2024;
Dagdelen dkk., 2024). Kualitas ekstraksi diukur terhadap anotasi manual dengan precision,
recall, dan F1.

### 2.2.6 Normalisasi dan entity resolution

*Entity resolution* menyatukan rujukan berbeda ke entitas yang sama, mis. "SVM", "Support
Vector Machines", dan "mesin vektor pendukung" (Christen, 2012). Teknik yang dipakai
meliputi normalisasi string, kosakata baku, ekspansi singkatan, dan kemiripan string
berbasis n-gram karakter.

### 2.2.7 TF-IDF dan cosine similarity

Bobot TF-IDF memberi nilai tinggi pada kata yang sering muncul di sebuah dokumen tetapi
jarang di korpus (Salton & Buckley, 1988; Manning dkk., 2008). Kemiripan dua vektor
dinormalisasi diukur dengan cosine.

### 2.2.8 Kemiripan berbasis graph

*Meta-path* adalah urutan tipe relasi pada graph heterogen. PathSim mengukur kemiripan
simetris dua objek bertipe sama lewat meta-path (Sun dkk., 2011). Pada jaringan sosial,
*common neighbors* menghitung tetangga bersama, sedangkan Adamic–Adar menimbangnya dengan
$1/\log$ derajat tetangga sehingga tetangga yang "jarang" lebih bermakna (Adamic & Adar,
2003; Liben-Nowell & Kleinberg, 2007).

### 2.2.9 Graph embedding dan GNN

*Graph embedding* memetakan node ke vektor berdimensi rendah, mis. node2vec dengan jalan
acak (Grover & Leskovec, 2016) dan FastRP dengan proyeksi acak sangat jarang yang
dirambatkan ke tetangga (Chen dkk., 2019). *Graph neural network* seperti GCN (Kipf &
Welling, 2017) dan GraphSAGE (Hamilton dkk., 2017) mempelajari agregasi fitur tetangga.
GraphSAGE bersifat induktif, sehingga node baru dapat di-embed tanpa melatih ulang.

### 2.2.10 Pembobotan temporal

Preferensi berubah seiring waktu, sehingga interaksi lama diberi bobot lebih kecil, misalnya
dengan fungsi peluruhan eksponensial berparameter *half-life* (Ding & Li, 2005; Koren, 2009).

### 2.2.11 Metrik evaluasi

- Precision@k, Recall@k, dan Hit Rate@k mengukur ketepatan dan cakupan daftar top-k.
- nDCG@k memberi bobot lebih pada item relevan di peringkat atas, dan dapat memakai relevansi
  bergradasi (Järvelin & Kekäläinen, 2002).
- MRR adalah rata-rata kebalikan peringkat item relevan pertama.
- Evaluasi offline sistem rekomendasi dibahas Herlocker dkk. (2004).
- Uji Wilcoxon *signed-rank* membandingkan dua metode secara berpasangan tanpa asumsi
  normalitas (Wilcoxon, 1945).
- Kesepakatan antarpenilai diukur dengan Krippendorff's α (Krippendorff, 2018) dan Fleiss' κ
  (Fleiss, 1971).
- Kegunaan prototipe dapat diukur dengan SUS (Brooke, 1996).

## Daftar Pustaka (sementara)

- Adamic, L. A., & Adar, E. (2003). Friends and neighbors on the Web. *Social Networks, 25*(3), 211–230.
- Angles, R., & Gutierrez, C. (2008). Survey of graph database models. *ACM Computing Surveys, 40*(1), 1–39.
- Balog, K., Azzopardi, L., & de Rijke, M. (2006). Formal models for expert finding in enterprise corpora. *Proceedings of SIGIR '06*, 43–50.
- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. Dalam *Usability Evaluation in Industry* (hlm. 189–194). Taylor & Francis.
- Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*(4), 331–370.
- Chen, H., Sultan, S. F., Tian, Y., Chen, M., & Skiena, S. (2019). Fast and accurate network embeddings via very sparse random projection. *Proceedings of CIKM '19*, 399–408.
- Christen, P. (2012). *Data Matching: Concepts and Techniques for Record Linkage, Entity Resolution, and Duplicate Detection*. Springer.
- Dagdelen, J., dkk. (2024). Structured information extraction from scientific text with large language models. *Nature Communications, 15*, 1418. **[VERIFIKASI]**
- Ding, Y., & Li, X. (2005). Time weight collaborative filtering. *Proceedings of CIKM '05*, 485–492.
- Ehrlinger, L., & Wöß, W. (2016). Towards a definition of knowledge graphs. *SEMANTiCS 2016 (Posters & Demos)*.
- Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin, 76*(5), 378–382.
- Francis, N., dkk. (2018). Cypher: An evolving query language for property graphs. *Proceedings of SIGMOD '18*, 1433–1445.
- Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. *Proceedings of KDD '16*, 855–864.
- Guo, Q., Zhuang, F., Qin, C., Zhu, H., Xie, X., Xiong, H., & He, Q. (2022). A survey on knowledge graph-based recommender systems. *IEEE Transactions on Knowledge and Data Engineering, 34*(8), 3549–3568.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *Advances in Neural Information Processing Systems 30*.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). Evaluating collaborative filtering recommender systems. *ACM Transactions on Information Systems, 22*(1), 5–53.
- Hogan, A., dkk. (2021). Knowledge graphs. *ACM Computing Surveys, 54*(4), 1–37.
- Husain, O., Salim, N., Alias, R. A., Abdelsalam, S., & Hassan, A. (2019). Expert finding systems: A systematic review. *Applied Sciences, 9*(20), 4250.
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446.
- Ji, S., Pan, S., Cambria, E., Marttinen, P., & Yu, P. S. (2022). A survey on knowledge graphs: Representation, acquisition, and applications. *IEEE Transactions on Neural Networks and Learning Systems, 33*(2), 494–514.
- Kang, Y.-B., dkk. (2023). ExpFinder: A hybrid model for expert finding from text-based expertise data. *Expert Systems with Applications, 211*, 118691. **[VERIFIKASI]**
- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR 2017*.
- Koren, Y. (2009). Collaborative filtering with temporal dynamics. *Proceedings of KDD '09*, 447–456.
- Krippendorff, K. (2018). *Content Analysis: An Introduction to Its Methodology* (edisi ke-4). SAGE.
- Lagoze, C., Van de Sompel, H., Nelson, M., & Warner, S. (2002). *The Open Archives Initiative Protocol for Metadata Harvesting, Version 2.0*. Open Archives Initiative.
- Liben-Nowell, D., & Kleinberg, J. (2007). The link-prediction problem for social networks. *Journal of the American Society for Information Science and Technology, 58*(7), 1019–1031.
- Lops, P., de Gemmis, M., & Semeraro, G. (2011). Content-based recommender systems: State of the art and trends. Dalam *Recommender Systems Handbook* (hlm. 73–105). Springer.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. *arXiv:2205.01833*.
- Republik Indonesia. (2022). *Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi*.
- Robinson, I., Webber, J., & Eifrem, E. (2015). *Graph Databases* (edisi ke-2). O'Reilly Media.
- Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.
- Sun, Y., Han, J., Yan, X., Yu, P. S., & Wu, T. (2011). PathSim: Meta path-based top-k similarity search in heterogeneous information networks. *Proceedings of the VLDB Endowment, 4*(11), 992–1003.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83.
- Xu, D., dkk. (2024). Large language models for generative information extraction: A survey. *arXiv:2312.17617*. **[VERIFIKASI: versi jurnal]**
- Zhu, J., & Yaseen, A. (2022). A recommender for research collaborators using graph neural networks. *Frontiers in Artificial Intelligence, 5*, 881704. **[VERIFIKASI]**
- **[VERIFIKASI]** Tiga studi rekomendasi dosen pembimbing di Indonesia (BM25; DBSCAN; TF-IDF).
- **[VERIFIKASI]** PEARC '24: Research Collaboration Discovery through Neo4j Knowledge Graph.
- **[VERIFIKASI]** NLP-AKG, arXiv:2502.14192.
- ResearchRabbit. (t.t.). *ResearchRabbit*. https://www.researchrabbit.ai/ (diakses **[ISI tanggal]**).
