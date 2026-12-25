#!/usr/bin/env python3
"""
make_synthetic.py - Buat data publikasi SINTETIS (palsu) dengan format persis sama seperti
keluaran harvest_openalex.py, harvest_oai.py, dan harvest_pdf.py.

Kegunaan:
  - menguji seluruh pipeline (merge -> ekstraksi -> normalisasi -> rekomendasi ->
    evaluasi -> Neo4j -> web) tanpa data asli;
  - demo prototipe web sebelum data asli siap.

Data ini TIDAK boleh dilaporkan sebagai hasil penelitian. Strukturnya sengaja dibuat:
  - peneliti (dosen) punya komunitas topik utama, sebagian pindah minat (drift) setelah
    tahun tertentu -> menguji bobot temporal;
  - kolaborasi baru terbentuk lewat minat yang sama dan lewat rekan-dari-rekan;
  - metode punya era (IndoBERT/YOLO baru muncul belakangan);
  - abstrak dwibahasa, sinonim & singkatan (SVM / Support Vector Machine / mesin vektor
    pendukung) -> menguji normalisasi entitas;
  - sebagian abstrak kosong di OpenAlex tapi ada di OAI / PDF -> menguji merge.

Contoh:
  python tools/make_synthetic.py --out demo_data
  python tools/make_synthetic.py --out demo_data --lecturers 400 --seed 1   # lebih besar
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import log, write_csv  # noqa: E402

YEARS = list(range(2015, 2026))

# Bentuk permukaan per bahasa. Kunci = nama kanonik (sama dengan kamus_entitas.json).
SURFACE = {
    # ---- topik
    "sentiment analysis": {"id": ["analisis sentimen"], "en": ["sentiment analysis", "opinion mining"]},
    "text classification": {"id": ["klasifikasi teks"], "en": ["text classification"]},
    "hoax detection": {"id": ["deteksi hoaks", "deteksi berita palsu"], "en": ["hoax detection", "fake news detection"]},
    "topic modeling": {"id": ["pemodelan topik"], "en": ["topic modeling", "topic modelling"]},
    "named entity recognition": {"id": ["pengenalan entitas bernama"], "en": ["named entity recognition"]},
    "image classification": {"id": ["klasifikasi citra"], "en": ["image classification"]},
    "object detection": {"id": ["deteksi objek"], "en": ["object detection"]},
    "time series forecasting": {"id": ["peramalan deret waktu", "prediksi deret waktu"], "en": ["time series forecasting"]},
    "customer segmentation": {"id": ["segmentasi pelanggan"], "en": ["customer segmentation"]},
    "market basket analysis": {"id": ["analisis keranjang belanja", "aturan asosiasi"], "en": ["market basket analysis", "association rule mining"]},
    "recommender system": {"id": ["sistem rekomendasi"], "en": ["recommender system", "recommendation system"]},
    "anomaly detection": {"id": ["deteksi anomali"], "en": ["anomaly detection"]},
    "intrusion detection": {"id": ["deteksi intrusi"], "en": ["intrusion detection"]},
    "disease prediction": {"id": ["prediksi penyakit", "diagnosis penyakit"], "en": ["disease prediction", "disease classification"]},
    "student performance prediction": {"id": ["prediksi kelulusan mahasiswa", "prediksi prestasi mahasiswa"], "en": ["student performance prediction"]},
    "speech recognition": {"id": ["pengenalan suara"], "en": ["speech recognition"]},
    "decision support system": {"id": ["sistem pendukung keputusan"], "en": ["decision support system"]},
    # ---- metode
    "naive bayes": {"id": ["Naive Bayes", "Naïve Bayes"], "en": ["Naive Bayes", "naive Bayes classifier"]},
    "support vector machine": {"id": ["Support Vector Machine (SVM)", "SVM"], "en": ["support vector machine", "SVM", "support vector machines"]},
    "k-nearest neighbor": {"id": ["K-Nearest Neighbor (KNN)", "KNN"], "en": ["k-nearest neighbors", "KNN"]},
    "random forest": {"id": ["Random Forest"], "en": ["random forest"]},
    "c4.5": {"id": ["algoritma C4.5", "C4.5"], "en": ["C4.5"]},
    "logistic regression": {"id": ["regresi logistik"], "en": ["logistic regression"]},
    "extreme gradient boosting": {"id": ["XGBoost"], "en": ["XGBoost", "extreme gradient boosting"]},
    "k-means": {"id": ["K-Means", "algoritma K-Means"], "en": ["k-means", "K-Means clustering"]},
    "dbscan": {"id": ["DBSCAN"], "en": ["DBSCAN"]},
    "rfm analysis": {"id": ["model RFM"], "en": ["RFM analysis"]},
    "apriori": {"id": ["algoritma Apriori"], "en": ["Apriori algorithm", "Apriori"]},
    "fp-growth": {"id": ["FP-Growth"], "en": ["FP-Growth"]},
    "convolutional neural network": {"id": ["Convolutional Neural Network (CNN)", "jaringan saraf konvolusional", "CNN"], "en": ["convolutional neural network", "CNN"]},
    "long short-term memory": {"id": ["Long Short-Term Memory (LSTM)", "LSTM"], "en": ["long short-term memory", "LSTM"]},
    "indobert": {"id": ["IndoBERT"], "en": ["IndoBERT"]},
    "bert": {"id": ["BERT"], "en": ["BERT"]},
    "latent dirichlet allocation": {"id": ["Latent Dirichlet Allocation (LDA)", "LDA"], "en": ["latent Dirichlet allocation", "LDA"]},
    "word2vec": {"id": ["Word2Vec"], "en": ["word2vec"]},
    "tf-idf": {"id": ["TF-IDF"], "en": ["TF-IDF", "term frequency-inverse document frequency"]},
    "yolo": {"id": ["YOLO", "YOLOv5"], "en": ["YOLO", "YOLOv5"]},
    "resnet": {"id": ["ResNet-50", "ResNet"], "en": ["ResNet", "ResNet50"]},
    "transfer learning": {"id": ["transfer learning"], "en": ["transfer learning"]},
    "arima": {"id": ["ARIMA"], "en": ["ARIMA", "autoregressive integrated moving average"]},
    "exponential smoothing": {"id": ["pemulusan eksponensial", "Holt-Winters"], "en": ["exponential smoothing", "Holt-Winters"]},
    "prophet": {"id": ["Prophet"], "en": ["Prophet"]},
    "collaborative filtering": {"id": ["collaborative filtering"], "en": ["collaborative filtering"]},
    "content-based filtering": {"id": ["content-based filtering"], "en": ["content-based filtering"]},
    "matrix factorization": {"id": ["faktorisasi matriks"], "en": ["matrix factorization"]},
    "isolation forest": {"id": ["Isolation Forest"], "en": ["isolation forest"]},
    "autoencoder": {"id": ["autoencoder"], "en": ["autoencoder", "autoencoders"]},
    "mel-frequency cepstral coefficients": {"id": ["MFCC"], "en": ["MFCC", "mel-frequency cepstral coefficients"]},
    "analytic hierarchy process": {"id": ["Analytic Hierarchy Process (AHP)", "AHP"], "en": ["analytic hierarchy process", "AHP"]},
    "topsis": {"id": ["TOPSIS"], "en": ["TOPSIS"]},
    "simple additive weighting": {"id": ["Simple Additive Weighting (SAW)", "SAW"], "en": ["simple additive weighting"]},
    "synthetic minority over-sampling technique": {"id": ["SMOTE"], "en": ["SMOTE"]},
    # ---- dataset
    "twitter": {"id": ["Twitter", "data Twitter"], "en": ["Twitter", "tweets"]},
    "google play reviews": {"id": ["ulasan Google Play", "Google Play Store"], "en": ["Google Play reviews", "Google Play Store"]},
    "kaggle": {"id": ["Kaggle"], "en": ["Kaggle"]},
    "bps data": {"id": ["data BPS", "Badan Pusat Statistik"], "en": ["BPS data", "Statistics Indonesia (BPS)"]},
    "bmkg data": {"id": ["data BMKG"], "en": ["BMKG data"]},
    "academic data": {"id": ["data akademik"], "en": ["academic data"]},
    "sales data": {"id": ["data penjualan"], "en": ["sales data"]},
    "transaction data": {"id": ["data transaksi"], "en": ["transaction data"]},
    "movielens": {"id": ["MovieLens"], "en": ["MovieLens"]},
    "nsl-kdd": {"id": ["NSL-KDD"], "en": ["NSL-KDD"]},
    "common voice": {"id": ["Common Voice"], "en": ["Common Voice"]},
    "plantvillage": {"id": ["PlantVillage"], "en": ["PlantVillage"]},
    "cctv footage": {"id": ["rekaman CCTV"], "en": ["CCTV footage"]},
    "online news portal": {"id": ["portal berita online"], "en": ["online news portals"]},
    # ---- objek
    "app reviews": {"id": ["ulasan aplikasi"], "en": ["app reviews"]},
    "online news": {"id": ["berita online"], "en": ["online news"]},
    "students": {"id": ["mahasiswa"], "en": ["students"]},
    "msmes": {"id": ["UMKM"], "en": ["MSMEs"]},
    "e-commerce": {"id": ["e-commerce"], "en": ["e-commerce"]},
    "tourism": {"id": ["objek wisata", "pariwisata"], "en": ["tourism"]},
    "chili prices": {"id": ["harga cabai"], "en": ["chili prices"]},
    "rainfall": {"id": ["curah hujan"], "en": ["rainfall"]},
    "traffic": {"id": ["lalu lintas"], "en": ["traffic"]},
    "vehicles": {"id": ["kendaraan"], "en": ["vehicles"]},
    "leaf images": {"id": ["citra daun"], "en": ["leaf images"]},
    "diabetes": {"id": ["penyakit diabetes"], "en": ["diabetes"]},
    "stunting": {"id": ["stunting"], "en": ["stunting"]},
    "retail stores": {"id": ["minimarket"], "en": ["retail stores"]},
    "network traffic": {"id": ["trafik jaringan"], "en": ["network traffic"]},
    "elections": {"id": ["pemilu"], "en": ["elections"]},
}

# Era metode: (tahun mulai, tahun mulai meredup)
ERA = {"indobert": (2020, 9999), "bert": (2019, 9999), "yolo": (2018, 9999),
       "transfer learning": (2017, 9999), "prophet": (2018, 9999),
       "extreme gradient boosting": (2017, 9999), "long short-term memory": (2016, 9999),
       "naive bayes": (0, 2021), "c4.5": (0, 2020), "k-nearest neighbor": (0, 2021),
       "tf-idf": (0, 2022), "simple additive weighting": (0, 2020), "arima": (0, 2022)}

COMMUNITIES = [
    {"key": "nlp", "oa": ("T10101", "Sentiment Analysis and Opinion Mining"),
     "topik": ["sentiment analysis", "text classification"],
     "metode": ["naive bayes", "support vector machine", "indobert", "long short-term memory", "tf-idf"],
     "dataset": ["twitter", "google play reviews"], "objek": ["app reviews", "elections"],
     "words": {"id": "teks tokenisasi stemming kata ulasan opini", "en": "text tokenization stemming words reviews opinion"}},
    {"key": "news", "oa": ("T10102", "Misinformation and Its Impacts"),
     "topik": ["hoax detection", "topic modeling", "named entity recognition"],
     "metode": ["indobert", "bert", "latent dirichlet allocation", "word2vec", "support vector machine"],
     "dataset": ["online news portal", "twitter"], "objek": ["online news"],
     "words": {"id": "berita korpus kata judul hoaks informasi", "en": "news corpus words headline misinformation information"}},
    {"key": "vision_agri", "oa": ("T10103", "Plant Disease Image Recognition"),
     "topik": ["image classification"],
     "metode": ["convolutional neural network", "resnet", "transfer learning", "k-nearest neighbor"],
     "dataset": ["plantvillage", "kaggle"], "objek": ["leaf images"],
     "words": {"id": "piksel augmentasi citra warna tekstur daun", "en": "pixel augmentation image color texture leaf"}},
    {"key": "vision_traffic", "oa": ("T10104", "Video Surveillance and Vehicle Detection"),
     "topik": ["object detection"],
     "metode": ["yolo", "convolutional neural network", "transfer learning"],
     "dataset": ["cctv footage"], "objek": ["vehicles", "traffic"],
     "words": {"id": "video frame bounding box deteksi kamera kendaraan", "en": "video frame bounding box detection camera vehicle"}},
    {"key": "forecast", "oa": ("T10105", "Time Series Forecasting Methods"),
     "topik": ["time series forecasting"],
     "metode": ["arima", "long short-term memory", "exponential smoothing", "prophet"],
     "dataset": ["bps data", "bmkg data"], "objek": ["chili prices", "rainfall"],
     "words": {"id": "musiman tren periode bulanan harga peramalan", "en": "seasonal trend period monthly price forecast"}},
    {"key": "business", "oa": ("T10106", "Customer Behavior Analytics"),
     "topik": ["customer segmentation"],
     "metode": ["k-means", "dbscan", "rfm analysis"],
     "dataset": ["sales data"], "objek": ["msmes", "e-commerce"],
     "words": {"id": "pelanggan klaster pemasaran transaksi strategi", "en": "customer cluster marketing transaction strategy"}},
    {"key": "health", "oa": ("T10107", "Machine Learning in Healthcare"),
     "topik": ["disease prediction"],
     "metode": ["random forest", "extreme gradient boosting", "logistic regression", "naive bayes", "synthetic minority over-sampling technique"],
     "dataset": ["kaggle"], "objek": ["diabetes", "stunting"],
     "words": {"id": "pasien medis gejala klinis risiko kesehatan", "en": "patient medical symptoms clinical risk health"}},
    {"key": "edu", "oa": ("T10108", "Educational Data Mining"),
     "topik": ["student performance prediction"],
     "metode": ["c4.5", "random forest", "naive bayes", "k-nearest neighbor"],
     "dataset": ["academic data"], "objek": ["students"],
     "words": {"id": "akademik nilai semester kelulusan studi", "en": "academic grades semester graduation study"}},
    {"key": "recsys", "oa": ("T10109", "Recommender Systems and Techniques"),
     "topik": ["recommender system"],
     "metode": ["collaborative filtering", "content-based filtering", "matrix factorization"],
     "dataset": ["movielens"], "objek": ["tourism", "e-commerce"],
     "words": {"id": "pengguna item rating preferensi personalisasi", "en": "user item rating preference personalization"}},
    {"key": "security", "oa": ("T10110", "Network Intrusion Detection"),
     "topik": ["anomaly detection", "intrusion detection"],
     "metode": ["isolation forest", "autoencoder", "long short-term memory", "random forest"],
     "dataset": ["nsl-kdd"], "objek": ["network traffic"],
     "words": {"id": "serangan jaringan paket keamanan log", "en": "attack network packet security log"}},
    {"key": "speech", "oa": ("T10111", "Speech Recognition and Synthesis"),
     "topik": ["speech recognition"],
     "metode": ["mel-frequency cepstral coefficients", "convolutional neural network", "long short-term memory"],
     "dataset": ["common voice"], "objek": [],
     "words": {"id": "suara audio fonem ucapan sinyal", "en": "voice audio phoneme utterance signal"}},
    {"key": "retail", "oa": ("T10112", "Data Mining for Retail"),
     "topik": ["market basket analysis", "decision support system"],
     "metode": ["apriori", "fp-growth", "analytic hierarchy process", "topsis", "simple additive weighting"],
     "dataset": ["transaction data"], "objek": ["retail stores", "msmes"],
     "words": {"id": "barang pembelian aturan kriteria alternatif", "en": "items purchase rules criteria alternatives"}},
]

FIRST = ["Budi", "Siti", "Agus", "Dewi", "Rizki", "Ayu", "Hendra", "Putri", "Dimas", "Nur",
         "Eko", "Rina", "Fajar", "Indah", "Yusuf", "Lestari", "Bayu", "Wulan", "Arif", "Maya",
         "Teguh", "Fitri", "Andi", "Ratna", "Gilang", "Sari", "Hadi", "Novi", "Rudi", "Anisa",
         "Joko", "Mega", "Galih", "Dian", "Wahyu", "Citra", "Ilham", "Yuni", "Reza", "Tika"]
LAST = ["Santoso", "Rahmawati", "Wijaya", "Kurniawan", "Pratama", "Lestari", "Saputra",
        "Hidayat", "Nugroho", "Setiawan", "Wibowo", "Utami", "Susanto", "Purnomo", "Handayani",
        "Firmansyah", "Ramadhan", "Permana", "Maharani", "Syahputra", "Hakim", "Anggraini",
        "Prasetyo", "Suryani", "Gunawan", "Fauzi", "Halim", "Yulianti", "Siregar", "Nasution"]
DEGREES = [", S.Kom., M.Kom.", ", S.T., M.T.", ", M.Kom.", ", S.Si., M.Si.", ""]

# Semua nama institusi & jurnal FIKTIF (tidak merujuk lembaga/jurnal sungguhan).
INSTITUTIONS = [
    ("I4210110001", "Universitas Nusantara Contoh", "ID", "education", "02xyz0001"),
    ("I4210110002", "Institut Teknologi Samudra Contoh", "ID", "education", "02xyz0002"),
    ("I4210110003", "Universitas Merapi Contoh", "ID", "education", "02xyz0003"),
    ("I4210110004", "Universitas Kenari Contoh", "ID", "education", "02xyz0004"),
    ("I4210110005", "Universiti Selat Contoh", "MY", "education", "02xyz0005"),
]
LOCAL_VENUES = [("S100001", "Jurnal Contoh Informatika dan Sistem Informasi"),
                ("S100002", "Jurnal Contoh Teknologi Komputer"),
                ("S100003", "Jurnal Contoh Rekayasa Data")]
INTL_VENUES = [("S200001", "Example Journal of Data Science"), ("S200002", "Example Conference on Computing"),
               ("S200003", "Example Proceedings in Informatics")]
OAI_JOURNAL = {"S100001": ("JCIS Contoh", "jcis.contoh.example"),
               "S100002": ("JCTK Contoh", "jctk.contoh.example")}


def era_weight(m, year):
    start, fade = ERA.get(m, (0, 9999))
    if year < start:
        return 0.0
    if year > fade:
        return 0.25
    return 1.0


def cap_title(s):
    small = {"dan", "di", "untuk", "pada", "dengan", "of", "and", "for", "on", "the", "in", "using"}
    words = s.split()
    out = []
    for i, w in enumerate(words):
        if any(c.isupper() for c in w[1:]) or any(c.isdigit() for c in w):
            out.append(w)  # akronim/nama model dibiarkan (SVM, IndoBERT, C4.5)
        elif i > 0 and w.lower() in small:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


class Gen:
    def __init__(self, n_lecturers, seed):
        self.rng = random.Random(seed)
        self.n_lecturers = n_lecturers
        self.people = {}          # pid -> dict
        self.collab = defaultdict(set)
        self.works = []
        self.next_author = 5000000001
        self.next_work = 4000000001

    # ----------------------------------------------------------------- orang
    def new_person(self, kind, inst, name=None):
        rng = self.rng
        if name is None:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if kind == "lecturer":
                # nama dosen dibuat unik; bila kombinasi habis, tambahkan nama tengah
                taken = getattr(self, "_lecturer_names", set())
                tries = 0
                while name in taken:
                    tries += 1
                    first, last = rng.choice(FIRST), rng.choice(LAST)
                    name = f"{first} {rng.choice(FIRST)} {last}" if tries > 20 else f"{first} {last}"
                taken.add(name)
                self._lecturer_names = taken
        pid = f"A{self.next_author}"
        self.next_author += 1
        self.people[pid] = {"id": pid, "name": name, "kind": kind, "inst": inst,
                            "orcid": f"0000-0002-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
                            if kind == "lecturer" and rng.random() < 0.4 else ""}
        return pid

    def build_people(self):
        rng = self.rng
        self.lecturers = []
        for i in range(self.n_lecturers):
            inst = INSTITUTIONS[0][0] if rng.random() < 0.55 else rng.choice(INSTITUTIONS[1:])[0]
            pid = self.new_person("lecturer", inst)
            p = self.people[pid]
            p["primary"] = i % len(COMMUNITIES) if i < len(COMMUNITIES) * 2 else rng.randrange(len(COMMUNITIES))
            p["secondary"] = rng.randrange(len(COMMUNITIES)) if rng.random() < 0.6 else None
            if p["secondary"] == p["primary"]:
                p["secondary"] = None
            p["switch"] = rng.randint(2018, 2023)
            p["start"] = rng.choice([2015, 2015, 2016, 2017, 2018, 2019])
            p["rate"] = rng.uniform(1.0, 2.4)
            p["students"] = []
            self.lecturers.append(pid)
        # nama kembar disengaja (uji disambiguasi): satu mahasiswa memakai nama dosen lain
        self.twin_name = self.people[self.lecturers[1]]["name"]

    def community_of(self, pid, year):
        p = self.people[pid]
        if p["secondary"] is not None and year >= p["switch"] and self.rng.random() < 0.75:
            return p["secondary"]
        return p["primary"]

    def current_interest(self, pid, year):
        p = self.people[pid]
        if p["secondary"] is not None and year >= p["switch"]:
            return {p["secondary"]}
        return {p["primary"]}

    def year_index(self, year):
        """Dosen aktif per tahun & per minat saat itu (dicache: pemilihan rekan jadi O(1))."""
        if not hasattr(self, "_yidx"):
            self._yidx = {}
        if year not in self._yidx:
            active = [q for q in self.lecturers if self.people[q]["start"] <= year]
            by_c = defaultdict(list)
            for q in active:
                for c in self.current_interest(q, year):
                    by_c[c].append(q)
            self._yidx[year] = (active, by_c)
        return self._yidx[year]

    def pick_partner(self, lead, year):
        rng = self.rng
        active, by_c = self.year_index(year)
        if len(active) < 2:
            return None
        r = rng.random()
        friends = sorted(q for q in self.collab[lead] if q in self.people and self.people[q]["kind"] == "lecturer")
        if r < 0.45 and friends:
            return rng.choice(friends)
        if r < 0.65 and friends:
            sample = rng.sample(friends, min(len(friends), 8))
            fof = {z for f in sample for z in self.collab[f]
                   if z != lead and z not in self.collab[lead] and self.people[z]["kind"] == "lecturer"}
            if fof:
                return rng.choice(sorted(fof))
        same = [q for c in self.current_interest(lead, year) for q in by_c.get(c, []) if q != lead]
        if same:
            return rng.choice(same)
        return rng.choice([q for q in active if q != lead] or [None])

    def student_for(self, lec, year):
        rng = self.rng
        p = self.people[lec]
        active = [s for s in p["students"] if self.people[s]["until"] >= year and self.people[s]["n"] < 3]
        if active and rng.random() < 0.5:
            return rng.choice(active)
        name = self.twin_name if (rng.random() < 0.01) else None
        sid = self.new_person("student", p["inst"], name=name)
        self.people[sid].update({"until": year + rng.choice([0, 1, 1, 2]), "n": 0})
        p["students"].append(sid)
        return sid

    # ----------------------------------------------------------------- karya
    def pick_entities(self, ci, year):
        rng = self.rng
        c = COMMUNITIES[ci]
        ent = {"topik": [rng.choice(c["topik"])]}
        if len(c["topik"]) > 1 and rng.random() < 0.15:
            ent["topik"] = rng.sample(c["topik"], 2)
        ms = [m for m in c["metode"] if era_weight(m, year) > 0]
        weights = [era_weight(m, year) for m in ms]
        k = 1 if rng.random() < 0.5 else 2
        chosen = []
        for _ in range(k):
            m = rng.choices(ms, weights=weights)[0]
            if m not in chosen:
                chosen.append(m)
        ent["metode"] = chosen
        ent["dataset"] = [rng.choice(c["dataset"])] if c["dataset"] and rng.random() < 0.7 else []
        ent["objek"] = [rng.choice(c["objek"])] if c["objek"] and rng.random() < 0.75 else []
        return ent

    def surface(self, canon, lang):
        return self.rng.choice(SURFACE[canon][lang])

    def write_text(self, ent, ci, lang):
        rng = self.rng
        c = COMMUNITIES[ci]
        s = {k: [self.surface(x, lang) for x in v] for k, v in ent.items()}
        top = s["topik"][0]
        m1 = s["metode"][0]
        m2 = s["metode"][1] if len(s["metode"]) > 1 else ""
        obj = s["objek"][0] if s["objek"] else ""
        ds = s["dataset"][0] if s["dataset"] else ""
        acc = round(rng.uniform(72, 97), 2)
        words = c["words"][lang].split()
        filler = " ".join(rng.sample(words, min(3, len(words))))
        if lang == "id":
            title = rng.choice([
                f"{top} {obj} menggunakan {m1}" + (f" dan {m2}" if m2 else ""),
                f"penerapan {m1} untuk {top}" + (f" pada {obj}" if obj else ""),
                (f"perbandingan {m1} dan {m2} dalam {top}" if m2 else f"implementasi {m1} pada {top}"),
            ])
            sents = [f"Penelitian ini bertujuan melakukan {top}" + (f" terhadap {obj}" if obj else "")
                     + f" menggunakan {m1}" + (f" dan {m2}" if m2 else "") + "."]
            if ds:
                sents.append(f"Data yang digunakan berasal dari {ds} sebanyak {rng.randint(300, 20000)} data.")
            sents.append(f"Tahapan penelitian meliputi praproses, {filler}, pelatihan model, dan evaluasi.")
            sents.append(f"Hasil pengujian menunjukkan {m1} memperoleh akurasi {acc}%"
                         + (f" lebih baik dibandingkan {m2}." if m2 else "."))
            sents.append(rng.choice(["Hasil ini diharapkan membantu pengambilan keputusan.",
                                     "Penelitian selanjutnya dapat menambah jumlah data.",
                                     f"Analisis {filler.split()[0]} menunjukkan pola yang konsisten."]))
        else:
            title = rng.choice([
                f"{top} of {obj} using {m1}" + (f" and {m2}" if m2 else "") if obj else f"{top} using {m1}",
                f"application of {m1} for {top}" + (f" on {obj}" if obj else ""),
                (f"comparison of {m1} and {m2} for {top}" if m2 else f"an approach to {top} with {m1}"),
            ])
            sents = [f"This study performs {top}" + (f" on {obj}" if obj else "")
                     + f" using {m1}" + (f" and {m2}" if m2 else "") + "."]
            if ds:
                sents.append(f"The data were collected from {ds} with {rng.randint(300, 20000)} records.")
            sents.append(f"The research stages include preprocessing, {filler}, model training, and evaluation.")
            sents.append(f"The results show that {m1} achieves an accuracy of {acc}%"
                         + (f", outperforming {m2}." if m2 else "."))
            sents.append(rng.choice(["The findings support data-driven decision making.",
                                     "Future work may enlarge the dataset.",
                                     f"Further analysis of {filler.split()[0]} shows consistent patterns."]))
        return cap_title(title), " ".join(sents)

    def add_work(self, year, authors, ci):
        rng = self.rng
        ent = self.pick_entities(ci, year)
        lang = "id" if rng.random() < 0.65 else "en"
        title, abstract = self.write_text(ent, ci, lang)
        title_alt, abstract_alt = self.write_text(ent, ci, "en" if lang == "id" else "id")
        if lang == "id":
            venue = rng.choice(LOCAL_VENUES)
        else:
            venue = rng.choice(INTL_VENUES) if rng.random() < 0.6 else rng.choice(LOCAL_VENUES)
        wid = f"W{self.next_work}"
        self.next_work += 1
        w = {"wid": wid, "year": year, "authors": authors, "ci": ci, "ent": ent, "lang": lang,
             "title": title, "abstract": abstract, "title_alt": title_alt, "abstract_alt": abstract_alt,
             "venue": venue, "doi": f"10.5555/syn.{year}.{self.next_work}" if rng.random() < 0.75 else "",
             "in_openalex": True}
        for a in authors:
            for b in authors:
                if a != b:
                    self.collab[a].add(b)
            if self.people[a]["kind"] == "student":
                self.people[a]["n"] += 1
        self.works.append(w)
        return w

    def generate(self):
        rng = self.rng
        self.build_people()
        for year in YEARS:
            for lec in self.lecturers:
                p = self.people[lec]
                if year < p["start"]:
                    continue
                n = min(4, self.poisson(p["rate"]))
                for _ in range(n):
                    ci = self.community_of(lec, year)
                    authors = []
                    if rng.random() < 0.6:
                        authors.append(self.student_for(lec, year))
                    authors.append(lec)
                    if rng.random() < 0.5:
                        partner = self.pick_partner(lec, year)
                        if partner and partner not in authors:
                            authors.append(partner)
                    if rng.random() < 0.08:
                        ext = self.new_person("external", INSTITUTIONS[4][0])
                        authors.append(ext)
                    w = self.add_work(year, authors, ci)
                    # sebagian karya jurnal lokal tidak terindeks OpenAlex (hanya di OAI)
                    if w["venue"][0] in OAI_JOURNAL and rng.random() < 0.18:
                        w["in_openalex"] = False
                        w["doi"] = ""

    def poisson(self, lam):
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= self.rng.random()
            if p <= L:
                return k
            k += 1


# --------------------------------------------------------------------------- #
# Penulisan file dengan format harvester
# --------------------------------------------------------------------------- #
def oai_name(name, rng):
    first, last = name.split(" ", 1)
    style = rng.random()
    if style < 0.45:
        return f"{last}, {first}"
    if style < 0.75:
        return name + rng.choice(DEGREES)
    return name


def write_all(g, out):
    rng = g.rng
    out = Path(out)
    oa = out / "openalex"
    oai = out / "oai"
    pdf = out / "pdf"

    works_rows, authorship_rows, wt_rows, wk_rows = [], [], [], []
    oai_rows, pdf_rows = [], []
    used_authors, used_inst = set(), set()
    truth_works = {}
    oa_topic_ids = {c["oa"][0]: c for c in COMMUNITIES}
    for w in g.works:
        ci = w["ci"]
        has_abs = rng.random() < 0.8
        primary = COMMUNITIES[ci]["oa"][0]
        if w["in_openalex"]:
            works_rows.append({
                "work_id": w["wid"], "doi": w["doi"], "title": w["title"],
                "abstract": w["abstract"] if has_abs else "", "has_abstract": 1 if has_abs else 0,
                "year": w["year"], "publication_date": f"{w['year']}-{rng.randint(1, 12):02d}-15",
                "type": "article", "language": w["lang"], "source_id": w["venue"][0],
                "source_name": w["venue"][1], "cited_by_count": int(rng.expovariate(1 / 6)),
                "primary_topic_id": primary})
            n = len(w["authors"])
            for i, a in enumerate(w["authors"]):
                p = g.people[a]
                used_authors.add(a)
                used_inst.add(p["inst"])
                country = next(x[2] for x in INSTITUTIONS if x[0] == p["inst"])
                authorship_rows.append({
                    "work_id": w["wid"], "author_id": a,
                    "author_position": "first" if i == 0 else ("last" if i == n - 1 else "middle"),
                    "is_corresponding": 1 if i == n - 1 else 0, "institution_ids": p["inst"],
                    "countries": country, "raw_author_name": p["name"]})
            wt_rows.append({"work_id": w["wid"], "topic_id": primary,
                            "score": round(rng.uniform(0.9, 0.999), 4), "is_primary": 1})
            if rng.random() < 0.5:
                other = COMMUNITIES[rng.randrange(len(COMMUNITIES))]["oa"][0]
                if other != primary:
                    wt_rows.append({"work_id": w["wid"], "topic_id": other,
                                    "score": round(rng.uniform(0.3, 0.7), 4), "is_primary": 0})
            for j, kw in enumerate(w["ent"]["topik"] + w["ent"]["metode"][:1]):
                wk_rows.append({"work_id": w["wid"], "keyword_id": f"keywords/{kw.replace(' ', '-')}",
                                "keyword": kw, "score": round(0.6 - 0.1 * j, 3)})
        # OAI: jurnal lokal yang punya endpoint OAI
        if w["venue"][0] in OAI_JOURNAL and (not w["in_openalex"] or rng.random() < 0.6):
            jname, host = OAI_JOURNAL[w["venue"][0]]
            num = rng.randint(100, 99999)
            id_title, en_title = (w["title"], w["title_alt"]) if w["lang"] == "id" else (w["title_alt"], w["title"])
            id_abs, en_abs = (w["abstract"], w["abstract_alt"]) if w["lang"] == "id" else (w["abstract_alt"], w["abstract"])
            rid = f"oai:{host}:article/{num}"
            oai_rows.append({
                "record_id": rid, "journal": jname, "doi": w["doi"],
                "url": f"https://{host}/index.php/j/article/view/{num}",
                "title": w["title"], "title_en": en_title, "title_id": id_title,
                "abstract_en": en_abs, "abstract_id": id_abs, "abstract_other": "",
                "keywords": "; ".join(w["ent"]["topik"] + w["ent"]["metode"]),
                "authors": " ; ".join(oai_name(g.people[a]["name"], rng) for a in w["authors"]),
                "year": w["year"], "language": w["lang"], "source": f"{jname}; Vol {w['year'] - 2010}",
                "ds_match": 1, "matched_terms": "; ".join(w["ent"]["topik"])})
            if not w["in_openalex"]:
                w["record_id"] = rid
        elif w["in_openalex"] and not has_abs and rng.random() < 0.6:
            # abstrak didapat dari PDF / halaman artikel (harvest_pdf.py extract)
            pdf_rows.append({
                "work_id": w["wid"], "has_pdf": 1, "n_pages": rng.randint(6, 14), "n_chars": 30000,
                "text_layer": 1, "pdf_meta_title": w["title"],
                "abstract_en": w["abstract"] if w["lang"] == "en" else w["abstract_alt"],
                "abstract_id": w["abstract"] if w["lang"] == "id" else w["abstract_alt"],
                "keywords_en": ", ".join(w["ent"]["metode"]), "keywords_id": "",
                "landing_title": "", "landing_authors": "", "landing_affiliations": "",
                "landing_abstract": "", "landing_keywords": "", "landing_date": "",
                "landing_journal": "", "front_text": w["title"]})
        key = w["wid"] if w["in_openalex"] else w.get("record_id")
        if key:
            truth_works[key] = {"year": w["year"], "community": COMMUNITIES[ci]["key"], "entities": w["ent"],
                                "authors": w["authors"] if w["in_openalex"] else []}

    # beberapa artikel non-data-science di OAI (untuk oai_works_all.csv)
    others = []
    for i in range(max(5, len(oai_rows) // 15)):
        jname, host = OAI_JOURNAL["S100001"]
        others.append({"record_id": f"oai:{host}:article/x{i}", "journal": jname, "doi": "",
                       "url": f"https://{host}/index.php/j/article/view/x{i}",
                       "title": "Evaluasi Pembelajaran Daring di Sekolah Dasar", "title_en": "",
                       "title_id": "Evaluasi Pembelajaran Daring di Sekolah Dasar", "abstract_en": "",
                       "abstract_id": "Penelitian ini mengevaluasi pembelajaran daring di sekolah dasar.",
                       "abstract_other": "", "keywords": "pendidikan", "authors": "Hartono, Sri",
                       "year": 2021, "language": "id", "source": jname, "ds_match": 0, "matched_terms": ""})

    oai_fields = ["record_id", "journal", "doi", "url", "title", "title_en", "title_id", "abstract_en",
                  "abstract_id", "abstract_other", "keywords", "authors", "year", "language", "source",
                  "ds_match", "matched_terms"]
    write_csv(oa / "works.csv", works_rows,
              ["work_id", "doi", "title", "abstract", "has_abstract", "year", "publication_date", "type",
               "language", "source_id", "source_name", "cited_by_count", "primary_topic_id"])
    write_csv(oa / "authors.csv",
              [{"author_id": a, "name": g.people[a]["name"], "orcid": g.people[a]["orcid"]}
               for a in sorted(used_authors)], ["author_id", "name", "orcid"])
    write_csv(oa / "institutions.csv",
              [{"institution_id": i[0], "name": i[1], "country_code": i[2], "type": i[3], "ror": i[4]}
               for i in INSTITUTIONS if i[0] in used_inst],
              ["institution_id", "name", "country_code", "type", "ror"])
    write_csv(oa / "authorships.csv", authorship_rows,
              ["work_id", "author_id", "author_position", "is_corresponding", "institution_ids",
               "countries", "raw_author_name"])
    write_csv(oa / "topics.csv",
              [{"topic_id": tid, "name": c["oa"][1], "subfield_id": "1702",
                "subfield_name": "Artificial Intelligence", "field_id": "17",
                "field_name": "Computer Science", "domain_name": "Physical Sciences"}
               for tid, c in oa_topic_ids.items()],
              ["topic_id", "name", "subfield_id", "subfield_name", "field_id", "field_name", "domain_name"])
    write_csv(oa / "work_topics.csv", wt_rows, ["work_id", "topic_id", "score", "is_primary"])
    write_csv(oa / "work_keywords.csv", wk_rows, ["work_id", "keyword_id", "keyword", "score"])
    write_csv(oai / "oai_works_ds.csv", oai_rows, oai_fields)
    write_csv(oai / "oai_works_all.csv", oai_rows + others, oai_fields)
    write_csv(pdf / "pdf_front.csv", pdf_rows,
              ["work_id", "has_pdf", "n_pages", "n_chars", "text_layer", "pdf_meta_title", "abstract_en",
               "abstract_id", "keywords_en", "keywords_id", "landing_title", "landing_authors",
               "landing_affiliations", "landing_abstract", "landing_keywords", "landing_date",
               "landing_journal", "front_text"])

    truth = {
        "note": "Data sintetis untuk pengujian. Bukan data penelitian.",
        "lecturers": {pid: {"name": g.people[pid]["name"], "inst": g.people[pid]["inst"],
                            "primary": COMMUNITIES[g.people[pid]["primary"]]["key"],
                            "secondary": (COMMUNITIES[g.people[pid]["secondary"]]["key"]
                                          if g.people[pid]["secondary"] is not None else None),
                            "switch": g.people[pid]["switch"]} for pid in g.lecturers},
        "works": truth_works,
    }
    (out / "_synthetic_truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"works_openalex": len(works_rows), "oai_ds": len(oai_rows), "pdf_front": len(pdf_rows),
            "authors": len(used_authors), "lecturers": len(g.lecturers)}


def generate(out, lecturers=40, seed=7):
    g = Gen(lecturers, seed)
    g.generate()
    return write_all(g, out)


def main():
    ap = argparse.ArgumentParser(description="Buat data publikasi sintetis untuk uji pipeline")
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--lecturers", type=int, default=40, help="jumlah dosen (default 40)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    stats = generate(args.out, args.lecturers, args.seed)
    log(f"Data sintetis tersimpan di {args.out}/ : " + ", ".join(f"{k}={v:,}" for k, v in stats.items()))
    log("INGAT: ini data palsu untuk uji/demo, bukan hasil penelitian.")


if __name__ == "__main__":
    main()
