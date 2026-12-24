"""Uji normalize_entities.py dengan variasi tulisan khas keluaran LLM."""
from common import read_csv, write_csv
from conftest import run
from normalize_entities import base_key, singular_candidates

MENTIONS = [
    ("W1", "metode", "Support Vector Machine (SVM)", "support vector machine", "SVM"),
    ("W2", "metode", "SVM", "svm", "SVM"),
    ("W3", "metode", "support vector machines", "support vector machines", ""),
    ("W4", "metode", "K-Means", "k-means", ""),
    ("W5", "metode", "KMeans", "kmeans", ""),
    ("W6", "metode", "YOLOv5", "yolov5", ""),
    ("W7", "metode", "YOLOv8", "yolov8", ""),
    ("W8", "metode", "long short-term memory", "long short-term memory", "LSTM"),
    ("W9", "metode", "Long Short Term Memmory", "long short term memmory", ""),
    ("W10", "metode", "naive Bayes classifier", "naive bayes classifier", ""),
    ("W11", "metode", "machine learning", "machine learning", ""),
    ("W12", "dataset", "MovieLens", "movielens", ""),
    ("W13", "metode", "IndoBERT", "indobert", ""),
    ("W14", "metode", "BERT", "bert", ""),
    ("W15", "metode", "naive bayes", "naive bayes", ""),
]


def write_mentions(path):
    write_csv(path / "extract" / "mentions.csv",
              [{"work_id": w, "type": t, "text": x, "canonical_en": c, "acronym": a, "rank": 1, "run": "t"}
               for w, t, x, c, a in MENTIONS],
              ["work_id", "type", "text", "canonical_en", "acronym", "rank", "run"])


def entity_of(path):
    return {r["work_id"]: r["entity_id"] for r in read_csv(path / "kg" / "work_entities.csv")}


def test_keys():
    assert base_key("metode K-Means") == "k means"
    assert base_key("naive Bayes classifier") == "naive bayes"
    assert base_key("K-Nearest Neighbours") == "k nearest neighbors"
    assert base_key("Convolutional Neural Network (CNN)") == "convolutional neural network"
    assert singular_candidates("data analyses") == ["data analysis", "data analyse"]
    assert singular_candidates("movielens") == ["movielen"]          # hanya dipakai bila ada di korpus
    assert singular_candidates("naive bayes") == []


def test_merges_without_kamus(tmp_path):
    write_mentions(tmp_path)
    out = run("normalize_entities.py", "--data", tmp_path, "--no-kamus")
    e = entity_of(tmp_path)
    assert e["W1"] == e["W2"] == e["W3"] == "metode:support-vector-machine"     # singkatan + jamak
    assert e["W4"] == e["W5"]                                                 # kunci rapat
    assert e["W6"] != e["W7"]                                                 # angka versi beda
    assert e["W8"] == e["W9"]                                                 # salah ketik (fuzzy)
    assert e["W10"] == e["W15"]                                               # 'classifier' dibuang
    assert e["W13"] != e["W14"]                                               # IndoBERT != BERT
    assert "W11" not in e                                                     # stoplist
    assert e["W12"] == "dataset:movielens"
    names = {r["entity_id"]: r["name"] for r in read_csv(tmp_path / "kg" / "entities.csv")}
    assert names["metode:indobert"] == "IndoBERT"
    assert "Penggabungan per cara" in out


def test_kamus_as_vocabulary(tmp_path):
    write_mentions(tmp_path)
    run("normalize_entities.py", "--data", tmp_path)
    e = entity_of(tmp_path)
    assert e["W6"] == e["W7"] == "metode:yolo"                                # kamus: varian YOLO -> yolo


def test_override_and_review(tmp_path):
    write_mentions(tmp_path)
    write_csv(tmp_path / "kg" / "entity_overrides.csv", [{"type": "metode", "dari": "indobert", "ke": "bert"}],
              ["type", "dari", "ke"])
    run("normalize_entities.py", "--data", tmp_path, "--no-kamus")
    e = entity_of(tmp_path)
    assert e["W13"] == e["W14"]
    review = read_csv(tmp_path / "kg" / "normalization_review.csv")
    assert any("override" in r["members"] for r in review)
