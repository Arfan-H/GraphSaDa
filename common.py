#!/usr/bin/env python3
"""
common.py - Utilitas bersama untuk skrip pipeline (merge, ekstraksi, normalisasi,
rekomendasi, evaluasi, Neo4j, web).

Skrip harvester lama (harvest_openalex.py, harvest_oai.py, make_subset.py) sengaja
tidak diubah; skrip baru memakai modul ini supaya cara baca/tulis CSV seragam.
"""
import csv
import hashlib
import re
import sys
import unicodedata
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

WS_RE = re.compile(r"\s+")


def log(msg=""):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def read_csv(path):
    """Baca CSV jadi list of dict. Tahan BOM dan pemisah ';' (Excel Indonesia)."""
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = ";" if head.count(";") > head.count(",") else ","
        return [{(k or "").strip(): (v if v is not None else "") for k, v in row.items()}
                for row in csv.DictReader(f, delimiter=delim)]


def write_csv(path, rows, fields, excel=False):
    """Tulis list of dict. excel=True -> UTF-8 BOM + ';' agar rapi dibuka di Excel ID."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = "utf-8-sig" if excel else "utf-8"
    with open(path, "w", newline="", encoding=enc) as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore",
                           delimiter=";" if excel else ",")
        w.writeheader()
        n = 0
        for r in rows:
            w.writerow(r)
            n += 1
    return n


def read_jsonl(path):
    """Baca JSONL; baris terakhir yang terpotong (proses dihentikan paksa) dilewati."""
    import json
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def append_jsonl(path):
    """Buka JSONL untuk ditambah; jika baris terakhir terpotong, mulai di baris baru."""
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_nl = f.read(1) != b"\n"
    f = open(path, "a", encoding="utf-8")
    if needs_nl:
        f.write("\n")
    return f


def to_int(x, default=None):
    try:
        return int(float(str(x).strip()))
    except (TypeError, ValueError):
        return default


def to_float(x, default=0.0):
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Normalisasi teks & ID
# --------------------------------------------------------------------------- #
def norm_doi(doi):
    if not doi:
        return ""
    d = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d.strip()


def ascii_fold(text):
    """'Naïve Bäyes' -> 'Naive Bayes'."""
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")


def title_key(title):
    """Kunci pencocokan judul: huruf kecil, hanya alfanumerik, spasi tunggal."""
    t = ascii_fold(title).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return WS_RE.sub(" ", t).strip()


def slugify(text, maxlen=80):
    s = re.sub(r"[^a-z0-9]+", "-", ascii_fold(text).lower()).strip("-")
    if len(s) > maxlen:
        s = s[:maxlen - 9].rstrip("-") + "-" + hashlib.sha1(text.encode()).hexdigest()[:8]
    return s or hashlib.sha1(text.encode()).hexdigest()[:12]


def clean_ws(text):
    return WS_RE.sub(" ", text or "").strip()


# --------------------------------------------------------------------------- #
# Lokasi data
# --------------------------------------------------------------------------- #
def corpus_paths(data_dir):
    """Kembalikan path works/authorships/authors yang dipakai pipeline hilir.

    Prioritas: data/merged (hasil merge_dedup.py) -> data/openalex (hasil flatten).
    """
    data = Path(data_dir)
    merged = data / "merged"
    if (merged / "works.csv").exists() and (merged / "authorships.csv").exists():
        return {"kind": "merged", "works": merged / "works.csv",
                "authorships": merged / "authorships.csv", "authors": merged / "authors.csv"}
    oa = data / "openalex"
    if (oa / "works.csv").exists() and (oa / "authorships.csv").exists():
        return {"kind": "openalex", "works": oa / "works.csv",
                "authorships": oa / "authorships.csv", "authors": oa / "authors.csv"}
    raise SystemExit(f"[ERROR] Tidak ada data/merged maupun data/openalex di {data}. "
                     "Jalankan harvest_openalex.py flatten atau merge_dedup.py dulu.")
