#!/usr/bin/env python3
"""
merge_dedup.py - Gabungkan korpus OpenAlex + OAI-PMH (+ abstrak dari PDF/halaman artikel)
menjadi satu korpus bersih tanpa duplikat: data/merged/.

Alur:
  1. Muat data/openalex/*.csv (hasil harvest_openalex.py flatten)
  2. Cocokkan tiap record OAI ke work OpenAlex: DOI dulu, lalu judul (+-1 tahun)
       - cocok  -> isi abstrak OpenAlex yang kosong dari OAI, tambah URL & kata kunci
       - tidak  -> jadi work baru (ID = record_id OAI), penulis berupa nama (ID NAME:...)
  3. Abstrak yang masih kosong diisi dari data/pdf/pdf_front.csv (harvest_pdf.py extract)
  4. Tulis data/merged/{works,authorships,authors,merge_map}.csv + merge_report.txt

Contoh:
  python merge_dedup.py --data data
  python merge_dedup.py --data data --oai-file oai_works_all.csv --link-names

Catatan disambiguasi:
  Penulis dari OAI hanya berupa nama. Default-nya TIDAK digabung ke ID OpenAlex karena
  nama sama belum tentu orang sama. --link-names menggabungkan hanya nama lengkap
  (>= 2 kata, tanpa inisial) yang cocok dengan TEPAT SATU penulis OpenAlex di korpus;
  jumlahnya dilaporkan di merge_report.txt (sebutkan sebagai keterbatasan di skripsi).
"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import ascii_fold, clean_ws, log, norm_doi, read_csv, title_key, to_int, write_csv

DEGREE_PART = re.compile(
    r"^(?:[SMD]\.?\s?[A-Za-z]{1,4}\.?(?:\s?\([A-Za-z]+\))?|Ph\.?\s?D\.?|MBA|M\.?\s?M\.?|"
    r"S\.?\s?E\.?|S\.?\s?T\.?|M\.?\s?T\.?|Ak\.?|CA|Sp\.?\s?[A-Za-z]{1,4}\.?)$", re.I)
PREFIX = re.compile(r"^(?:(?:prof|dr|drs|dra|ir|h|hj)\.?\s+)+", re.I)
MIN_ABSTRACT = 80


def lang_of(raw, default=""):
    raw = (raw or "").lower()
    if raw.startswith(("en", "eng")):
        return "en"
    if raw.startswith(("id", "ind", "in")):
        return "id"
    return default


def parse_person(raw):
    """'Santoso, Budi' / 'Dr. Budi Santoso, S.Kom., M.Kom.' -> 'Budi Santoso'."""
    raw = clean_ws(raw.replace(";", ","))
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    parts = [p for p in parts if not DEGREE_PART.match(p)]
    if not parts:
        return ""
    if len(parts) == 2 and " " not in parts[0] and " " not in parts[1].strip():
        name = f"{parts[1]} {parts[0]}"           # "Last, First"
    elif len(parts) == 2 and " " not in parts[0]:
        name = f"{parts[1]} {parts[0]}"           # "Last, First Middle"
    else:
        name = parts[0]
    name = PREFIX.sub("", name)
    return clean_ws(name)


def name_key(name):
    k = ascii_fold(name).lower().replace(".", " ").replace("-", " ")
    k = re.sub(r"[^a-z ]+", "", k)
    return clean_ws(k)


def full_name_key(k):
    toks = k.split()
    return len(toks) >= 2 and all(len(t) > 1 for t in toks)


def pick_abstract(rec_or_row, lang):
    """Pilih abstrak OAI/PDF sesuai bahasa work; kembalikan (utama, alternatif)."""
    a_id = clean_ws(rec_or_row.get("abstract_id", ""))
    a_en = clean_ws(rec_or_row.get("abstract_en", ""))
    other = clean_ws((rec_or_row.get("abstract_other", "") or "").split(" ||| ")[0])
    order = [a_id, a_en] if lang == "id" else [a_en, a_id]
    cands = [a for a in order + [other] if len(a) >= MIN_ABSTRACT]
    if not cands:
        return "", ""
    return cands[0], (cands[1] if len(cands) > 1 else "")


def main():
    ap = argparse.ArgumentParser(description="Gabung & dedup korpus OpenAlex + OAI + PDF")
    ap.add_argument("--data", default="data")
    ap.add_argument("--oai-file", default="oai_works_ds.csv",
                    help="file di <data>/oai/ (default oai_works_ds.csv)")
    ap.add_argument("--no-oai", action="store_true", help="abaikan data OAI")
    ap.add_argument("--no-pdf", action="store_true", help="abaikan data/pdf/pdf_front.csv")
    ap.add_argument("--link-names", action="store_true",
                    help="gabungkan nama penulis OAI ke ID OpenAlex bila cocok tepat satu")
    ap.add_argument("--from-year", type=int, help="buang karya sebelum tahun ini")
    ap.add_argument("--out", help="folder output (default <data>/merged)")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "merged"
    oa_dir = data / "openalex"
    stats = Counter()

    # ── 1. OpenAlex ────────────────────────────────────────────────────────
    works, order = {}, []
    by_doi, by_title = {}, defaultdict(list)
    oa_authors, authorships = {}, []
    if (oa_dir / "works.csv").exists():
        for r in read_csv(oa_dir / "works.csv"):
            y = to_int(r.get("year"))
            if args.from_year and y and y < args.from_year:
                continue
            wid = r["work_id"]
            if wid in works:
                continue
            abstract = clean_ws(r.get("abstract", ""))
            works[wid] = {
                "work_id": wid, "doi": norm_doi(r.get("doi")), "title": clean_ws(r.get("title", "")),
                "abstract": abstract, "abstract_alt": "",
                "abstract_source": "openalex" if abstract else "", "year": y or "",
                "publication_date": r.get("publication_date", ""), "venue": r.get("source_name", ""),
                "source": "openalex", "language": lang_of(r.get("language"), r.get("language", "")),
                "type": r.get("type", ""), "cited_by_count": r.get("cited_by_count", ""),
                "url": "", "keywords": "", "oai_record_id": ""}
            order.append(wid)
            stats["oa_works"] += 1
            if works[wid]["doi"]:
                by_doi[works[wid]["doi"]] = wid
            tk = title_key(works[wid]["title"])
            if len(tk) >= 20:
                by_title[tk].append(wid)
        if (oa_dir / "authors.csv").exists():
            oa_authors = {r["author_id"]: r for r in read_csv(oa_dir / "authors.csv")}
        for r in read_csv(oa_dir / "authorships.csv"):
            if r["work_id"] not in works:
                continue
            authorships.append({
                "work_id": r["work_id"], "author_id": r["author_id"],
                "author_name": (oa_authors.get(r["author_id"], {}).get("name")
                                or r.get("raw_author_name", "")),
                "raw_name": r.get("raw_author_name", ""),
                "author_position": r.get("author_position", ""),
                "institution_ids": r.get("institution_ids", ""), "source": "openalex"})
    else:
        log(f"[PERINGATAN] {oa_dir / 'works.csv'} tidak ada; hanya memakai OAI.")
    stats["oa_with_abstract"] = sum(1 for w in works.values() if w["abstract"])

    # ── 2. OAI ─────────────────────────────────────────────────────────────
    merge_map = []
    oai_names = []  # (work_id, position, raw, parsed)
    oai_file = data / "oai" / args.oai_file
    if not args.no_oai and oai_file.exists():
        for rec in read_csv(oai_file):
            stats["oai_records"] += 1
            y = to_int(rec.get("year"))
            if args.from_year and y and y < args.from_year:
                stats["oai_skipped_year"] += 1
                continue
            doi = norm_doi(rec.get("doi"))
            target, how = None, ""
            if doi and doi in by_doi:
                target, how = by_doi[doi], "doi"
            else:
                cands = set()
                for t in (rec.get("title"), rec.get("title_en"), rec.get("title_id")):
                    tk = title_key(t or "")
                    if len(tk) >= 20:
                        for wid in by_title.get(tk, []):
                            wy = to_int(works[wid]["year"])
                            if not (y and wy) or abs(wy - y) <= 1:
                                cands.add(wid)
                if len(cands) == 1:
                    target, how = cands.pop(), "title"
            if target:
                w = works[target]
                if w["source"] == "openalex":
                    w["source"] = "openalex+oai"
                if not w["abstract"]:
                    main_abs, alt = pick_abstract(rec, w["language"] or "id")
                    if main_abs:
                        w["abstract"], w["abstract_alt"], w["abstract_source"] = main_abs, alt, "oai"
                        stats["abstract_from_oai"] += 1
                if not w["url"]:
                    w["url"] = rec.get("url", "")
                kws = [k for k in (w["keywords"].split("; ") if w["keywords"] else []) if k]
                for k in (rec.get("keywords") or "").split(";"):
                    k = k.strip()
                    if k and k not in kws:
                        kws.append(k)
                w["keywords"] = "; ".join(kws)
                if not w["oai_record_id"]:
                    w["oai_record_id"] = rec["record_id"]
                if not w["doi"] and doi:
                    w["doi"] = doi
                stats[f"oai_matched_{how}"] += 1
                merge_map.append({"oai_record_id": rec["record_id"], "work_id": target, "match": how})
                continue
            # work baru dari OAI
            wid = rec["record_id"]
            if wid in works:
                stats["oai_duplicate_record"] += 1
                continue
            lang = lang_of(rec.get("language"))
            if not lang:
                lang = "id" if rec.get("title_id") and rec.get("title") == rec.get("title_id") else (
                    "en" if rec.get("title_en") and rec.get("title") == rec.get("title_en") else "id")
            main_abs, alt = pick_abstract(rec, lang)
            title = clean_ws(rec.get("title") or rec.get("title_id") or rec.get("title_en") or "")
            works[wid] = {
                "work_id": wid, "doi": doi, "title": title, "abstract": main_abs, "abstract_alt": alt,
                "abstract_source": "oai" if main_abs else "", "year": y or "", "publication_date": "",
                "venue": rec.get("journal", ""), "source": "oai", "language": lang, "type": "article",
                "cited_by_count": "", "url": rec.get("url", ""),
                "keywords": "; ".join(k.strip() for k in (rec.get("keywords") or "").split(";") if k.strip()),
                "oai_record_id": wid}
            order.append(wid)
            if doi:
                by_doi[doi] = wid
            tk = title_key(title)
            if len(tk) >= 20:
                by_title[tk].append(wid)
            stats["oai_new_works"] += 1
            merge_map.append({"oai_record_id": wid, "work_id": wid, "match": "new"})
            raws = [a for a in (rec.get("authors") or "").split(" ; ") if a.strip()]
            for i, raw in enumerate(raws):
                parsed = parse_person(raw)
                if parsed:
                    oai_names.append((wid, i, len(raws), raw, parsed))
    elif not args.no_oai:
        log(f"[INFO] {oai_file} tidak ada; langkah OAI dilewati.")

    # penulis OAI -> ID NAME: (atau ID OpenAlex dengan --link-names)
    oa_name_index = defaultdict(set)
    if args.link_names:
        for aid, a in oa_authors.items():
            k = name_key(a.get("name", ""))
            if full_name_key(k):
                oa_name_index[k].add(aid)
    name_pretty = defaultdict(Counter)
    for wid, i, n, raw, parsed in oai_names:
        k = name_key(parsed)
        if not k:
            continue
        aid = f"NAME:{k}"
        if args.link_names and full_name_key(k) and len(oa_name_index.get(k, ())) == 1:
            aid = next(iter(oa_name_index[k]))
            stats["oai_names_linked"] += 1
        name_pretty[aid][parsed] += 1
        authorships.append({
            "work_id": wid, "author_id": aid, "author_name": parsed, "raw_name": raw,
            "author_position": "first" if i == 0 else ("last" if i == n - 1 else "middle"),
            "institution_ids": "", "source": "oai"})

    # ── 3. Abstrak dari PDF / halaman artikel ─────────────────────────────
    pdf_file = data / "pdf" / "pdf_front.csv"
    if not args.no_pdf and pdf_file.exists():
        pdf = {r["work_id"]: r for r in read_csv(pdf_file)}
        for w in works.values():
            if w["abstract"]:
                continue
            row = pdf.get(w["work_id"]) or (pdf.get(w["oai_record_id"]) if w["oai_record_id"] else None)
            if not row:
                continue
            main_abs, alt = pick_abstract(row, w["language"] or "id")
            src = "pdf"
            if not main_abs and len(clean_ws(row.get("landing_abstract", ""))) >= MIN_ABSTRACT:
                main_abs, src = clean_ws(row["landing_abstract"]), "landing"
            if main_abs:
                w["abstract"], w["abstract_alt"], w["abstract_source"] = main_abs, alt, src
                stats[f"abstract_from_{src}"] += 1

    # ── 4. Tulis ───────────────────────────────────────────────────────────
    for w in works.values():
        w["has_abstract"] = 1 if w["abstract"] else 0
    seen = set()
    dedup_auth = []
    for a in authorships:
        key = (a["work_id"], a["author_id"])
        if key in seen:
            continue
        seen.add(key)
        dedup_auth.append(a)
    variants = defaultdict(Counter)
    n_works = Counter()
    for a in dedup_auth:
        variants[a["author_id"]][a["raw_name"] or a["author_name"]] += 1
        n_works[a["author_id"]] += 1
    author_rows = []
    for aid in sorted(n_works):
        if aid.startswith("NAME:"):
            name = name_pretty[aid].most_common(1)[0][0] if name_pretty[aid] else aid[5:].title()
            orcid, kind = "", "name"
        else:
            name = oa_authors.get(aid, {}).get("name") or variants[aid].most_common(1)[0][0]
            orcid, kind = oa_authors.get(aid, {}).get("orcid", ""), "openalex"
        author_rows.append({"author_id": aid, "name": name, "orcid": orcid, "id_type": kind,
                            "n_works": n_works[aid],
                            "name_variants": " | ".join(v for v, _ in variants[aid].most_common(5))})

    wfields = ["work_id", "doi", "title", "abstract", "abstract_alt", "abstract_source", "has_abstract",
               "year", "publication_date", "venue", "source", "language", "type", "cited_by_count",
               "url", "keywords", "oai_record_id"]
    write_csv(out / "works.csv", (works[w] for w in order), wfields)
    write_csv(out / "authorships.csv", dedup_auth,
              ["work_id", "author_id", "author_name", "author_position", "institution_ids", "source"])
    write_csv(out / "authors.csv", author_rows,
              ["author_id", "name", "orcid", "id_type", "n_works", "name_variants"])
    write_csv(out / "merge_map.csv", merge_map, ["oai_record_id", "work_id", "match"])

    total = len(works)
    n_abs = sum(1 for w in works.values() if w["abstract"])
    years = [to_int(w["year"]) for w in works.values() if to_int(w["year"])]
    by_src = Counter(w["source"] for w in works.values())
    abs_src = Counter(w["abstract_source"] or "-" for w in works.values())
    n_name = sum(1 for r in author_rows if r["id_type"] == "name")
    lines = [
        "LAPORAN MERGE & DEDUP",
        "=" * 50,
        f"Works OpenAlex (input)          : {stats['oa_works']:,}",
        f"  dengan abstrak (asli OpenAlex): {stats['oa_with_abstract']:,}",
        f"Record OAI (input)              : {stats['oai_records']:,}",
        f"  cocok via DOI                 : {stats['oai_matched_doi']:,}",
        f"  cocok via judul (+-1 tahun)   : {stats['oai_matched_title']:,}",
        f"  work baru (hanya di OAI)      : {stats['oai_new_works']:,}",
        f"  dilewati (filter tahun)       : {stats['oai_skipped_year']:,}",
        f"Abstrak diisi dari OAI          : {stats['abstract_from_oai']:,}",
        f"Abstrak diisi dari PDF          : {stats['abstract_from_pdf']:,}",
        f"Abstrak diisi dari halaman web  : {stats['abstract_from_landing']:,}",
        "",
        f"KORPUS AKHIR                    : {total:,} works",
        f"  punya abstrak                 : {n_abs:,} ({100 * n_abs / max(total, 1):.1f}%)",
        f"  rentang tahun                 : {min(years) if years else '-'} - {max(years) if years else '-'}",
        "  sumber                        : " + ", ".join(f"{k}={v:,}" for k, v in by_src.most_common()),
        "  asal abstrak                  : " + ", ".join(f"{k}={v:,}" for k, v in abs_src.most_common()),
        f"Penulis unik                    : {len(author_rows):,}",
        f"  ID OpenAlex                   : {len(author_rows) - n_name:,}",
        f"  hanya nama (NAME:)            : {n_name:,}",
        f"  nama OAI digabung ke OpenAlex : {stats['oai_names_linked']:,}"
        + ("" if args.link_names else " (opsi --link-names tidak aktif)"),
        f"Authorship                      : {len(dedup_auth):,}",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "merge_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        log(line)
    log(f"\nTersimpan di {out}/ (works.csv, authorships.csv, authors.csv, merge_map.csv, merge_report.txt)")


if __name__ == "__main__":
    main()
