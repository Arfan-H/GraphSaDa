#!/usr/bin/env python3
"""
export_preview.py - Buat pratinjau HTML statis GraphSaDa yang berjalan TANPA server.

Antarmukanya sama dengan app.py (web/index.html, app.js, style.css); permintaan API dilayani
web/preview_engine.js (port kgrec.py ke JavaScript) dari data yang diekspor di sini.

Contoh (data sintetis):
  python tools/make_synthetic.py --out demo_data
  python merge_dedup.py --data demo_data
  python extract_llm.py run --data demo_data --provider kamus
  python extract_llm.py flatten --data demo_data --provider kamus
  python normalize_entities.py --data demo_data
  python tools/export_preview.py --data demo_data --out preview            # folder (index.html + file)
  python tools/export_preview.py --data demo_data --out preview --single   # satu file HTML, buka offline

Isi pratinjau = seluruh model (nama peneliti, judul, abstrak). Untuk data asli, pertimbangkan
siapa yang akan melihatnya sebelum membagikan.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import log  # noqa: E402
from kgrec import KG  # noqa: E402

WEB = ROOT / "web"
TITLE = "Pratinjau GraphSaDa"
SEARCH_META = ("Pratinjau interaktif GraphSaDa, prototipe rekomendasi kolaborator riset berbasis knowledge "
               "graph publikasi. Pengguna mencari peneliti, membaca rekomendasi beserta alasannya, melihat "
               "jalur bukti di graph jaringan, mencari dari topik atau abstrak, dan menjelajah graph "
               "peneliti-publikasi-entitas. Tampilan dua panel dengan graph berwarna, mirip alat penemuan riset.")
NOTE = ("Pratinjau statis dengan data sintetis: nama orang, institusi, jurnal, dan judul fiktif. "
        "Mesin rekomendasi berjalan langsung di browser.")
# Skrip pemulih isian formulir (aturan halaman Artifact; tidak berpengaruh di luar claude.ai)
HOT = ("<script type=\"module\">const h=self.claude?.hot,$=i=>document.getElementById(i),v=e=>/checkbox|radio/"
       ".test(e.type)?e.checked:e.value,was={},t={},L=new Promise(r=>addEventListener('DOMContentLoaded',r))."
       "then(()=>document.querySelectorAll('input,textarea,select').forEach(e=>{if(/^[cr]|-o/.test(e.type)||!/"
       "[^a-z](file|select-m.*|pass(wd|words?|code|phrase|port)?|pwd|[a-z]*(secret|token)|(api|private)[\\W_]*"
       "keys?|cc(n.*)?|(credit|debit)?card(n.*)?|cv[vc]|security[\\W_]*(code|num.*)|ssn|iban|pin(code)?|t?otp|"
       "(account|routing)[\\W_]*n(um(ber)?|o)|one-time)[^a-z]/i.test(['',e.type,e.id,e.name,e.autocomplete,"
       "e.ariaLabel,e.placeholder,e.labels?.[0]?.textContent,''].join().replace(/[A-Z]+/g,c=>' '+c)))was[e.id]"
       "=v(e)}));let n=0;for(const x of['keydown','pointerdown'])addEventListener(x,e=>e.isTrusted&&(n=0),true);"
       "addEventListener('input',e=>{t[e.target.id]=1;h?.snapshot(()=>({_:Object.keys(t).filter(i=>i in was&&"
       "$(i)).map(i=>[i,was[i],v($(i))]),n:n+1}))},true);h?.ready(async d=>{await L;if((n=d.n|0)<9)d._?."
       "forEach(([i,a,b])=>{const e=$(i),c=e&&v(e);if(e&&was[i]===a&&c!==b)if(b===!!b)e.click();else if(e."
       "value=b,e.value!==b)e.value=c;else for(const x of['input','change'])e.dispatchEvent(new Event(x,"
       "{bubbles:true}))})})</script>")


def num(v, digits=12):
    return float(f"{float(v):.{digits}g}")


def rows(M, digits=12):
    """CSR -> per baris [indeks, nilai] (indeks naik)."""
    M = M.tocsr()
    M.sort_indices()
    out = []
    for r in range(M.shape[0]):
        a, b = M.indptr[r], M.indptr[r + 1]
        out.append([M.indices[a:b].tolist(), [num(v, digits) for v in M.data[a:b]]])
    return out


def build_bundle(kg):
    vec, Wt, R = kg._text_model()
    emb = kg.fastrp()
    years = kg.years
    types = kg.types
    bundle = {
        "format": 1,
        "note": NOTE,
        "meta": kg.meta(),
        "params": {"alpha": kg.alpha, "gamma": kg.gamma, "half_life": kg.half_life, "ref_year": kg.ref_year,
                   "beta": kg.beta},
        "types": types,
        "type_labels": kg.meta()["type_labels"],
        "authors": {
            "id": kg.author_ids, "name": kg.names, "inst": kg.author_inst,
            "n_works": [int(n) for n in kg.n_works_author],
            "last_year": [kg.author_card(b)["last_year"] for b in range(len(kg.author_ids))],
        },
        "inst_names": kg.inst_names,
        "works": {
            "id": [w["work_id"] for w in kg.works], "title": [w["title"] for w in kg.works],
            "year": [None if np.isnan(y) else int(y) for y in years],
            "venue": [w["venue"] for w in kg.works], "doi": [w["doi"] for w in kg.works],
            "url": [w["url"] for w in kg.works], "language": [w["language"] for w in kg.works],
            "abstract": [w["abstract"][:1500] for w in kg.works],
        },
        "author_works": [kg.A[a].indices.tolist() for a in range(kg.A.shape[0])],
        "work_authors": [kg.At[w].indices.tolist() for w in range(kg.At.shape[0])],
        "ents": {t: {"id": kg.ent_ids[t], "name": kg.ent_names[t], "forms": kg._entity_forms()[t]} for t in types},
        "E": {t: rows(kg.E[t]) for t in types},
        "I": {t: rows(kg.I[t]) for t in types},
        "X": {t: rows(kg.X[t]) for t in types},
        "idf": {t: [num(v) for v in kg.idf[t]] for t in types},
        "Ew": {t: rows(kg.work_entity_matrix(t)[0]) for t in types},
        "idf_w": {t: [num(v) for v in kg.work_entity_matrix(t)[1]] for t in types},
        "C": rows(kg.C, 6),
        "invlog": [num(v) for v in kg.invlog],
        "tfidf": {"vocab": vec.get_feature_names_out().tolist(), "idf": [num(v) for v in vec.idf_],
                  "R": rows(R), "W": rows(Wt)},
        "fastrp": [[num(x, 9) for x in row] for row in emb],     # float32 utuh (9 digit)
    }
    return bundle


def page_html(single, data_json=None):
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace("<title>GraphSaDa · Peta Kolaborasi Riset</title>",
                        f"<title>{TITLE}</title>\n<meta name=\"claude:search\" content=\"{SEARCH_META}\">")
    html = html.replace('<div id="stats" class="stats" aria-live="polite">Memuat model ...</div>',
                        '<div id="stats" class="stats" aria-live="polite">Memuat data pratinjau ...</div>\n'
                        f'  <p class="preview-note">{NOTE}</p>')
    style = (WEB / "style.css").read_text(encoding="utf-8") + (
        "\n.preview-note { flex-basis: 100%; margin: 0; font-size: .8rem; color: var(--muted);"
        " background: var(--accent-soft); border-radius: 8px; padding: .35rem .7rem; }\n")
    scripts_end = ('<script src="/static/vendor/vis-network.min.js"></script>\n'
                   '<script src="/static/app.js"></script>')
    if single:
        def inline(path):
            return path.read_text(encoding="utf-8").replace("</script", "<\\/script")
        html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{style}</style>")
        safe_json = data_json.replace("</", "<\\/")
        body_scripts = (f"<script>\n{inline(WEB / 'vendor' / 'vis-network.min.js')}\n</script>\n"
                        f"<script>window.PREVIEW_DATA = {safe_json};</script>\n"
                        f"<script>\n{inline(WEB / 'preview_engine.js')}\n</script>\n"
                        f"<script>\n{inline(WEB / 'app.js')}\n</script>\n{HOT}")
    else:
        html = html.replace('<link rel="stylesheet" href="/static/style.css">', '<link rel="stylesheet" href="style.css">')
        body_scripts = ('<script src="vendor/vis-network.min.js"></script>\n'
                        '<script src="preview_engine.js"></script>\n'
                        f'<script src="app.js"></script>\n{HOT}')
    assert scripts_end in html, "struktur web/index.html berubah; perbarui export_preview.py"
    return html.replace(scripts_end, body_scripts), style


def main():
    ap = argparse.ArgumentParser(description="Ekspor pratinjau HTML statis GraphSaDa")
    ap.add_argument("--data", default="demo_data")
    ap.add_argument("--out", default="preview")
    ap.add_argument("--single", action="store_true", help="satu file HTML (semua aset & data di dalamnya)")
    ap.add_argument("--half-life", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.3)
    args = ap.parse_args()

    kg = KG(args.data, half_life=None if args.half_life <= 0 else args.half_life, alpha=args.alpha, gamma=args.gamma)
    bundle = build_bundle(kg)
    data_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.single:
        html, _ = page_html(True, data_json)
        target = out / "graphsada_preview.html"
        target.write_text(html, encoding="utf-8")
        log(f"Satu file: {target} ({target.stat().st_size / 1e6:.1f} MB) - buka langsung di browser.")
    else:
        html, style = page_html(False)
        (out / "index.html").write_text(html, encoding="utf-8")
        (out / "style.css").write_text(style, encoding="utf-8")
        (out / "preview_data.json").write_text(data_json, encoding="utf-8")
        for name in ("app.js", "preview_engine.js"):
            shutil.copy(WEB / name, out / name)
        (out / "vendor").mkdir(exist_ok=True)
        shutil.copy(WEB / "vendor" / "vis-network.min.js", out / "vendor" / "vis-network.min.js")
        shutil.copy(WEB / "vendor" / "vis-network-LICENSE-MIT", out / "vendor" / "vis-network-LICENSE-MIT.txt")
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        log(f"Folder pratinjau: {out}/ ({size / 1e6:.1f} MB; data {len(data_json) / 1e6:.1f} MB). "
            "Sajikan lewat server statis, mis.: python -m http.server -d " + str(out))
    log(f"{len(kg.author_ids):,} peneliti, {len(kg.works):,} publikasi, "
        f"{sum(len(kg.ent_ids[t]) for t in kg.types):,} entitas.")


if __name__ == "__main__":
    main()
