#!/usr/bin/env python3
"""
extract_llm.py - Ekstraksi entitas penelitian (Topik, Metode, Dataset, Objek) dari judul +
abstrak, untuk node Knowledge Graph.

Penyedia (--provider):
  anthropic : Claude API (default model claude-opus-5-6). Mode `sync` (paralel) atau
              `batch` (Message Batches API, biaya 50%, selesai <= 24 jam).
  ollama    : model lokal gratis via Ollama (http://localhost:11434), mis. qwen2.5:7b.
  kamus     : pencocokan kamus_entitas.json (tanpa LLM) -> baseline pembanding & uji cepat.

Perintah:
  estimate  : hitung karya yang akan diproses + perkiraan biaya per model (tanpa API)
  run       : jalankan ekstraksi (resumable; Ctrl+C aman)
  fetch     : (mode batch) cek status batch & ambil hasilnya   [--wait]
  report    : rekap token & biaya aktual dari hasil run + proyeksi sisa
  flatten   : hasil run (JSONL) -> data/extract/mentions.csv  (input normalize_entities.py)
  sample    : buat template anotasi gold standard + petunjuk anotasi
  evaluate  : bandingkan hasil ekstraksi dengan anotasi manual -> Precision/Recall/F1

Contoh:
  python extract_llm.py estimate --data data
  python extract_llm.py run --data data --provider kamus
  python extract_llm.py run --data data --limit 30                  # pilot Claude
  python extract_llm.py report --data data
  python extract_llm.py run --data data --mode batch                # sisanya via batch
  python extract_llm.py fetch --data data --wait
  python extract_llm.py flatten --data data
  python extract_llm.py sample --data data --n 100
  python extract_llm.py evaluate --data data --gold data/extract/gold_annotated.csv

Kredensial Claude API: `ant auth login` (atau set ANTHROPIC_API_KEY). Lihat README.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from common import (append_jsonl, ascii_fold, clean_ws, corpus_paths, log, read_csv, read_jsonl,
                    to_int, write_csv)

ENTITY_TYPES = ["topik", "metode", "dataset", "objek"]
MAX_PER_TYPE = 5
DEFAULT_MODEL = "claude-opus-5-6"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Model yang mendukung server-side fallback (tidak berlaku untuk Haiku dan Batches API)
FALLBACK_MODEL_PREFIXES = ("claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5-6",
                           "claude-fable-5", "claude-mythos-5")
# USD per 1 juta token: (input, output, cache read). Cache write 5 menit = 1.25x input.
# Harga per Desember 2026 - cek https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
CHARS_PER_TOKEN = 3.5  # perkiraan kasar teks campuran ID/EN; angka asli dari `report`

ENTITY_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "canonical_en": {"type": "string"},
        "acronym": {"type": "string"},
    },
    "required": ["text", "canonical_en", "acronym"],
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "topik": {"type": "array", "items": ENTITY_SCHEMA},
        "metode": {"type": "array", "items": ENTITY_SCHEMA},
        "dataset": {"type": "array", "items": ENTITY_SCHEMA},
        "objek": {"type": "array", "items": ENTITY_SCHEMA},
        "bahasa": {"type": "string", "enum": ["id", "en", "other"]},
    },
    "required": ["topik", "metode", "dataset", "objek", "bahasa"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are an information extraction system for a knowledge graph of data science research publications from Indonesia. You read the title, keywords and abstract of ONE publication (written in Indonesian or English) and return the research entities that the text explicitly mentions.

Entity types
1. topik - the research task or problem the study addresses, e.g. sentiment analysis, image classification, object detection, time series forecasting, customer segmentation, recommender system, decision support system. Give the general task first (e.g. image classification) and then a narrower task only if the text states one (e.g. plant disease classification). Use the task, not the application domain.
2. metode - named algorithms, models, techniques or analysis methods that the study applies, proposes or compares, e.g. support vector machine, naive bayes, IndoBERT, k-means, ARIMA, analytic hierarchy process, TF-IDF, SMOTE, transfer learning. Do not include evaluation metrics (accuracy, F1-score, RMSE, confusion matrix), software or tools (Python, RapidMiner, Weka, Google Colab), or generic umbrella terms (machine learning, deep learning, data mining, artificial intelligence) when a more specific method is named.
3. dataset - specific named datasets or concrete data sources, e.g. Twitter, Google Play reviews, MNIST, Kaggle, BPS data, BMKG data, PlantVillage. Not generic words such as "data", "dataset" or "primary data", and not sample sizes.
4. objek - the real-world object, population or application domain that is studied, e.g. app reviews, chili prices, leaf images, MSMEs, students, diabetes patients, online news.

Rules
- Extract only entities stated in the input. Never add entities that are not mentioned.
- At most 5 entities per type, most important first. Return an empty list when a type is absent.
- "text": the entity exactly as written in the input (original language and casing).
- "canonical_en": the standard English name, lowercase, singular, full form. Translate Indonesian terms (analisis sentimen -> sentiment analysis; pohon keputusan -> decision tree; ulasan aplikasi -> app reviews). Expand an acronym when its full form is written or is standard in the field (SVM -> support vector machine; LSTM -> long short-term memory). Keep proper model names but lowercase them (IndoBERT -> indobert, YOLOv5 -> yolov5, C4.5 -> c4.5, ResNet-50 -> resnet-50).
- "acronym": the acronym used in the input for this entity, otherwise an empty string.
- "bahasa": language of the abstract: "id", "en" or "other".

Example 1
Input:
Title: Analisis Sentimen Ulasan Aplikasi Gojek Menggunakan Naive Bayes dan SVM
Keywords: analisis sentimen; text mining
Abstract: Penelitian ini melakukan analisis sentimen terhadap 2.000 ulasan aplikasi Gojek dari Google Play Store. Data diproses dengan TF-IDF, kemudian diklasifikasikan menggunakan Naive Bayes dan Support Vector Machine (SVM). SVM menghasilkan akurasi 89%.
Output:
{"topik": [{"text": "analisis sentimen", "canonical_en": "sentiment analysis", "acronym": ""}], "metode": [{"text": "Support Vector Machine (SVM)", "canonical_en": "support vector machine", "acronym": "SVM"}, {"text": "Naive Bayes", "canonical_en": "naive bayes", "acronym": ""}, {"text": "TF-IDF", "canonical_en": "tf-idf", "acronym": "TF-IDF"}], "dataset": [{"text": "Google Play Store", "canonical_en": "google play reviews", "acronym": ""}], "objek": [{"text": "ulasan aplikasi Gojek", "canonical_en": "app reviews", "acronym": ""}], "bahasa": "id"}

Example 2
Input:
Title: Rice Leaf Disease Classification Using Transfer Learning with ResNet-50
Keywords: deep learning; rice
Abstract: We classify four rice leaf diseases with a convolutional neural network (CNN) built on ResNet-50 and transfer learning. The model is trained on 5,932 images from a Kaggle rice leaf dataset and reaches 95.6% accuracy.
Output:
{"topik": [{"text": "Classification", "canonical_en": "image classification", "acronym": ""}, {"text": "Rice Leaf Disease Classification", "canonical_en": "plant disease classification", "acronym": ""}], "metode": [{"text": "convolutional neural network (CNN)", "canonical_en": "convolutional neural network", "acronym": "CNN"}, {"text": "ResNet-50", "canonical_en": "resnet-50", "acronym": ""}, {"text": "transfer learning", "canonical_en": "transfer learning", "acronym": ""}], "dataset": [{"text": "Kaggle rice leaf dataset", "canonical_en": "kaggle", "acronym": ""}], "objek": [{"text": "rice leaf", "canonical_en": "rice leaves", "acronym": ""}], "bahasa": "en"}

Return only the JSON object for the publication in the user message."""


# --------------------------------------------------------------------------- #
# Korpus & file
# --------------------------------------------------------------------------- #
def extract_dir(args):
    return Path(args.data) / "extract"


def run_name(args):
    if getattr(args, "run_name", None):
        return args.run_name
    if args.provider == "kamus":
        return "kamus"
    return f"{args.provider}-{re.sub(r'[^A-Za-z0-9.]+', '-', args.model)}"


def raw_path(args):
    return extract_dir(args) / "raw" / f"{run_name(args)}.jsonl"


def load_works(args):
    paths = corpus_paths(args.data)
    only = None
    if getattr(args, "only_ids", None):
        only = {r["work_id"] for r in read_csv(args.only_ids) if r.get("work_id")}
    out = []
    for r in read_csv(paths["works"]):
        y = to_int(r.get("year"))
        if args.from_year and y and y < args.from_year:
            continue
        if args.to_year and y and y > args.to_year:
            continue
        if only is not None and r["work_id"] not in only:
            continue
        abstract = clean_ws(r.get("abstract", ""))
        if len(abstract) < args.min_abstract and not args.allow_title_only:
            continue
        out.append({"work_id": r["work_id"], "title": clean_ws(r.get("title", "")),
                    "abstract": abstract, "keywords": clean_ws(r.get("keywords", "")),
                    "year": y, "language": r.get("language", "")})
    return out


def user_text(w):
    parts = [f"Title: {w['title']}"]
    if w.get("keywords"):
        parts.append(f"Keywords: {w['keywords']}")
    parts.append(f"Abstract: {w['abstract'] or '(no abstract)'}")
    return "\n".join(parts)


def done_ids(path):
    """work_id yang sudah sukses di file hasil (baris terakhir per work yang berlaku)."""
    last = {}
    for rec in read_jsonl(path):
        last[rec["work_id"]] = rec
    return {w for w, r in last.items() if r.get("ok")}, last


def clean_result(data):
    """Rapikan keluaran model: buang entri kosong/duplikat, batasi jumlah per tipe."""
    out = {}
    for t in ENTITY_TYPES:
        seen, items = set(), []
        for e in (data.get(t) or []):
            if not isinstance(e, dict):
                continue
            text = clean_ws(str(e.get("text", "")))
            canon = clean_ws(str(e.get("canonical_en", ""))).lower()
            acr = clean_ws(str(e.get("acronym", "")))
            key = canon or text.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            items.append({"text": text, "canonical_en": canon, "acronym": acr})
        out[t] = items[:MAX_PER_TYPE]
    out["bahasa"] = data.get("bahasa", "") if data.get("bahasa") in ("id", "en", "other") else ""
    return out


# --------------------------------------------------------------------------- #
# Penyedia: kamus (tanpa LLM)
# --------------------------------------------------------------------------- #
class KamusExtractor:
    """Pencocokan kamus. Alias yang ditulis KAPITAL di kamus (SVM, SAW) hanya cocok bila di
    teks juga kapital; alias lain tidak peka huruf besar. Alias terpanjang diutamakan."""

    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).resolve().parent / "kamus_entitas.json"
        vocab = json.loads(path.read_text(encoding="utf-8"))
        self.patterns = {}
        for t in ENTITY_TYPES:
            alias_map = {}
            for e in vocab.get(t, []):
                canon = e["canonical"].lower()
                acr = e.get("acronym") or ""
                for a in [e["canonical"]] + e.get("aliases", []) + ([acr] if acr else []):
                    folded = ascii_fold(a)
                    upper_only = folded.isupper() and len(folded) > 1
                    alias_map.setdefault(folded.lower(), (canon, acr, upper_only, folded))
            aliases = sorted((a for a in alias_map if a), key=len, reverse=True)
            if not aliases:
                continue
            rx = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in aliases) + r")(?![\w-])",
                            re.IGNORECASE)
            self.patterns[t] = (rx, alias_map)

    def extract(self, w):
        text = ascii_fold(" ".join([w["title"], w.get("keywords", ""), w["abstract"]]))
        out = {t: [] for t in ENTITY_TYPES}
        for t, (rx, alias_map) in self.patterns.items():
            items, seen = [], set()
            for m in rx.finditer(text):
                surface = m.group(1)
                canon, acr, upper_only, written = alias_map[surface.lower()]
                if upper_only and surface != written:
                    continue
                if canon in seen:
                    continue
                seen.add(canon)
                items.append({"text": surface, "canonical_en": canon,
                              "acronym": surface if acr and surface.lower() == acr.lower() else ""})
            out[t] = items
        id_hits = len(re.findall(r"\b(yang|dan|dengan|untuk|pada|ini)\b", text.lower()))
        en_hits = len(re.findall(r"\b(the|and|with|for|this|of)\b", text.lower()))
        out["bahasa"] = "id" if id_hits > en_hits else "en"
        return {"ok": True, "result": clean_result(out)}


# --------------------------------------------------------------------------- #
# Penyedia: Claude API
# --------------------------------------------------------------------------- #
def supports_fallbacks(model):
    return model.startswith(FALLBACK_MODEL_PREFIXES)


def anthropic_params(model, effort, max_tokens, w):
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_text(w)}],
        "output_config": {"effort": effort,
                          "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    }


def usage_dict(usage):
    if usage is None:
        return {}
    return {k: getattr(usage, k, 0) or 0 for k in
            ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}


def parse_message(msg):
    """Return (data | None, error | None) dari objek Message Claude."""
    if msg.stop_reason != "end_turn":
        return None, f"stop_reason:{msg.stop_reason}"
    text = next((b.text for b in reversed(msg.content) if getattr(b, "type", "") == "text"), "")
    try:
        return clean_result(json.loads(text)), None
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None, "invalid_json"


class AnthropicExtractor:
    def __init__(self, model, effort, max_tokens):
        try:
            import anthropic
        except ImportError:
            raise SystemExit("[ERROR] Library `anthropic` belum terpasang: pip install anthropic")
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def _create(self, params):
        if supports_fallbacks(self.model):
            return self.client.beta.messages.create(**params, betas=[FALLBACK_BETA], fallbacks="default")
        return self.client.messages.create(**params)

    def extract(self, w):
        """Satu karya, mode sync. Return record (dict). Error fatal dilempar sebagai SystemExit."""
        a = self.anthropic
        max_tokens = self.max_tokens
        usage_total = Counter()
        served = self.model
        for attempt in range(3):
            params = anthropic_params(self.model, self.effort, max_tokens, w)
            try:
                msg = self._create(params)
            except (a.AuthenticationError, a.PermissionDeniedError) as e:
                raise SystemExit(f"[ERROR] Kredensial ditolak ({e.__class__.__name__}). "
                                 "Jalankan `ant auth login` atau set ANTHROPIC_API_KEY.")
            except a.NotFoundError:
                raise SystemExit(f"[ERROR] Model `{self.model}` tidak ditemukan. Cek --model.")
            except a.BadRequestError as e:
                return {"ok": False, "error": f"bad_request:{e.message[:200]}", "usage": dict(usage_total)}
            except a.RateLimitError:
                time.sleep(30 * (attempt + 1))
                continue
            except a.APIStatusError as e:
                if attempt < 2:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"ok": False, "error": f"api_{e.status_code}", "usage": dict(usage_total)}
            except a.APIConnectionError:
                if attempt < 2:
                    time.sleep(10 * (attempt + 1))
                    continue
                return {"ok": False, "error": "connection", "usage": dict(usage_total)}
            usage_total.update(usage_dict(msg.usage))
            served = getattr(msg, "model", self.model) or self.model
            data, err = parse_message(msg)
            if data is not None:
                return {"ok": True, "result": data, "usage": dict(usage_total), "served_model": served}
            if err == "stop_reason:max_tokens":
                max_tokens *= 2          # keluaran terpotong: ulangi dengan ruang lebih besar
                continue
            if err in ("stop_reason:schema_enforcement_failed", "invalid_json"):
                continue                 # buang respons, kirim ulang (bisa berhasil)
            return {"ok": False, "error": err, "usage": dict(usage_total), "served_model": served}
        return {"ok": False, "error": "retries_exhausted", "usage": dict(usage_total)}


# --------------------------------------------------------------------------- #
# Penyedia: Ollama (lokal)
# --------------------------------------------------------------------------- #
class OllamaExtractor:
    def __init__(self, model, host):
        import requests
        self.requests = requests
        self.model, self.host = model, host.rstrip("/")

    def extract(self, w):
        body = {"model": self.model, "stream": False, "format": OUTPUT_SCHEMA,
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": user_text(w)}]}
        try:
            r = self.requests.post(f"{self.host}/api/chat", json=body, timeout=600)
        except self.requests.RequestException as e:
            raise SystemExit(f"[ERROR] Ollama tidak bisa dihubungi di {self.host} ({e.__class__.__name__}). "
                             "Jalankan `ollama serve` dan `ollama pull <model>` dulu.")
        if r.status_code != 200:
            return {"ok": False, "error": f"http_{r.status_code}:{r.text[:200]}"}
        j = r.json()
        usage = {"input_tokens": j.get("prompt_eval_count", 0), "output_tokens": j.get("eval_count", 0)}
        try:
            return {"ok": True, "result": clean_result(json.loads(j["message"]["content"])), "usage": usage}
        except (KeyError, json.JSONDecodeError, TypeError):
            return {"ok": False, "error": "invalid_json", "usage": usage}


# --------------------------------------------------------------------------- #
# Perintah: estimate
# --------------------------------------------------------------------------- #
def cost_usd(model, inp, out, cache_read=0, cache_write=0, batch=False):
    if model not in PRICES:
        return None
    pi, po, pc = PRICES[model]
    c = (inp * pi + out * po + cache_read * pc + cache_write * pi * 1.25) / 1e6
    return c * (0.5 if batch else 1.0)


def cmd_estimate(args):
    works = load_works(args)
    done, _ = done_ids(raw_path(args))
    todo = [w for w in works if w["work_id"] not in done]
    if not works:
        raise SystemExit("[ERROR] Tidak ada karya yang lolos filter.")
    user_chars = sum(len(user_text(w)) for w in todo) / max(len(todo), 1)
    sys_tok = len(SYSTEM_PROMPT) / CHARS_PER_TOKEN
    user_tok = user_chars / CHARS_PER_TOKEN
    n = len(todo)
    log(f"Karya lolos filter     : {len(works):,}  (sudah selesai di run '{run_name(args)}': {len(done):,})")
    log(f"Akan diproses          : {n:,}")
    log(f"Rata-rata input/karya  : ~{user_tok:,.0f} token abstrak + ~{sys_tok:,.0f} token instruksi (di-cache)")
    log(f"Asumsi output/karya    : ~{args.out_tokens} token (JSON + thinking effort rendah)")
    log("\nPerkiraan biaya (USD), instruksi dibaca dari cache setelah request pertama:")
    log(f"  {'model':<20} {'sync':>10} {'batch (-50%)':>14}")
    for m in PRICES:
        sync = cost_usd(m, n * user_tok, n * args.out_tokens, cache_read=n * sys_tok, cache_write=sys_tok)
        bat = cost_usd(m, n * user_tok, n * args.out_tokens, cache_read=n * sys_tok,
                       cache_write=sys_tok, batch=True)
        mark = "  <- default" if m == DEFAULT_MODEL else ""
        log(f"  {m:<20} {sync:>10,.2f} {bat:>14,.2f}{mark}")
    log("\nAngka di atas kasar (1 token ~ 3,5 karakter). Untuk angka nyata:")
    log("  1) python extract_llm.py run --limit 30      (pilot)")
    log("  2) python extract_llm.py report              (biaya asli per karya + proyeksi)")
    log("Bandingkan kualitas antar model dengan `evaluate` pada data anotasi sebelum memilih.")
    log("Gratis: --provider ollama (model lokal) atau --provider kamus (baseline tanpa LLM).")


# --------------------------------------------------------------------------- #
# Perintah: run (sync / lokal)
# --------------------------------------------------------------------------- #
def make_extractor(args):
    if args.provider == "kamus":
        return KamusExtractor(args.kamus)
    if args.provider == "ollama":
        return OllamaExtractor(args.model, args.ollama_host)
    return AnthropicExtractor(args.model, args.effort, args.max_tokens)


def cmd_run(args):
    works = load_works(args)
    path = raw_path(args)
    done, last = done_ids(path)
    pending_batch = pending_batch_ids(args) if args.provider == "anthropic" else set()
    todo = [w for w in works if w["work_id"] not in done and w["work_id"] not in pending_batch]
    if not args.retry_failed:
        todo = [w for w in todo if w["work_id"] not in last]
    if args.limit:
        todo = todo[:args.limit]
    log(f"Run '{run_name(args)}': {len(works):,} karya lolos filter, {len(done):,} sudah selesai, "
        f"{len(pending_batch):,} menunggu batch, {len(todo):,} akan diproses.")
    if not todo:
        log("Tidak ada yang perlu diproses (pakai --retry-failed untuk mengulang yang gagal).")
        return
    if args.provider == "anthropic" and args.mode == "batch":
        return submit_batches(args, todo)
    if args.provider == "anthropic":
        log(f"Model {args.model}, effort={args.effort}, {args.workers} thread paralel"
            + (", server-side fallback aktif" if supports_fallbacks(args.model) else ""))
    extractor = make_extractor(args)
    workers = args.workers if args.provider == "anthropic" else 1
    stats = Counter()
    usage = Counter()
    t0 = time.time()
    lock = threading.Lock()

    def job(w):
        rec = extractor.extract(w)
        rec.update({"work_id": w["work_id"], "provider": args.provider,
                    "model": args.model if args.provider != "kamus" else "kamus",
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return rec

    out = append_jsonl(path)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending, it, n_done = set(), iter(todo), 0
    last_log = time.time()
    try:
        while True:
            while len(pending) < workers * 3:
                w = next(it, None)
                if w is None:
                    break
                pending.add(pool.submit(job, w))
            if not pending:
                break
            finished, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in finished:
                rec = fut.result()
                with lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["ok" if rec.get("ok") else rec.get("error", "error").split(":")[0]] += 1
                usage.update(rec.get("usage") or {})
                n_done += 1
                if n_done % 25 == 0:
                    out.flush()
                if (n_done % 25 == 0 and time.time() - last_log >= 10) or n_done == len(todo):
                    last_log = time.time()
                    rate = n_done / max(time.time() - t0, 1e-6)
                    log(f"  {n_done:,}/{len(todo):,}  ok={stats['ok']:,}  {rate * 60:.0f} karya/menit")
    except KeyboardInterrupt:
        log("\nDihentikan (Ctrl+C). Hasil yang sudah selesai tersimpan; jalankan lagi untuk lanjut.")
        for fut in pending:
            fut.cancel()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        out.close()
    log("\nHasil run ini: " + ", ".join(f"{k}={v:,}" for k, v in stats.most_common()))
    if args.provider == "anthropic" and usage:
        c = cost_usd(args.model, usage["input_tokens"], usage["output_tokens"],
                     usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"])
        if c is not None:
            log(f"Token: input={usage['input_tokens']:,} output={usage['output_tokens']:,} "
                f"cache_read={usage['cache_read_input_tokens']:,} -> ~${c:,.4f}")
    log(f"Tersimpan: {path}")
    log(f"Lanjut: python extract_llm.py flatten --data {args.data}" + run_flag(args))


def run_flag(args):
    flag = f" --provider {args.provider}"
    if args.provider != "kamus":
        flag += f" --model {args.model}"
    return flag


# --------------------------------------------------------------------------- #
# Mode batch (Anthropic Message Batches API)
# --------------------------------------------------------------------------- #
def batch_state_path(args):
    return extract_dir(args) / "raw" / f"{run_name(args)}.batches.json"


def load_batch_state(args):
    p = batch_state_path(args)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"batches": []}


def save_batch_state(args, state):
    p = batch_state_path(args)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(p)


def pending_batch_ids(args):
    state = load_batch_state(args)
    return {wid for b in state["batches"] if not b.get("fetched") for wid in b["ids"].values()}


def custom_id(work_id):
    # custom_id hanya boleh huruf/angka/_/- (maks 64); ID OAI berisi ':' dan '/'
    return "w" + hashlib.sha1(work_id.encode()).hexdigest()[:30]


def submit_batches(args, todo):
    try:
        import anthropic
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request
    except ImportError:
        raise SystemExit("[ERROR] Library `anthropic` belum terpasang: pip install anthropic")
    client = anthropic.Anthropic()
    state = load_batch_state(args)
    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start:start + args.batch_size]
        ids = {custom_id(w["work_id"]): w["work_id"] for w in chunk}
        reqs = [Request(custom_id=custom_id(w["work_id"]),
                        params=MessageCreateParamsNonStreaming(
                            **anthropic_params(args.model, args.effort, args.max_tokens, w)))
                for w in chunk]
        try:
            batch = client.messages.batches.create(requests=reqs)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise SystemExit("[ERROR] Kredensial ditolak. Jalankan `ant auth login` atau set ANTHROPIC_API_KEY.")
        state["batches"].append({"id": batch.id, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "model": args.model, "n": len(chunk), "ids": ids, "fetched": False})
        save_batch_state(args, state)
        log(f"  batch {batch.id}: {len(chunk):,} request dikirim")
    log("Batch berjalan di server (biasanya < 1 jam, maks 24 jam). Ambil hasil dengan:")
    log(f"  python extract_llm.py fetch --data {args.data}{run_flag(args)} --wait")


def cmd_fetch(args):
    import anthropic
    client = anthropic.Anthropic()
    state = load_batch_state(args)
    todo = [b for b in state["batches"] if not b.get("fetched")]
    if not todo:
        log("Tidak ada batch yang menunggu.")
        return
    path = raw_path(args)
    while True:
        remaining = 0
        for b in todo:
            if b.get("fetched"):
                continue
            info = client.messages.batches.retrieve(b["id"])
            if info.processing_status != "ended":
                remaining += 1
                rc = info.request_counts
                log(f"  {b['id']}: {info.processing_status} (processing={rc.processing}, "
                    f"succeeded={rc.succeeded}, errored={rc.errored})")
                continue
            stats = Counter()
            with append_jsonl(path) as out:
                for res in client.messages.batches.results(b["id"]):
                    wid = b["ids"].get(res.custom_id)
                    if wid is None:
                        continue
                    rec = {"work_id": wid, "provider": "anthropic", "model": b["model"], "batch": b["id"],
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    if res.result.type == "succeeded":
                        msg = res.result.message
                        data, err = parse_message(msg)
                        rec.update({"ok": data is not None, "usage": usage_dict(msg.usage)})
                        if data is not None:
                            rec["result"] = data
                        else:
                            rec["error"] = err
                    elif res.result.type == "errored":
                        rec.update({"ok": False, "error": f"batch_errored:{res.result.error.error.type}"})
                    else:
                        rec.update({"ok": False, "error": f"batch_{res.result.type}"})
                    stats["ok" if rec["ok"] else rec["error"].split(":")[0]] += 1
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            b["fetched"] = True
            save_batch_state(args, state)
            log(f"  {b['id']}: diambil -> " + ", ".join(f"{k}={v:,}" for k, v in stats.most_common()))
        if not remaining or not args.wait:
            break
        log(f"  {remaining} batch belum selesai; cek lagi 60 detik lagi (Ctrl+C untuk berhenti) ...")
        time.sleep(60)
    if remaining:
        log("Masih ada batch berjalan. Jalankan `fetch` lagi nanti.")
    else:
        log("Semua batch sudah diambil. Yang gagal bisa diulang: run --mode batch --retry-failed")


# --------------------------------------------------------------------------- #
# Perintah: report
# --------------------------------------------------------------------------- #
def cmd_report(args):
    path = raw_path(args)
    done, last = done_ids(path)
    if not last:
        raise SystemExit(f"[ERROR] {path} kosong/tidak ada. Jalankan `run` dulu.")
    usage = Counter()
    n_calls = 0
    batch_usage = Counter()
    errors = Counter()
    for rec in read_jsonl(path):
        target = batch_usage if rec.get("batch") else usage
        target.update(rec.get("usage") or {})
        n_calls += 1
        if not rec.get("ok"):
            errors[rec.get("error", "error").split(":")[0]] += 1
    works = load_works(args)
    remaining = sum(1 for w in works if w["work_id"] not in done)
    per_type = Counter()
    for r in last.values():
        if r.get("ok"):
            for t in ENTITY_TYPES:
                per_type[t] += len(r["result"].get(t, []))
    log(f"Run '{run_name(args)}': {len(done):,} karya sukses, {len(last) - len(done):,} gagal (terakhir).")
    log("Rata-rata entitas per karya: " + ", ".join(
        f"{t}={per_type[t] / max(len(done), 1):.2f}" for t in ENTITY_TYPES))
    if errors:
        log("Error (semua percobaan): " + ", ".join(f"{k}={v:,}" for k, v in errors.most_common()))
    if args.provider != "anthropic":
        return
    total = usage + batch_usage
    log(f"Token total: input={total['input_tokens']:,} output={total['output_tokens']:,} "
        f"cache_read={total['cache_read_input_tokens']:,} cache_write={total['cache_creation_input_tokens']:,}")
    c = (cost_usd(args.model, usage["input_tokens"], usage["output_tokens"],
                  usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"]) or 0) + \
        (cost_usd(args.model, batch_usage["input_tokens"], batch_usage["output_tokens"],
                  batch_usage["cache_read_input_tokens"], batch_usage["cache_creation_input_tokens"],
                  batch=True) or 0)
    log(f"Biaya sejauh ini (perkiraan dari harga daftar): ${c:,.4f}")
    if done:
        per = c / len(done)
        log(f"Biaya per karya: ${per:,.5f} -> proyeksi {remaining:,} karya tersisa: "
            f"${per * remaining:,.2f} (sync) / ~${per * remaining / 2:,.2f} jika batch")


# --------------------------------------------------------------------------- #
# Perintah: flatten
# --------------------------------------------------------------------------- #
def cmd_flatten(args):
    path = raw_path(args)
    _, last = done_ids(path)
    if not last:
        raise SystemExit(f"[ERROR] {path} kosong/tidak ada. Jalankan `run` dulu.")
    rows = []
    cover = Counter()
    n_ok = 0
    for wid, rec in last.items():
        if not rec.get("ok"):
            continue
        n_ok += 1
        res = rec["result"]
        for t in ENTITY_TYPES:
            items = res.get(t, [])
            if items:
                cover[t] += 1
            for rank, e in enumerate(items, 1):
                rows.append({"work_id": wid, "type": t, "text": e["text"], "canonical_en": e["canonical_en"],
                             "acronym": e.get("acronym", ""), "rank": rank, "run": run_name(args)})
    out = extract_dir(args) / "mentions.csv"
    write_csv(out, rows, ["work_id", "type", "text", "canonical_en", "acronym", "rank", "run"])
    log(f"{len(rows):,} mention dari {n_ok:,} karya -> {out}")
    for t in ENTITY_TYPES:
        log(f"  {t:<8} ada di {cover[t]:,} karya ({100 * cover[t] / max(n_ok, 1):.1f}%)")
    log(f"Lanjut: python normalize_entities.py --data {args.data}")


# --------------------------------------------------------------------------- #
# Perintah: sample (gold standard)
# --------------------------------------------------------------------------- #
GUIDE = """# Petunjuk Anotasi Entitas (Gold Standard)

File: `gold_template.csv` (buka di Excel; pemisah kolom `;`). Satu baris = satu publikasi.
Isi kolom `topik`, `metode`, `dataset`, `objek`. Pisahkan beberapa entitas dengan ` | `
(garis tegak). Tulis entitas **seperti tertulis di judul/abstrak** (boleh bahasa Indonesia).
Setelah satu baris selesai, isi kolom `dianotasi` dengan `1` (baris tanpa `1` tidak dinilai,
termasuk baris yang memang tidak punya entitas: tetap isi `1`).

## Definisi (sama persis dengan instruksi ke LLM)
1. **topik**: tugas/masalah penelitian yang dikerjakan (mis. analisis sentimen, klasifikasi
   citra, peramalan deret waktu, segmentasi pelanggan, sistem pendukung keputusan). Tulis
   tugas umum dulu, lalu tugas yang lebih spesifik bila disebut. Bukan domain penerapan.
2. **metode**: algoritma/model/teknik/metode analisis bernama yang dipakai, diusulkan, atau
   dibandingkan (mis. SVM, Naive Bayes, IndoBERT, K-Means, ARIMA, AHP, TF-IDF, SMOTE).
   BUKAN metrik evaluasi (akurasi, F1, RMSE), BUKAN alat/perangkat lunak (Python, RapidMiner,
   Weka), BUKAN istilah payung (machine learning, deep learning, data mining) bila metode yang
   lebih spesifik disebut.
3. **dataset**: dataset bernama atau sumber data konkret (mis. Twitter, ulasan Google Play,
   MNIST, Kaggle, data BPS, data BMKG). BUKAN kata umum "data"/"dataset", BUKAN jumlah sampel.
4. **objek**: objek/populasi/domain dunia nyata yang diteliti (mis. ulasan aplikasi, harga
   cabai, citra daun, UMKM, mahasiswa, pasien diabetes, berita online).

Hanya entitas yang **tertulis** di teks. Jangan menambah dari pengetahuan sendiri.
Maksimal 5 per tipe, yang paling penting dulu.

## Contoh
Judul: Analisis Sentimen Ulasan Aplikasi Gojek Menggunakan Naive Bayes dan SVM
- topik: `analisis sentimen`
- metode: `Support Vector Machine (SVM) | Naive Bayes | TF-IDF`
- dataset: `Google Play Store`
- objek: `ulasan aplikasi Gojek`

## Tips kualitas
- Idealnya 2 anotator mengerjakan file yang sama secara terpisah, lalu hitung kesepakatan:
  `python extract_llm.py evaluate --gold anotator_A.csv --gold2 anotator_B.csv`
- Selisihnya didiskusikan untuk membuat versi final (adjudikasi) sebelum menilai LLM.
"""


def cmd_sample(args):
    works = load_works(args)
    rng = random.Random(args.seed)
    strata = defaultdict(list)
    for w in works:
        strata[(w.get("language") or "?", (w["year"] or 0) // 3)].append(w)
    picked = []
    keys = sorted(strata)
    for k in keys:
        rng.shuffle(strata[k])
    while len(picked) < args.n and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(picked) < args.n:
                picked.append(strata[k].pop())
    rows = [{"work_id": w["work_id"], "year": w["year"], "language": w["language"], "title": w["title"],
             "abstract": w["abstract"], "topik": "", "metode": "", "dataset": "", "objek": "",
             "dianotasi": "", "catatan": ""} for w in picked]
    out = extract_dir(args) / "gold_template.csv"
    write_csv(out, rows, ["work_id", "year", "language", "title", "abstract", "topik", "metode", "dataset",
                          "objek", "dianotasi", "catatan"], excel=True)
    (extract_dir(args) / "PETUNJUK_ANOTASI.md").write_text(GUIDE, encoding="utf-8")
    log(f"{len(rows)} karya (terstratifikasi bahasa x periode 3 tahun) -> {out}")
    log(f"Petunjuk: {extract_dir(args) / 'PETUNJUK_ANOTASI.md'}")
    log("Simpan hasil anotasi dengan nama lain (mis. gold_annotated.csv), lalu jalankan `evaluate`.")


# --------------------------------------------------------------------------- #
# Perintah: evaluate
# --------------------------------------------------------------------------- #
GENERIC_PREFIX = re.compile(r"^(?:metode|algoritma|model|teknik|the|a|an)\s+")
SPELL = {"neighbour": "neighbor", "modelling": "modeling", "optimisation": "optimization",
         "visualisation": "visualization", "colour": "color", "behaviour": "behavior"}


def norm_ent(s):
    s = ascii_fold(s or "").lower()
    s = re.sub(r"\(([^)]*)\)", " ", s)          # buang singkatan dalam kurung: "svm" dicek terpisah
    s = re.sub(r"[^a-z0-9+#.\- ]+", " ", s).replace("-", " ")
    s = clean_ws(s).strip(" .")
    s = GENERIC_PREFIX.sub("", s)
    toks = [SPELL.get(t, t) for t in s.split()]
    if toks and len(toks[-1]) > 3 and toks[-1].endswith("s") and not toks[-1].endswith(("ss", "us", "is")):
        toks[-1] = toks[-1][:-1]
    return " ".join(toks)


def ent_forms(e):
    """Semua bentuk sebuah entitas prediksi: teks, kanonik, singkatan, isi kurung."""
    forms = {norm_ent(e.get("text", "")), norm_ent(e.get("canonical_en", "")), norm_ent(e.get("acronym", ""))}
    for inner in re.findall(r"\(([^)]*)\)", e.get("text", "")):
        forms.add(norm_ent(inner))
    return {f for f in forms if f}


def lenient_match(a, b):
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return False
    if ta <= tb or tb <= ta:
        return True
    return len(ta & tb) / len(ta | tb) >= 0.5


def match_count(pred, gold, mode):
    """Pencocokan 1-1 serakah. pred: list set-bentuk; gold: list string ternormalisasi."""
    used = set()
    tp = 0
    for forms in pred:
        for gi, g in enumerate(gold):
            if gi in used:
                continue
            if g in forms or (mode == "lenient" and any(lenient_match(f, g) for f in forms)):
                used.add(gi)
                tp += 1
                break
    return tp, [g for gi, g in enumerate(gold) if gi not in used]


def read_gold(path):
    gold = {}
    for r in read_csv(path):
        if str(r.get("dianotasi", "")).strip() not in ("1", "ya", "y", "x", "ok"):
            continue
        gold[r["work_id"]] = {t: [norm_ent(x) for x in (r.get(t) or "").split("|") if norm_ent(x)]
                              for t in ENTITY_TYPES}
    return gold


def evaluate_sets(pred_by_work, gold, mode):
    agg = {t: Counter() for t in ENTITY_TYPES}
    errors = []
    for wid, g in gold.items():
        p = pred_by_work.get(wid, {t: [] for t in ENTITY_TYPES})
        for t in ENTITY_TYPES:
            preds = p.get(t, [])
            pred_forms = [ent_forms(e) for e in preds]
            tp, missed = match_count(pred_forms, g[t], mode)
            agg[t]["tp"] += tp
            agg[t]["pred"] += len(preds)
            agg[t]["gold"] += len(g[t])
            # salah positif: prediksi yang tidak cocok satu pun gold
            for e, forms in zip(preds, pred_forms):
                if not any(gg in forms or (mode == "lenient" and any(lenient_match(f, gg) for f in forms))
                           for gg in g[t]):
                    errors.append({"work_id": wid, "type": t, "kind": "FP", "entity": e.get("text", "")})
            for m in missed:
                errors.append({"work_id": wid, "type": t, "kind": "FN", "entity": m})
    rows = []
    tot = Counter()
    for t in ENTITY_TYPES:
        c = agg[t]
        tot.update(c)
        rows.append(prf_row(t, c))
    rows.append(prf_row("micro", tot))
    macro = {k: sum(r[k] for r in rows[:-1]) / len(ENTITY_TYPES) for k in ("precision", "recall", "f1")}
    rows.append({"type": "macro", "tp": "", "pred": "", "gold": "", **{k: round(v, 4) for k, v in macro.items()}})
    return rows, errors


def prf_row(name, c):
    p = c["tp"] / c["pred"] if c["pred"] else 0.0
    r = c["tp"] / c["gold"] if c["gold"] else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"type": name, "tp": c["tp"], "pred": c["pred"], "gold": c["gold"],
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def cmd_evaluate(args):
    gold = read_gold(args.gold)
    if not gold:
        raise SystemExit("[ERROR] Tidak ada baris gold dengan dianotasi=1.")
    out_dir = extract_dir(args) / "eval"
    if args.gold2:
        # kesepakatan antar-anotator: anotator A sebagai acuan, B sebagai "prediksi"
        g2 = read_gold(args.gold2)
        common_ids = set(gold) & set(g2)
        pred = {wid: {t: [{"text": x} for x in g2[wid][t]] for t in ENTITY_TYPES} for wid in common_ids}
        label = "kesepakatan_anotator"
        gold = {wid: gold[wid] for wid in common_ids}
    else:
        _, last = done_ids(raw_path(args))
        pred = {wid: r["result"] for wid, r in last.items() if r.get("ok")}
        missing = [wid for wid in gold if wid not in pred]
        if missing:
            log(f"[PERINGATAN] {len(missing)} karya gold belum diekstrak oleh run '{run_name(args)}' "
                "(dihitung sebagai prediksi kosong). Jalankan: run --only-ids <file gold>")
        label = run_name(args)
    lines = [f"# Evaluasi ekstraksi: {label}", "",
             f"Karya dinilai: {len(gold)}", ""]
    all_rows = []
    for mode in ("exact", "lenient"):
        rows, errors = evaluate_sets(pred, gold, mode)
        for r in rows:
            r["mode"] = mode
        all_rows += rows
        lines += [f"## Pencocokan {mode}", "", "| tipe | TP | prediksi | gold | precision | recall | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['type']} | {r['tp']} | {r['pred']} | {r['gold']} | {r['precision']:.3f} | "
                  f"{r['recall']:.3f} | {r['f1']:.3f} |" for r in rows]
        lines.append("")
        if mode == "exact":
            write_csv(out_dir / f"{label}_errors.csv", errors, ["work_id", "type", "kind", "entity"])
    lines += ["Keterangan: exact = sama setelah normalisasi ringan (huruf kecil, tanda baca, bentuk "
              "jamak, singkatan dalam kurung); lenient = juga diterima bila himpunan kata saling "
              "memuat atau Jaccard >= 0,5. Laporkan keduanya di BAB IV.", ""]
    write_csv(out_dir / f"{label}_eval.csv", all_rows,
              ["mode", "type", "tp", "pred", "gold", "precision", "recall", "f1"])
    (out_dir / f"{label}_eval.md").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))
    log(f"Tersimpan: {out_dir}/{label}_eval.csv/.md dan {label}_errors.csv (analisis kesalahan)")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Ekstraksi entitas topik/metode/dataset/objek")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_opts(p, corpus=True):
        p.add_argument("--data", default="data")
        p.add_argument("--provider", choices=["anthropic", "ollama", "kamus"], default="anthropic")
        p.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
        p.add_argument("--run-name", help="nama run (default: <provider>-<model>)")
        if corpus:
            p.add_argument("--from-year", type=int)
            p.add_argument("--to-year", type=int)
            p.add_argument("--only-ids", help="CSV berkolom work_id (mis. data/subset/works.csv)")
            p.add_argument("--min-abstract", type=int, default=80, help="panjang abstrak minimum (karakter)")
            p.add_argument("--allow-title-only", action="store_true", help="proses juga karya tanpa abstrak")

    p = sub.add_parser("estimate", help="perkiraan jumlah & biaya (tanpa memanggil API)")
    common_opts(p)
    p.add_argument("--out-tokens", type=int, default=350, help="asumsi token output per karya")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("run", help="jalankan ekstraksi (resumable)")
    common_opts(p)
    p.add_argument("--mode", choices=["sync", "batch"], default="sync", help="anthropic: sync atau batch")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"],
                   help="effort Claude (default low: tugas ekstraksi volume besar)")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=4, help="request paralel (mode sync)")
    p.add_argument("--batch-size", type=int, default=10000, help="request per batch (maks 100.000)")
    p.add_argument("--limit", type=int, help="hanya N karya (pilot)")
    p.add_argument("--retry-failed", action="store_true", help="ulangi karya yang gagal")
    p.add_argument("--ollama-host", default="http://localhost:11434")
    p.add_argument("--kamus", help="path kamus (default kamus_entitas.json)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("fetch", help="ambil hasil batch Anthropic")
    common_opts(p, corpus=False)
    p.add_argument("--wait", action="store_true", help="tunggu sampai semua batch selesai")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("report", help="rekap token & biaya aktual")
    common_opts(p)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("flatten", help="JSONL -> mentions.csv")
    common_opts(p, corpus=False)
    p.set_defaults(func=cmd_flatten)

    p = sub.add_parser("sample", help="template anotasi gold standard")
    common_opts(p)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("evaluate", help="Precision/Recall/F1 terhadap anotasi manual")
    common_opts(p, corpus=False)
    p.add_argument("--gold", required=True, help="CSV anotasi (kolom dianotasi=1)")
    p.add_argument("--gold2", help="CSV anotator kedua -> hitung kesepakatan antar-anotator")
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args()
    if args.provider == "ollama" and args.model == DEFAULT_MODEL:
        args.model = "qwen2.5:7b"
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
