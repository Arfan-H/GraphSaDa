"""Uji extract_llm.py: kamus, logika Claude API (klien tiruan, tanpa biaya), batch, evaluasi."""
import json
from types import SimpleNamespace as NS

import anthropic
import pytest

import extract_llm as ex
from common import read_csv, write_csv

GOOD = {"topik": [{"text": "analisis sentimen", "canonical_en": "sentiment analysis", "acronym": ""}],
        "metode": [{"text": "SVM", "canonical_en": "support vector machine", "acronym": "SVM"},
                   {"text": "SVM", "canonical_en": "support vector machine", "acronym": "SVM"}],
        "dataset": [], "objek": [{"text": "ulasan", "canonical_en": "app reviews", "acronym": ""}],
        "bahasa": "id"}
WORK = {"work_id": "W1", "title": "Analisis Sentimen dengan SVM", "abstract": "x" * 100, "keywords": ""}


def msg(stop, payload=None, model="claude-opus-5-6"):
    content = [NS(type="thinking", thinking="")]
    if payload is not None:
        content.append(NS(type="text", text=json.dumps(payload) if isinstance(payload, dict) else payload))
    usage = NS(input_tokens=100, output_tokens=50, cache_creation_input_tokens=0, cache_read_input_tokens=1200)
    return NS(stop_reason=stop, content=content, usage=usage, model=model)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        outer = self

        class Messages:
            def create(self, **kw):
                outer.calls.append(("plain", kw))
                return outer.replies.pop(0)

        class BetaMessages:
            def create(self, **kw):
                outer.calls.append(("beta", kw))
                return outer.replies.pop(0)

        self.messages = Messages()
        self.beta = NS(messages=BetaMessages())


def make(monkeypatch, replies, model="claude-opus-5-6"):
    fake = FakeClient(replies)
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: fake)
    return ex.AnthropicExtractor(model, "low", 4096), fake


def test_sync_success_uses_fallback_and_cache(monkeypatch):
    extractor, fake = make(monkeypatch, [msg("end_turn", GOOD)])
    rec = extractor.extract(WORK)
    assert rec["ok"]
    assert [e["canonical_en"] for e in rec["result"]["metode"]] == ["support vector machine"]  # duplikat dibuang
    kind, kw = fake.calls[0]
    assert kind == "beta" and kw["fallbacks"] == "default" and ex.FALLBACK_BETA in kw["betas"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in kw


def test_haiku_has_no_fallbacks(monkeypatch):
    extractor, fake = make(monkeypatch, [msg("end_turn", GOOD)], model="claude-haiku-5-5")
    assert extractor.extract(WORK)["ok"]
    kind, kw = fake.calls[0]
    assert kind == "plain" and "fallbacks" not in kw


def test_schema_failure_and_max_tokens_are_retried(monkeypatch):
    extractor, fake = make(monkeypatch, [msg("schema_enforcement_failed"), msg("max_tokens", '{"topik": ['),
                                         msg("end_turn", GOOD)])
    rec = extractor.extract(WORK)
    assert rec["ok"]
    assert fake.calls[2][1]["max_tokens"] == 8192          # dinaikkan setelah max_tokens
    assert rec["usage"]["input_tokens"] == 300             # usage dijumlah dari semua percobaan


def test_refusal_is_recorded_not_retried(monkeypatch):
    extractor, fake = make(monkeypatch, [msg("refusal")])
    rec = extractor.extract(WORK)
    assert not rec["ok"] and rec["error"] == "stop_reason:refusal"
    assert len(fake.calls) == 1


def test_kamus_case_rules(tmp_path):
    k = ex.KamusExtractor()
    r = k.extract({"title": "We saw daun padi", "abstract": "Klasifikasi citra daun dengan SVM dan svm. "
                   "Metode SAW dan K-Means. Data dari Twitter.", "keywords": ""})["result"]
    metode = [e["canonical_en"] for e in r["metode"]]
    assert "support vector machine" in metode and "simple additive weighting" in metode and "k-means" in metode
    assert sum(1 for m in metode if m == "simple additive weighting") == 1   # 'saw' huruf kecil tidak cocok
    assert {e["canonical_en"] for e in r["objek"]} >= {"leaf images", "rice"}
    assert r["dataset"][0]["canonical_en"] == "twitter"


def test_batch_submit_and_fetch(monkeypatch, tmp_path):
    data = tmp_path
    write_csv(data / "openalex" / "works.csv",
              [{"work_id": "W1", "title": "Analisis Sentimen", "abstract": "a" * 120, "year": 2024},
               {"work_id": "oai:j.example:article/7", "title": "Klasifikasi", "abstract": "b" * 120, "year": 2023}],
              ["work_id", "title", "abstract", "year"])
    write_csv(data / "openalex" / "authorships.csv", [], ["work_id", "author_id"])
    created = {}

    class Batches:
        def create(self, requests):
            created["requests"] = requests
            return NS(id="msgbatch_1")

        def retrieve(self, bid):
            return NS(processing_status="ended", request_counts=NS(processing=0, succeeded=2, errored=0))

        def results(self, bid):
            out = []
            for r in created["requests"]:
                if len(out) == 0:
                    out.append(NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg("end_turn", GOOD))))
                else:
                    out.append(NS(custom_id=r["custom_id"], result=NS(type="expired")))
            return out

    fake = NS(messages=NS(batches=Batches()))
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: fake)
    args = NS(data=str(data), provider="anthropic", model="claude-opus-5-6", run_name=None, from_year=None,
              to_year=None, only_ids=None, min_abstract=80, allow_title_only=False, mode="batch", effort="low",
              max_tokens=4096, workers=1, batch_size=10, limit=None, retry_failed=False, wait=False)
    ex.cmd_run(args)
    reqs = created["requests"]
    assert len(reqs) == 2 and all(len(r["custom_id"]) <= 64 and ":" not in r["custom_id"] for r in reqs)
    assert "fallbacks" not in reqs[0]["params"]                      # Batches API menolak fallbacks
    assert ex.pending_batch_ids(args) == {"W1", "oai:j.example:article/7"}
    ex.cmd_fetch(args)
    done, last = ex.done_ids(ex.raw_path(args))
    assert len(done) == 1 and len(last) == 2
    assert ex.pending_batch_ids(args) == set()


def test_evaluate_exact_and_lenient(tmp_path, monkeypatch):
    gold = tmp_path / "gold.csv"
    write_csv(gold, [{"work_id": "W1", "topik": "analisis sentimen", "metode": "SVM | Naive Bayes",
                      "dataset": "", "objek": "ulasan aplikasi Gojek", "dianotasi": "1"},
                     {"work_id": "W2", "topik": "x", "metode": "", "dataset": "", "objek": "", "dianotasi": ""}],
              ["work_id", "topik", "metode", "dataset", "objek", "dianotasi"], excel=True)
    g = ex.read_gold(gold)
    assert list(g) == ["W1"]
    pred = {"W1": ex.clean_result({**GOOD, "objek": [{"text": "ulasan aplikasi", "canonical_en": "app reviews",
                                                       "acronym": ""}]})}
    rows, errors = ex.evaluate_sets(pred, g, "exact")
    by = {r["type"]: r for r in rows}
    assert by["topik"]["tp"] == 1 and by["metode"]["tp"] == 1 and by["metode"]["gold"] == 2
    assert by["objek"]["tp"] == 0
    rows_l, _ = ex.evaluate_sets(pred, g, "lenient")
    assert {r["type"]: r for r in rows_l}["objek"]["tp"] == 1     # 'ulasan aplikasi' ⊂ 'ulasan aplikasi gojek'
    assert any(e["kind"] == "FN" and "naive" in e["entity"] for e in errors)


def test_pipeline_outputs(syn_data):
    rows = read_csv(syn_data / "extract" / "mentions.csv")
    assert rows and {r["type"] for r in rows} == {"topik", "metode", "dataset", "objek"}
