"""Deployed runtime (reverify.engine, reverify.cli) with a fake llama.cpp model: no weights, no network (D-029)."""
import json
import re
import threading
import urllib.request

import pytest

from reverify.engine import Engine
from reverify.pipeline import runtime_rule


class FakeLLM:
    """Answers like a perfect extractor for 'X acquired Y.' sentences; is cut off when shown more than `cut` sentences."""

    def __init__(self, cut=5):
        self.cut, self.calls = cut, []

    def tokenize(self, b, add_bos=False, special=True):
        return b.split()

    def create_completion(self, prompt, max_tokens, temperature, top_k, stop):
        user = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        lines = re.findall(r"^\[(\d+)\] (.*)$", user, flags=re.M)
        self.calls.append(len(lines))
        rels = [{"s": m.group(1), "r": "ACQUIRED", "o": m.group(2), "ev": [int(i)]}
                for i, s in lines if (m := re.match(r"(\w+) acquired (\w+)\.", s))]
        cut = len(lines) > self.cut
        text = json.dumps({"relations": rels})[: 40 if cut else None]
        return {"choices": [{"text": text, "finish_reason": "length" if cut else "stop"}],
                "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": max_tokens if cut else 20}}


def doc(n, deals=(1, 7, 10)):
    names = [f"Firm{i}" for i in range(2 * n + 2)]
    return [f"{names[i]} acquired {names[i + n]}." if i in deals else f"Sentence {i} mentions nothing." for i in range(n)]


def test_short_document_is_read_in_one_call_exactly_like_plain():
    llm = FakeLLM()
    out = Engine(llm=llm, mode="auto", n_ctx=10_000, max_tokens=50).run(doc(4, deals=(1,)))
    assert out["windows"] == 1 and llm.calls == [4] and out["finish_reason"] == "stop"


def test_cut_off_document_is_reread_in_windows_with_global_evidence_ids():
    llm = FakeLLM(cut=5)
    eng = Engine(llm=llm, mode="auto", n_ctx=10_000, window=4, overlap=1, max_tokens=50)
    sents = doc(12)
    out = eng.run(sents)
    assert llm.calls[0] == 12 and all(c <= 4 for c in llm.calls[1:])   # full try, then windows
    assert out["finish_reason"] == "stop" and out["windows"] == len(llm.calls) - 1
    got = sorted((r["s"], r["o"], tuple(r["ev"])) for r in out["relations"])
    assert got == [("Firm1", "Firm13", (1,)), ("Firm10", "Firm22", (10,)), ("Firm7", "Firm19", (7,))]  # no duplicates
    public = eng.extract(sents)
    assert {r["evidence"] for r in public["relations"]} == {sents[1], sents[7], sents[10]}
    assert public["meta"]["windows"] > 1 and not public["meta"]["cut_off"]


def test_document_longer_than_the_context_skips_the_full_try():
    llm = FakeLLM(cut=99)
    eng = Engine(llm=llm, mode="auto", n_ctx=120, window=3, overlap=1, max_tokens=10)
    sents = doc(12)
    assert not eng.fits(sents)
    eng.run(sents)
    assert max(llm.calls) <= 3                                   # never sent whole
    covered = {i for st, en in eng.spans(sents) for i in range(st, en)}
    assert covered == set(range(12))                             # every sentence is read


def test_plain_mode_never_windows():
    llm = FakeLLM(cut=5)
    out = Engine(llm=llm, mode="plain", max_tokens=50).run(doc(12))
    assert llm.calls == [12] and out["finish_reason"] == "length"


def test_engine_rejects_bad_settings():
    with pytest.raises(ValueError):
        Engine(llm=FakeLLM(), mode="fast")
    with pytest.raises(ValueError):
        Engine(llm=FakeLLM(), window=4, overlap=4)


def test_runtime_rule_is_dev_only_and_conservative():
    plain = {"score": 0.56, "unsup": 0.50}
    assert runtime_rule(plain, {"score": 0.58, "unsup": 0.51}) == "auto"
    assert runtime_rule(plain, {"score": 0.55, "unsup": 0.40}) == "plain"   # lower dev F1
    assert runtime_rule(plain, {"score": 0.60, "unsup": 0.60}) == "plain"   # many more unsupported claims


def test_holdout_never_overlaps_the_150_dev_docs_used_for_decisions():
    from reverify.inference.llamacpp_runner import ROOT, load_eval_docs
    if not (ROOT / "data" / "processed" / "redocred_dev.jsonl").exists():
        pytest.skip("data not built")
    used = {d["id"] for d in load_eval_docs("redocred_dev", 150)}
    held = {d["id"] for d in load_eval_docs("redocred_dev_holdout", 0)}
    assert held and not used & held and len(used | held) == len(load_eval_docs("redocred_dev", None))


def test_local_server_extracts_and_rejects_bad_requests():
    from http.server import ThreadingHTTPServer

    from reverify.cli import make_handler
    eng = Engine(llm=FakeLLM(), mode="auto", n_ctx=10_000, max_tokens=50)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, threading.Lock()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        req = urllib.request.Request(url + "/extract", data=json.dumps({"text": "Firm1 acquired Firm2."}).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req).read())
        assert [(r["subject"], r["object"]) for r in out["relations"]] == [("Firm1", "Firm2")]
        assert json.loads(urllib.request.urlopen(url + "/health").read())["status"] == "ok"
        bad = urllib.request.Request(url + "/extract", data=b'{"nope": 1}', headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        srv.shutdown()


def test_short_cut_off_document_is_split_in_halves_not_reread_whole():
    llm = FakeLLM(cut=3)
    out = Engine(llm=llm, mode="auto", n_ctx=10_000, window=8, overlap=2, max_tokens=50).run(doc(6, deals=(1, 4)))
    assert llm.calls[0] == 6 and all(c <= 3 for c in llm.calls[1:]) and out["windows"] >= 2
    assert sorted(r["ev"][0] for r in out["relations"]) == [1, 4] and out["finish_reason"] == "stop"


def test_low_ram_kv_cache_is_opt_in():
    from reverify.engine import llama_kwargs
    std = llama_kwargs("m.gguf", 2048, 2)
    assert "type_k" not in std and not std.get("flash_attn") and std["n_ctx"] == 2048 and std["n_threads"] == 2
    low = llama_kwargs("m.gguf", 2048, 2, "q8_0")
    assert low["flash_attn"] and low["type_k"] == low["type_v"] == 8
    with pytest.raises(ValueError):
        llama_kwargs("m.gguf", 2048, 2, "q4")
    with pytest.raises(ValueError):
        Engine(llm=FakeLLM(), kv_cache="q4")
    assert Engine(llm=FakeLLM(), n_ctx=10_000, kv_cache="q8_0").extract("Firm1 acquired Firm2.")["meta"]["kv_cache"] == "q8_0"
