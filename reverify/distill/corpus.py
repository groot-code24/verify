"""Unlabeled business text for silver labeling (teacher -> student distillation, plan Phase 4).

Sources (streamed; nothing is fully downloaded):
- English Wikipedia (wikimedia/wikipedia 20231101.en, CC BY-SA 3.0): lead sections of company / business-person articles.
- EDGAR-CORPUS (eloukas/edgar-corpus, Apache-2.0; SEC 10-K filings): first sentences of "Item 1. Business".

Leakage guards (Re-DocRED is built from Wikipedia):
- any article whose title appears in Re-DocRED train/dev/test is skipped;
- any doc with >= 50% 8-gram overlap with a Re-DocRED dev/test doc is skipped.

python -m reverify.distill.corpus --wiki 5000 --edgar 3000 --out data/processed/corpus_unlabeled.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from reverify.data.build import shingles
from reverify.format import split_sentences
from reverify.verifier import norm

ROOT = Path(__file__).resolve().parents[2]
WIKI_SHARDS = [f"hf://datasets/wikimedia/wikipedia/20231101.en/train-{i:05d}-of-00041.parquet" for i in range(41)]
EDGAR_FILES = [f"hf://datasets/eloukas/edgar-corpus/{y}/validate.jsonl" for y in (2020, 2019, 2018, 2017, 2016)]
BUSINESS = re.compile(r"\b(company|corporation|conglomerate|subsidiar(y|ies)|headquartered|founded|co-founded|"
                      r"acquired|acquisition|merger|investor|invested|venture capital|chief executive|CEO|"
                      r"manufacturer|developer|startup|holding company|publisher|retailer|airline|bank)\b", re.I)
JUNK = re.compile(r"[�•●·|]|https?://|\.{4,}|^(Report of|Table of Contents|PART |Item \d)", re.I)
# First-person sentences (EDGAR "we acquired X") have no nameable subject; they would teach the student to
# ignore real acquisitions, so they are dropped rather than labeled.
FIRST_PERSON = re.compile(r"\b(we|our|us|ours)\b", re.I)
# The first sentence of a Wikipedia lead must define the subject as a business entity or business person.
WIKI_SUBJECT = re.compile(
    r"\b(is|was|are|were)\b[^.]{0,80}\b(company|corporation|conglomerate|manufacturer|retailer|bank|airline|"
    r"publisher|developer|firm|startup|brand|holding company|investment|subsidiary|business(wo)?man|"
    r"entrepreneur|executive|investor|founder|industrialist|venture capitalist|studio|label|chain)\b", re.I)
EDGAR_JUNK = re.compile(r"forward-looking|Consolidated (Balance|Statements?)|Form 10-K|Securities and Exchange|"
                        r"Exchange Act|Securities Act|Litigation Reform|Annual Report|Notes to|Declaration of Trust|"
                        r"incorporated by reference|risk factors", re.I)
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-",
                        "\xa0": " ", "�": "'"})


def clean_sents(text: str, max_sents: int, drop_first_person: bool = False) -> list[str]:
    text = text.translate(QUOTES)
    text = re.sub(r"^\s*Item\s+1\.?\s*Business\.?\s*", "", text, flags=re.I)
    out = []
    for s in split_sentences(text):
        s = re.sub(r"\s+", " ", s).strip()
        if not (6 <= len(s.split()) <= 60) or JUNK.search(s) or not s[0].isupper():
            continue
        if drop_first_person and FIRST_PERSON.search(s):
            continue
        out.append(s)
        if len(out) >= max_sents:
            break
    return out


def _reference(processed: Path):
    titles, test_sh = set(), set()
    for split in ("train", "dev", "test"):
        p = processed / f"redocred_{split}.jsonl"
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            titles.add(norm(d["title"]))
            if split != "train":
                test_sh |= shingles(" ".join(d["sents"]))
    return titles, test_sh


def _ok(sents, test_sh, min_sents) -> bool:
    if len(sents) < min_sents or not BUSINESS.search(" ".join(sents)):
        return False
    sh = shingles(" ".join(sents))
    return not sh or len(sh & test_sh) / len(sh) < 0.5


def collect(n_wiki: int, n_edgar: int, max_sents: int = 12, min_sents: int = 3, processed: Path | None = None,
            wiki_shards=None, edgar_files=None) -> tuple[list[dict], dict]:
    from datasets import load_dataset
    processed = processed or ROOT / "data" / "processed"
    titles, test_sh = _reference(processed)
    docs, stats = [], {"wiki_seen": 0, "wiki_title_leak": 0, "edgar_seen": 0}
    for shard in (wiki_shards or WIKI_SHARDS):
        if sum(d["source"] == "wikipedia" for d in docs) >= n_wiki:
            break
        for r in load_dataset("parquet", data_files=shard, split="train", streaming=True):
            stats["wiki_seen"] += 1
            if norm(r["title"]) in titles:
                stats["wiki_title_leak"] += 1
                continue
            lead = r["text"].split("\n\n")[0] if r["text"] else ""
            if not BUSINESS.search(lead[:1500]):
                continue
            sents = clean_sents(lead[:4000], max_sents)
            if sents and WIKI_SUBJECT.search(sents[0]) and _ok(sents, test_sh, min_sents):
                docs.append({"id": f"wiki-{r['id']}", "source": "wikipedia", "title": r["title"], "sents": sents})
                if sum(d["source"] == "wikipedia" for d in docs) >= n_wiki:
                    break
    n_e = 0
    for f in (edgar_files or EDGAR_FILES):
        if n_e >= n_edgar:
            break
        for r in load_dataset("json", data_files=f, split="train", streaming=True):
            stats["edgar_seen"] += 1
            sents = [s for s in clean_sents((r.get("section_1") or "")[:12000], max_sents * 2, drop_first_person=True)
                     if not EDGAR_JUNK.search(s)][:max_sents]
            if sum(bool(BUSINESS.search(s)) for s in sents) >= 2 and _ok(sents, test_sh, min_sents):
                docs.append({"id": f"edgar-{r['cik']}-{r['year']}", "source": "edgar", "title": r.get("filename", ""),
                             "sents": sents})
                n_e += 1
                if n_e >= n_edgar:
                    break
    seen, uniq = set(), []
    for d in docs:  # exact-duplicate removal (same filer, repeated boilerplate)
        k = norm(" ".join(d["sents"]))
        if k not in seen:
            seen.add(k)
            uniq.append(d)
    stats.update(kept=len(uniq), wiki=sum(d["source"] == "wikipedia" for d in uniq),
                 edgar=sum(d["source"] == "edgar" for d in uniq))
    return uniq, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", type=int, default=5000)
    ap.add_argument("--edgar", type=int, default=3000)
    ap.add_argument("--max-sents", type=int, default=12)
    ap.add_argument("--out", default="data/processed/corpus_unlabeled.jsonl")
    a = ap.parse_args()
    docs, stats = collect(a.wiki, a.edgar, a.max_sents)
    out = ROOT / a.out
    out.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
