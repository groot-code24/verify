"""Silver labeling with self-consistency voting (plan Phase 4), plus an automatic precision gate.

Rule (pre-registered in docs/TRANSFER_DISTILLATION_PLAN.md, adapted for the free tier):
- The teacher samples S outputs per doc (temperature 0.7, top_p 0.95). Every sample goes through the deterministic
  verifier. A relation key (norm s, label, norm o) is KEPT if it appears in >= min_votes samples.
- A doc is DROPPED if any key has an "uncertain" vote count (2 <= votes < min_votes). Such docs make bad negatives
  as well as bad positives. Keys seen in only one sample are treated as noise.
- Gate Q (automatic proxy): apply the same procedure to dev docs with gold labels. Precision of the kept relations
  must be >= the threshold, otherwise min_votes is raised to S and the gate is re-checked once.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from reverify.eval.hf_eval import run_generation
from reverify.eval.metrics import score
from reverify.format import parse_output
from reverify.verifier import norm, verify

ROOT = Path(__file__).resolve().parents[2]


def vote(samples: list[str], sents: list[str], min_votes: int) -> tuple[list[dict] | None, dict]:
    """Returns (kept relations or None if the doc is dropped, vote stats)."""
    counts, first, evs = Counter(), {}, defaultdict(Counter)
    for text in samples:
        rels, _ = parse_output(text)
        keys = set()
        for r in verify(rels, sents).kept:
            k = (norm(r["s"]), r["r"], norm(r["o"]))
            if k in keys:
                continue
            keys.add(k)
            counts[k] += 1
            first.setdefault(k, r)
            evs[k][tuple(r["ev"])] += 1
    uncertain = [k for k, c in counts.items() if 2 <= c < min_votes]
    if uncertain:
        return None, {"uncertain": len(uncertain)}
    kept = [{**first[k], "ev": list(evs[k].most_common(1)[0][0])} for k, c in counts.items() if c >= min_votes]
    return kept, {"kept": len(kept), "noise": sum(1 for c in counts.values() if c < 2)}


def label_docs(model, tok, docs, no_think, samples=4, min_votes=3, temperature=0.7, top_p=0.95, batch_docs=8,
               max_new_tokens=384, cache=None) -> dict:
    """{doc_id: {"samples": [...texts]}} for every doc (raw; voting is applied separately so the threshold can
    change without re-generating)."""
    gens = run_generation(model, tok, docs, no_think, batch=batch_docs, max_new_tokens=max_new_tokens,
                          sample={"temperature": temperature, "top_p": top_p}, num_return=samples, cache=cache)
    return {d["id"]: {"samples": [g["text"] for g in gens[d["id"]]]} for d in docs}


def to_unified_silver(doc: dict, rels: list[dict]) -> dict:
    names = {}
    for r in rels:
        for x in (r["s"], r["o"]):
            names.setdefault(norm(x), x)
    ents = [{"id": f"e{i}", "type": "UNK", "names": [n], "mentions": []} for i, n in enumerate(names.values())]
    idx = {norm(e["names"][0]): e["id"] for e in ents}
    return {"id": doc["id"], "dataset": "silver_v1", "split": "train", "title": doc.get("title", ""),
            "sents": doc["sents"], "entities": ents, "source": doc.get("source"),
            "relations": [{"subject_id": idx[norm(r["s"])], "relation": r["r"], "object_id": idx[norm(r["o"])],
                           "evidence": r["ev"], "evidence_source": "silver", "status": "explicit",
                           "source_labels": ["teacher_vote"]} for r in rels]}


def apply_votes(docs: list[dict], raw: dict, min_votes: int) -> tuple[list[dict], dict]:
    out, st = [], Counter()
    for d in docs:
        if d["id"] not in raw:
            continue
        kept, info = vote(raw[d["id"]]["samples"], d["sents"], min_votes)
        if kept is None:
            st["dropped_uncertain"] += 1
            continue
        st["docs"] += 1
        st["relations"] += len(kept)
        st["abstain_docs"] += int(not kept)
        out.append(to_unified_silver(d, kept))
    return out, dict(st)


def proxy_precision(gold_docs: list[dict], raw: dict, min_votes: int) -> dict:
    """Precision/recall of the voting procedure against gold labels (dropped docs excluded, as in training)."""
    kept_docs, preds = [], {}
    for d in gold_docs:
        kept, _ = vote(raw[d["id"]]["samples"], d["sents"], min_votes)
        if kept is not None:
            kept_docs.append(d)
            preds[d["id"]] = kept
    agg, _ = score(kept_docs, preds)
    return {"precision": agg["precision"], "recall": agg["recall"], "f1": agg["micro_f1"], "pred": agg["pred"],
            "docs_kept": len(kept_docs), "docs_total": len(gold_docs)}


def save_jsonl(rows, path: Path):
    """Atomic: a session killed mid-write leaves no torn file behind (a torn chunk would break every later run)."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
