"""Does BHIMM-0.6B keep Qwen3-0.6B's general abilities?

Runs the same public benchmark items through two GGUF models with llama.cpp on CPU, using raw ChatML
prompts so both see exactly the same input:

  arc    ARC-Challenge test, multiple choice, thinking off, greedy          (knowledge + short reasoning)
  gsm8k  GSM8K test, thinking on, Qwen's recommended sampling, fixed seeds  (multi-step reasoning)
  chat   a few open prompts, thinking off, saved for side-by-side reading   (style, instruction following)

Items are a fixed random sample (seed 0) of public test sets; nothing here touches project data.
Results append to one JSONL per model and task, so an interrupted run resumes where it stopped.

  python scripts/general_eval.py --model bhimm=models/compare/bhimm/...gguf --model qwen=models/compare/qwen/...gguf
  python scripts/general_eval.py --report
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reverify.eval.general import CHAT_PROMPTS, chatml, load_items, score  # noqa: E402

OUT = Path("results/general_eval")


def run(name: str, path: str, task: str, n: int) -> None:
    from llama_cpp import Llama

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}__{task}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    items = [it for it in load_items(task, n) if it["id"] not in done]
    if not items:
        print(f"[{name}/{task}] already complete"); return
    think = task == "gsm8k"
    llm = Llama(model_path=path, n_ctx=3072 if think else 1024, verbose=False, seed=0)
    for k, it in enumerate(items, 1):
        kw = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=2400, seed=1000 + k) if think else \
             dict(temperature=0.0, top_k=1, max_tokens=24 if task == "arc" else 350)
        t0 = time.time()
        r = llm.create_completion(chatml(it["prompt"], think), stop=["<|im_end|>"], **kw)
        dt = time.time() - t0
        text = r["choices"][0]["text"]
        toks = r["usage"]["completion_tokens"]
        rec = {"id": it["id"], "model": name, "task": task, "gold": it["gold"], "output": text,
               "tokens": toks, "seconds": round(dt, 2), **score(task, it, text)}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{name}/{task}] {len(done) + k}/{len(done) + len(items)} correct={rec.get('correct')} "
              f"{toks} tok {dt:.1f}s", flush=True)
    del llm


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def report() -> None:
    rows = {}
    for f in sorted(OUT.glob("*.jsonl")):
        model, task = f.stem.split("__")
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        rows[(model, task)] = recs
    print(f"{'model':8} {'task':6} {'n':>4} {'accuracy':>9} {'95% CI':>15} {'tok/s':>6} {'avg tok':>8} extra")
    for (model, task), recs in sorted(rows.items(), key=lambda x: (x[0][1], x[0][0])):
        n = len(recs)
        tps = sum(r["tokens"] for r in recs) / max(sum(r["seconds"] for r in recs), 1e-9)
        avg = sum(r["tokens"] for r in recs) / n
        if task == "chat":
            print(f"{model:8} {task:6} {n:>4} {'-':>9} {'-':>15} {tps:6.1f} {avg:8.0f}"); continue
        k = sum(bool(r["correct"]) for r in recs)
        lo, hi = wilson(k, n)
        extra = ""
        if task == "gsm8k":
            extra = f"finished thinking {sum(r['finished_thinking'] for r in recs)}/{n}"
        if task == "arc":
            extra = f"no letter {sum(r['pred'] is None for r in recs)}/{n}"
        print(f"{model:8} {task:6} {n:>4} {k / n:9.3f} [{lo:.3f}, {hi:.3f}] {tps:6.1f} {avg:8.0f} {extra}")
    # paired view: same items, both models
    models = sorted({m for m, _ in rows})
    if len(models) == 2:
        for task in ("arc", "gsm8k"):
            a, b = rows.get((models[0], task)), rows.get((models[1], task))
            if not a or not b:
                continue
            ca, cb = {r["id"]: r["correct"] for r in a}, {r["id"]: r["correct"] for r in b}
            both = set(ca) & set(cb)
            only_a = sum(ca[i] and not cb[i] for i in both)
            only_b = sum(cb[i] and not ca[i] for i in both)
            print(f"{task}: on {len(both)} shared items, only {models[0]} right {only_a}, only {models[1]} right {only_b}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="name=path.gguf (repeatable)")
    ap.add_argument("--tasks", default="arc,chat,gsm8k")
    ap.add_argument("--arc-n", type=int, default=150)
    ap.add_argument("--gsm8k-n", type=int, default=50)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(); return
    models = [m.split("=", 1) for m in a.model]
    for task in a.tasks.split(","):  # task by task, so partial results already compare both models
        for name, path in models:
            run(name, path, task, {"arc": a.arc_n, "gsm8k": a.gsm8k_n, "chat": len(CHAT_PROMPTS)}[task])
    report()


if __name__ == "__main__":
    main()
