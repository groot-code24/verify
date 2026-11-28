"""CPU inference with llama.cpp (GGUF) + grammar-constrained compact JSON output.

python -m reverify.inference.llamacpp_runner --model models/x.gguf --data redocred_dev --limit 50 \
    --run-id base_qwen25_05b --threads 4 [--short-prompt] [--no-think]

Writes results/raw_outputs/<run_id>.jsonl (raw text, parsed relations, timings) and
results/runs/<run_id>.json (scores for Architecture A = raw, B = +deterministic verifier,
B+ = +verifier+hedge filter).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

from reverify.eval.metrics import bootstrap_ci, score
from reverify.format import json_grammar, parse_output, system_prompt, user_prompt
from reverify.verifier import verify


def peak_rss_mb():
    from reverify.engine import peak_rss_mb as f
    return f()

ROOT = Path(__file__).resolve().parents[2]


# Re-DocRED dev documents never used for any decision: every selection, gate and dev table uses the seeded 150-doc
# subset; the other 349 form a held-out set for the deployed runtime (D-029).
HOLDOUT = {"redocred_dev_holdout": ("redocred_dev", 150)}


def load_eval_docs(name: str, limit: int | None, seed: int = 0) -> list[dict]:
    if name in HOLDOUT:
        base, used_n = HOLDOUT[name]
        used = {d["id"] for d in load_eval_docs(base, used_n, seed)}
        docs = [d for d in load_eval_docs(base, None) if d["id"] not in used]
        if limit and limit < len(docs):
            docs = sorted(random.Random(seed).sample(docs, limit), key=lambda d: d["id"])
        return docs
    if name.startswith("challenge"):
        from reverify.data.challenge import load_challenge
        docs = load_challenge(ROOT / "benchmark" / f"{name}.jsonl")
        excl = ROOT / "benchmark" / f"{name}.excluded_ids.txt"
        if excl.exists():  # items exposed in published files: excluded for every system (D-026)
            drop = {ln.strip() for ln in excl.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
            docs = [d for d in docs if d["id"] not in drop]
    else:
        docs = [json.loads(l) for l in open(ROOT / "data" / "processed" / f"{name}.jsonl", encoding="utf-8")]
    if limit and limit < len(docs):
        docs = random.Random(seed).sample(docs, limit)  # fixed seeded subset
        docs.sort(key=lambda d: d["id"])
    return docs


def chatml(system: str, user: str, no_think: bool) -> str:
    p = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return p + ("<think>\n\n</think>\n\n" if no_think else "")


class LlamaExtractor:
    def __init__(self, model_path: str, threads: int = 4, n_ctx: int = 4096, short_prompt: bool = False,
                 no_think: bool = False, grammar: bool = True, one_shot: bool = False, kv_cache: str = "f16"):
        from llama_cpp import Llama, LlamaGrammar

        from reverify.engine import llama_kwargs
        t0 = time.perf_counter()
        self.llm = Llama(**llama_kwargs(model_path, n_ctx, threads, kv_cache))
        self.load_s = time.perf_counter() - t0
        self.grammar = LlamaGrammar.from_string(json_grammar(), verbose=False) if grammar else None
        self.system = system_prompt(with_definitions=not short_prompt, one_shot=one_shot)
        self.no_think = no_think

    def extract(self, sents: list[str], max_tokens: int = 512) -> dict:
        prompt = chatml(self.system, user_prompt(sents), self.no_think)
        t0 = time.perf_counter()
        out = self.llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0, top_k=1,
                                         grammar=self.grammar, stop=["<|im_end|>"])
        dt = time.perf_counter() - t0
        text = out["choices"][0]["text"]
        rels, ok = parse_output(text)
        return {"raw": text, "relations": rels, "parse_ok": ok, "latency_s": round(dt, 3),
                "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
                "finish_reason": out["choices"][0]["finish_reason"]}


def evaluate_outputs(docs: list[dict], outputs: dict) -> dict:
    # Only the documents of this evaluation: a resumed run file can hold outputs for docs outside the
    # current subset, which previously leaked into the efficiency stats (FAILURES.md F-013).
    outputs = {d["id"]: outputs[d["id"]] for d in docs}
    res = {}
    variants = {
        "A_raw": lambda o, d: o["relations"],
        "B_verifier": lambda o, d: verify(o["relations"], d["sents"]).kept,
        "B+_verifier_hedge": lambda o, d: verify(o["relations"], d["sents"], hedge_filter=True).kept,
    }
    for name, fn in variants.items():
        preds = {d["id"]: fn(outputs[d["id"]], d) for d in docs}
        agg, ds = score(docs, preds)
        agg["micro_f1_ci95"] = bootstrap_ci(ds, n=500)
        agg["micro_f1_strict_match"] = score(docs, preds, match="strict")[0]["micro_f1"]
        res[name] = agg
    lat = [o["latency_s"] for o in outputs.values()]
    res["efficiency"] = {
        "mean_latency_s": round(sum(lat) / len(lat), 3), "p50_latency_s": round(sorted(lat)[len(lat) // 2], 3),
        "max_latency_s": round(max(lat), 3),
        "mean_completion_tokens": round(sum(o["completion_tokens"] for o in outputs.values()) / len(lat), 1),
        "mean_prompt_tokens": round(sum(o["prompt_tokens"] for o in outputs.values()) / len(lat), 1),
        "parse_ok_rate": round(sum(o["parse_ok"] for o in outputs.values()) / len(lat), 4),
        "truncated_rate": round(sum(o["finish_reason"] == "length" for o in outputs.values()) / len(lat), 4),
        "windowed_rate": round(sum(o.get("windows", 1) > 1 for o in outputs.values()) / len(lat), 4)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="redocred_dev")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--short-prompt", action="store_true")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--one-shot", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--mode", choices=["plain", "auto"], default="plain",
                    help="auto = the deployed runtime (reverify.engine): sentence windows when a document does not fit "
                         "or its answer is cut off (D-029). plain = the frozen final-test configuration.")
    ap.add_argument("--n-ctx", type=int, default=None, help="default 4096 (plain) / 2048 (auto)")
    ap.add_argument("--n-batch", type=int, default=512, help="llama.cpp batch (128 in the low-RAM preset)")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--kv-cache", choices=["f16", "q8_0"], default="f16",
                    help="q8_0 = opt-in low-RAM KV cache (D-030); f16 = every tested configuration")
    a = ap.parse_args()
    if a.mode == "auto" and (not a.short_prompt or not a.no_grammar or a.one_shot):
        raise SystemExit("--mode auto is the deployed runtime: use it with --short-prompt --no-grammar")

    docs = load_eval_docs(a.data, a.limit)
    raw_dir = ROOT / "results" / "raw_outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{a.run_id}.jsonl"
    done = {}
    if raw_path.exists():  # resumable: skip docs already processed
        for l in open(raw_path, encoding="utf-8"):
            r = json.loads(l)
            done[r["doc_id"]] = r
    if a.mode == "auto":
        from reverify.engine import Engine
        ex = Engine(a.model, mode="auto", threads=a.threads, n_ctx=a.n_ctx, window=a.window, overlap=a.overlap,
                    max_tokens=a.max_tokens, no_think=a.no_think, kv_cache=a.kv_cache, n_batch=a.n_batch)
    else:
        ex = LlamaExtractor(a.model, a.threads, n_ctx=a.n_ctx or 4096, short_prompt=a.short_prompt, no_think=a.no_think,
                            grammar=not a.no_grammar, one_shot=a.one_shot, kv_cache=a.kv_cache)
    print(f"model loaded in {ex.load_s:.2f}s; {len(done)} cached outputs", flush=True)
    with open(raw_path, "a", encoding="utf-8", newline="\n") as f:
        for i, d in enumerate(docs):
            if d["id"] in done:
                continue
            o = ex.run(d["sents"]) if a.mode == "auto" else ex.extract(d["sents"], a.max_tokens)
            o["doc_id"] = d["id"]
            done[d["id"]] = o
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i+1}/{len(docs)} {o['latency_s']}s ctok={o['completion_tokens']}", flush=True)
    res = evaluate_outputs(docs, done)
    res["meta"] = {"run_id": a.run_id, "model": a.model, "model_bytes": os.path.getsize(a.model), "data": a.data,
                   "n_docs": len(docs), "limit": a.limit, "threads": a.threads, "short_prompt": a.short_prompt,
                   "grammar": not a.no_grammar, "one_shot": a.one_shot, "load_s": round(ex.load_s, 2), "cpu": platform.processor(),
                   "mode": a.mode, "n_ctx": a.n_ctx or (2048 if a.mode == "auto" else 4096),
                   "window": a.window if a.mode == "auto" else None, "overlap": a.overlap if a.mode == "auto" else None,
                   "peak_rss_mb": peak_rss_mb(), "cpu_count": os.cpu_count(), "kv_cache": a.kv_cache,
                   "max_tokens": a.max_tokens,
                   "date": time.strftime("%Y-%m-%d %H:%M")}
    out = ROOT / "results" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.run_id}.json").write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    for k in ("A_raw", "B_verifier", "B+_verifier_hedge"):
        r = res[k]
        print(f"{k:20s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['micro_f1']:.3f} macroF1={r['macro_f1']:.3f} "
              f"evF1={r['evidence_f1']} unsup={r['unsupported_rate']:.3f} rev={r['reversal_error_rate']:.3f} "
              f"abst={r['abstention_accuracy']}")
    print(res["efficiency"])


if __name__ == "__main__":
    main()
