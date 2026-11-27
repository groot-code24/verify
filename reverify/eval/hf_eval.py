"""Batched generation with transformers (GPU on Colab, CPU for smoke tests): dev evaluation + teacher sampling.

python -m reverify.eval.hf_eval --base Qwen/Qwen3-0.6B --adapter checkpoints/x/best_adapter --tag EXP \
    --sets redocred_dev:150 challenge_dev_v1:0 --no-think

Writes the same files as the llama.cpp runner (results/raw_outputs/<id>.jsonl, results/runs/<id>.json) and is
scored by the same evaluate_outputs(). Latency here is batched-GPU time per document, NOT the CPU deployment
latency; the final package is measured with llama.cpp (reverify.inference.llamacpp_runner).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from reverify.format import parse_output, system_prompt, user_prompt
from reverify.inference.llamacpp_runner import ROOT, chatml, evaluate_outputs, load_eval_docs


def load_model(base: str, adapter: str | None = None, quant4: bool = False):
    """fp16 on CUDA (adapter merged on the GPU, which avoids a CPU-RAM peak on Colab's 12 GB), fp32 on CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(adapter or base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        kw["device_map"] = {"": 0}
    if quant4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if not quant4:
            model = model.merge_and_unload()
    model.eval()
    return model, tok


PROMPTS = ("short", "full")  # short = the prompt RE-Verify is trained on; full = definitions + one worked example


def build_prompt(sents: list[str], no_think: bool, prompt: str = "short") -> str:
    """`full` is for untuned baselines, which have never seen the short format (the prompt Opus gets, D-028)."""
    sysp = system_prompt(with_definitions=False) if prompt == "short" else system_prompt(with_definitions=True, one_shot=True)
    return chatml(sysp, user_prompt(sents), no_think)


def generate(model, tok, prompts: list[str], max_new_tokens: int = 384, sample: dict | None = None,
             num_return: int = 1) -> list[list[dict]]:
    """Returns, per prompt, `num_return` dicts {text, completion_tokens, finish_reason}."""
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id, "eos_token_id": tok.eos_token_id}
    if sample:
        kw.update(do_sample=True, temperature=sample["temperature"], top_p=sample["top_p"],
                  num_return_sequences=num_return)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    new = out[:, enc["input_ids"].shape[1]:]
    res = []
    for row in new:
        ids = row.tolist()
        n = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len([i for i in ids if i != tok.pad_token_id])
        res.append({"text": tok.decode(row[:n], skip_special_tokens=True), "completion_tokens": n,
                    "finish_reason": "stop" if tok.eos_token_id in ids else "length"})
    k = num_return if sample else 1
    return [res[i * k:(i + 1) * k] for i in range(len(prompts))]


def batched(docs, batch: int):
    order = sorted(docs, key=lambda d: sum(len(s) for s in d["sents"]))  # similar lengths -> less padding
    for i in range(0, len(order), batch):
        yield order[i:i + batch]


def load_cache(cache) -> dict:
    """Finished generations of an interrupted run ({doc_id: [samples]}); a torn last line is ignored."""
    outs = {}
    if cache is not None and Path(cache).exists():
        for line in Path(cache).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            outs[r["id"]] = r["gens"]
    return outs


def run_generation(model, tok, docs, no_think, batch=16, max_new_tokens=384, sample=None, num_return=1, log_every=5,
                   cache=None, prompt="short"):
    """Generate for every doc with OOM back-off (halves the batch). Returns {doc_id: [samples]}.
    With `cache`, every finished batch is appended to that file and a restarted run skips those docs, so a session
    that ends mid-run loses at most one batch (F-039)."""
    try:
        import torch
        oom, empty_cache = torch.cuda.OutOfMemoryError, torch.cuda.empty_cache
    except ImportError:  # torch-free unit tests (CI)
        oom, empty_cache = MemoryError, (lambda: None)
    ids = {d["id"] for d in docs}
    outs = {k: v for k, v in load_cache(cache).items() if k in ids}
    if outs:
        print(f"[hf_eval] resuming: {len(outs)}/{len(docs)} docs already generated", flush=True)
    todo, b = [d for d in docs if d["id"] not in outs], batch
    cf = None
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        cf = open(cache, "a", encoding="utf-8", newline=chr(10))
    t_start = time.perf_counter()
    while todo:
        chunk = sorted(todo, key=lambda d: sum(len(s) for s in d["sents"]))[:b]
        try:
            t0 = time.perf_counter()
            gens = generate(model, tok, [build_prompt(d["sents"], no_think, prompt) for d in chunk], max_new_tokens,
                            sample, num_return)
            dt = (time.perf_counter() - t0) / len(chunk)
        except oom:
            empty_cache()
            if b == 1:
                raise
            b = max(1, b // 2)
            print(f"[hf_eval] OOM -> batch {b}", flush=True)
            continue
        for d, g in zip(chunk, gens):
            for s in g:
                s["latency_s"] = round(dt, 3)
            outs[d["id"]] = g
            if cf is not None:
                cf.write(json.dumps({"id": d["id"], "gens": g}, ensure_ascii=False) + chr(10))
        if cf is not None:
            cf.flush()
        done_ids = {d["id"] for d in chunk}
        todo = [d for d in todo if d["id"] not in done_ids]
        if len(outs) % (b * log_every) < b:
            print(f"[hf_eval] {len(outs)}/{len(docs)} docs, {time.perf_counter() - t_start:.0f}s", flush=True)
    if cf is not None:
        cf.close()
    return outs


def evaluate(model, tok, data: str, limit, run_id: str, no_think: bool, batch=16, max_new_tokens=384, meta=None,
             prompt="short"):
    docs = load_eval_docs(data, limit)
    partial = ROOT / "results" / "raw_outputs" / f"{run_id}.partial.jsonl"
    gens = run_generation(model, tok, docs, no_think, batch, max_new_tokens, cache=partial, prompt=prompt)
    outputs = {}
    for d in docs:
        g = gens[d["id"]][0]
        rels, ok = parse_output(g["text"])
        outputs[d["id"]] = {"doc_id": d["id"], "raw": g["text"], "relations": rels, "parse_ok": ok,
                            "latency_s": g["latency_s"], "prompt_tokens": 0, "completion_tokens": g["completion_tokens"],
                            "finish_reason": g["finish_reason"]}
    raw = ROOT / "results" / "raw_outputs" / f"{run_id}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in outputs.values()) + "\n", encoding="utf-8", newline="\n")
    res = evaluate_outputs(docs, outputs)
    import torch
    res["meta"] = {"run_id": run_id, "data": data, "n_docs": len(docs), "limit": limit, "runtime": "transformers",
                   "device": "cuda" if torch.cuda.is_available() else "cpu", "batch": batch, "prompt": prompt,
                   "max_new_tokens": max_new_tokens,
                   "date": time.strftime("%Y-%m-%d %H:%M"), **(meta or {})}
    out = ROOT / "results" / "runs" / f"{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    partial.unlink(missing_ok=True)
    b = res["B_verifier"]
    print(f"[eval] {run_id}: B micro F1={b['micro_f1']:.3f} P={b['precision']:.3f} R={b['recall']:.3f} "
          f"unsup={b['unsupported_rate']:.3f} parse_ok={res['efficiency']['parse_ok_rate']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True, help="run ids become <tag>__<set>_<limit|all>")
    ap.add_argument("--sets", nargs="+", required=True, help="name:limit pairs, limit 0 = all docs")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--quant4", action="store_true")
    ap.add_argument("--prompt", choices=PROMPTS, default="short")
    a = ap.parse_args()
    model, tok = load_model(a.base, a.adapter, a.quant4)  # loaded once for every set
    for item in a.sets:
        name, _, lim = item.partition(":")
        lim = int(lim) if lim else 0
        rid = f"{a.tag}__{name}_{lim or 'all'}"
        if (ROOT / "results" / "runs" / f"{rid}.json").exists():  # finished in an earlier session
            print(f"[eval] {rid} already done (restored from the state repo)", flush=True)
            continue
        evaluate(model, tok, name, lim or None, f"{a.tag}__{name}_{lim or 'all'}", a.no_think, a.batch,
                 a.max_new_tokens, {"base": a.base, "adapter": a.adapter, "tag": a.tag}, prompt=a.prompt)


if __name__ == "__main__":
    main()
