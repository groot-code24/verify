"""Activation sparsity ("only active neurons are read from RAM"), Phase 0: how much, at what accuracy cost (D-036).

    python -m reverify.sparsity bound --config Qwen/Qwen3-4B                      # speed ceiling from the architecture
    python -m reverify.pipeline sparsity --profile configs/pipeline_colab_t4.yaml --state-repo USER/re-verify-state

At each decoder linear layer, input entries whose magnitude is below a per-layer threshold are set to zero (TEAL-style,
training-free, arXiv 2408.14690); the matching weight columns would then not need to be read. Thresholds are
calibrated on TRAINING documents only, at a target fraction of zeros, and the model is then evaluated on the dev sets
with the same scorer as every other run. This SIMULATES the accuracy effect; it does not make anything faster yet: a
CPU speed-up needs sparse kernels and a matching weight layout (Phases 1-2, docs/SPARSITY_PLAN.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
LEVELS = (0.25, 0.40, 0.50)       # pre-registered (D-036)
CALIB_SET, CALIB_DOCS = "redocred_train_clean", 64


# ------------------------------------------------------------------ ceiling from the architecture (pure, no torch)
def weight_reads(cfg: dict) -> dict:
    """Weights read per generated token, by part: decoder linear layers (can be skipped with activation sparsity) and
    the output projection (vocabulary; read in full for every token)."""
    h, inter, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    hd = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    attn = h * q + 2 * h * kv + q * h
    ffn = 3 * h * inter
    return {"decoder": L * (attn + ffn), "lm_head": cfg["vocab_size"] * h}


def speed_ceiling(cfg: dict, sparsity: float) -> float:
    """Upper bound on the decoding speed-up when `sparsity` of every decoder weight read is skipped: decoding is bound
    by memory reads, the output projection is still read in full; predictor and kernel overheads are ignored."""
    w = weight_reads(cfg)
    return (w["decoder"] + w["lm_head"]) / ((1 - sparsity) * w["decoder"] + w["lm_head"])


def sparsity_to_match(cfg: dict, target_reads: float) -> float | None:
    """Fraction of decoder reads to skip so that one token reads `target_reads` weights (None: impossible)."""
    w = weight_reads(cfg)
    s = 1 - (target_reads - w["lm_head"]) / w["decoder"]
    return s if 0 <= s <= 1 else None


# ------------------------------------------------------------------ simulation (torch)
def decoder_linears(model):
    import torch
    layers = model.get_decoder().layers if hasattr(model, "get_decoder") else model.model.layers
    return [(f"{i}.{n}", m) for i, layer in enumerate(layers) for n, m in layer.named_modules()
            if isinstance(m, torch.nn.Linear)]


def calibrate(model, tok, docs, levels, no_think: bool, max_per_layer: int = 200_000) -> dict:
    """Per-layer magnitude thresholds at each sparsity level, from the inputs seen while reading `docs`."""
    import torch

    from reverify.eval.hf_eval import build_prompt
    samples, hooks = {}, []
    for name, m in decoder_linears(model):
        def grab(_m, args, name=name):
            x = args[0].detach().abs().flatten().float()
            buf = samples.setdefault(name, [])
            if sum(t.numel() for t in buf) < max_per_layer:
                buf.append(x[torch.randperm(x.numel(), device=x.device)[:20_000]].cpu())
        hooks.append(m.register_forward_pre_hook(grab))
    try:
        with torch.no_grad():
            for d in docs:
                enc = tok(build_prompt(d["sents"], no_think), return_tensors="pt", add_special_tokens=False).to(model.device)
                model(**enc)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for name, buf in samples.items():
        v = torch.cat(buf)
        out[name] = {str(s): float(torch.quantile(v, s)) for s in levels}
    return out


class Sparsifier:
    """Zeroes small inputs of every decoder linear layer during generation and counts the zeros it made."""

    def __init__(self, model, thresholds: dict, level: float):
        self.zeros = self.total = 0
        self.hooks = []
        for name, m in decoder_linears(model):
            t = thresholds[name][str(level)]

            def zero(_m, args, t=t):
                x = args[0]
                mask = x.abs() < t
                self.zeros += int(mask.sum())
                self.total += mask.numel()
                return (x.masked_fill(mask, 0),) + tuple(args[1:])
            self.hooks.append(m.register_forward_pre_hook(zero))

    def remove(self) -> float:
        for h in self.hooks:
            h.remove()
        return round(self.zeros / max(1, self.total), 4)


def simulate(base, adapter, tag, sets, levels=LEVELS, no_think=True, batch=8, max_new_tokens=384) -> dict:
    from reverify.eval.hf_eval import evaluate, load_model
    from reverify.inference.llamacpp_runner import load_eval_docs
    model, tok = load_model(base, adapter)
    thr_file = ROOT / "results" / "sparsity" / f"THRESHOLDS_{tag}.json"
    if thr_file.exists():
        thr = json.loads(thr_file.read_text())
    else:
        thr = calibrate(model, tok, load_eval_docs(CALIB_SET, CALIB_DOCS), levels, no_think)
        thr_file.parent.mkdir(parents=True, exist_ok=True)
        thr_file.write_text(json.dumps(thr), encoding="utf-8", newline="\n")
    done = {}
    for lv in levels:
        stag = f"SPARSE{int(lv * 100)}_{tag}"
        for name, lim in sets.items():
            rid = f"{stag}__{name}_{lim or 'all'}"
            if (RUNS / f"{rid}.json").exists():
                continue
            sp = Sparsifier(model, thr, lv)
            try:
                evaluate(model, tok, name, lim or None, rid, no_think, batch, max_new_tokens,
                         {"base": base, "adapter": adapter, "tag": stag, "target_sparsity": lv})
            finally:
                achieved = sp.remove()
            r = json.loads((RUNS / f"{rid}.json").read_text())
            r["meta"]["achieved_sparsity"] = achieved
            (RUNS / f"{rid}.json").write_text(json.dumps(r, indent=2), encoding="utf-8", newline="\n")
            done[rid] = achieved
    return done


# ------------------------------------------------------------------ Phase 0 gate (pre-registered, D-036)
def gate(dense: dict, sparse: dict, max_f1_drop: float = 0.01, max_unsup_rise: float = 0.01) -> bool:
    """dense/sparse: {"score": mean selection F1 on dev, "unsup": unsupported rate on Re-DocRED dev}. A level passes
    if it costs at most 1 F1 point and raises the unsupported rate by at most 0.01."""
    return sparse["score"] >= dense["score"] - max_f1_drop and sparse["unsup"] <= dense["unsup"] + max_unsup_rise


def summary(ctx, tag: str, levels=LEVELS) -> dict:
    from reverify.pipeline import b_f1, run_id
    sel_sets = ctx.profile["selection_sets"]

    def stats(t):
        f1 = [b_f1(run_id(t, s, ctx.profile["dev_sets"][s])) for s in sel_sets]
        p = RUNS / f"{run_id(t, 'redocred_dev', ctx.profile['dev_sets']['redocred_dev'])}.json"
        if None in f1 or not p.exists():
            return None
        return {"score": round(sum(f1) / len(f1), 4), "unsup": json.loads(p.read_text())["B_verifier"]["unsupported_rate"]}
    dense, rows = stats(tag), {}
    for lv in levels:
        sp = stats(f"SPARSE{int(lv * 100)}_{tag}")
        if dense and sp:
            rows[str(lv)] = {**sp, "passes": gate(dense, sp)}
    return {"dense": dense, "levels": rows}


def run(ctx) -> dict:
    """Pipeline command `sparsity`: the selected model (after stage 14), dev sets only, GPU."""
    from reverify import pipeline as P
    sel = ctx.status.get("selected")
    if not sel:
        return {"waiting_for": "select (stage 14)"}
    P._prefetch(sel["base"])
    tag = sel["tag"]
    sets = dict(ctx.profile["dev_sets"])
    live = {RUNS.parent / "raw_outputs" / f"SPARSE{int(lv * 100)}_{tag}__{s}_{l or 'all'}.partial.jsonl"
            for lv in LEVELS for s, l in sets.items()}
    ctx.live_files.update(live)
    try:
        P.sh([P.PY, "-m", "reverify.sparsity", "simulate", "--base", sel["base"], "--adapter", P.sel_adapter(ctx),
              "--tag", tag, "--sets", *P.sets_arg(sets), *(["--no-think"] if ctx.profile["no_think"] else [])])
    finally:
        ctx.live_files.difference_update(live)
    for f in list(RUNS.glob(f"SPARSE*_{tag}__*.json")) + list((ROOT / "results" / "sparsity").glob(f"*_{tag}.json")):
        ctx.push_ws(f)
    for f in (RUNS.parent / "raw_outputs").glob(f"SPARSE*_{tag}__*.jsonl"):
        ctx.push_ws(f)
    res = summary(ctx, tag)
    out = ROOT / "results" / "sparsity" / f"SUMMARY_{tag}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    ctx.push_ws(out)
    print(f"[sparsity] {res}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bound")
    b.add_argument("--config", required=True, help="HF model id or local folder with config.json")
    s = sub.add_parser("simulate")
    s.add_argument("--base", required=True)
    s.add_argument("--adapter", default=None)
    s.add_argument("--tag", required=True)
    s.add_argument("--sets", nargs="+", required=True, help="name:limit pairs, limit 0 = all")
    s.add_argument("--no-think", action="store_true")
    s.add_argument("--batch", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "bound":
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(a.config).to_dict()
        w = weight_reads(cfg)
        print(json.dumps({"decoder_weights": w["decoder"], "lm_head_weights": w["lm_head"],
                          "ceiling": {str(x): round(speed_ceiling(cfg, x), 2) for x in (0.25, 0.4, 0.5, 0.7, 0.9)}},
                         indent=2))
    else:
        sets = {k: int(v or 0) for k, _, v in (x.partition(":") for x in a.sets)}
        print(simulate(a.base, a.adapter, a.tag, sets, no_think=a.no_think, batch=a.batch))


if __name__ == "__main__":
    main()
