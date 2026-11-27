"""Teacher top-k logits at every target-token position (plan Phase 5, logit-level KD).

Teacher and student must share the tokenizer and chat template (Qwen3 0.6B..14B do: byte-identical
tokenizer.json, verified 2026-11-20), so the training examples are token-identical and positions line up 1:1.
Stored per doc id: ids int32 [n_target, k] and logits float16 [n_target, k], where position j is the teacher's
prediction FOR target token j.
"""
from __future__ import annotations

from pathlib import Path


def compute(model, tok, docs: list[dict], seq_len: int, k: int = 32, batch: int = 4, log_every: int = 50) -> dict:
    import torch

    from reverify.train.sft import build_example
    out = {}
    exs = [(d["id"], build_example(tok, d, seq_len)) for d in docs]
    exs = [(i, e) for i, e in exs if e]
    exs.sort(key=lambda x: len(x[1]["input_ids"]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bi, b, nb = 0, batch, 0
    while bi < len(exs):
        chunk = exs[bi:bi + b]
        n = max(len(e["input_ids"]) for _, e in chunk)
        ids = torch.full((len(chunk), n), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, (_, e) in enumerate(chunk):  # right padding: positions match the student's collator exactly
            ids[j, :len(e["input_ids"])] = torch.tensor(e["input_ids"])
            att[j, :len(e["input_ids"])] = 1
        try:
            with torch.no_grad():
                logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
        except torch.cuda.OutOfMemoryError:  # long documents at the end of the length-sorted list
            torch.cuda.empty_cache()
            if b == 1:
                raise
            b = max(1, b // 2)
            print(f"[topk] OOM -> batch {b}", flush=True)
            continue
        for j, (doc_id, e) in enumerate(chunk):
            lab = torch.tensor(e["labels"])
            pos = (lab[1:] != -100).nonzero().squeeze(-1)  # logits[t] predicts token t+1
            sel = logits[j, pos].float()
            v, i = sel.topk(k, dim=-1)
            out[doc_id] = {"ids": i.to(torch.int32).cpu(), "logits": v.to(torch.float16).cpu()}
        del logits
        bi += len(chunk)
        if nb % log_every == 0:
            print(f"[topk] {bi}/{len(exs)}", flush=True)
        nb += 1
    return out


def save(table: dict, path: Path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(table, path)


def load(path: Path) -> dict:
    """A single .pt file, or a directory of shard_*.pt files (merged)."""
    import torch
    path = Path(path)
    if path.is_dir():
        table = {}
        for shard in sorted(path.glob("shard_*.pt")):
            table.update(torch.load(shard, weights_only=True))
        return table
    return torch.load(path, weights_only=True)
