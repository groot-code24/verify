"""Self-distilled general data for BHIMM-0.6B v1.1 (D-037).

The base model, Qwen3-0.6B, answers public *training-split* prompts; only clean answers are kept. Training the RE
adapter on these next to the RE data keeps the base model's own reasoning and chat behaviour (step 1 showed the
RE-only adapter lost a lot of GSM8K accuracy). No other model's outputs are used (D-020: never Opus outputs).

Sources (train splits only; the checks in scripts/v11_check.py use test splits):
  gsm8k   openai/gsm8k main/train, thinking on; kept only if the boxed answer equals the gold answer
  alpaca  yahma/alpaca-cleaned prompts (its responses are ignored); thinking off for most, on for some

  python -m reverify.distill.selfgen generate [--state-repo USER/re-verify-state]   # resumable, GPU
  python -m reverify.distill.selfgen build                                          # filter -> data/processed

Raw generations are appended per batch to data/selfgen/raw_<source>.jsonl (and uploaded to the state repo every
few minutes), so an interrupted session continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import zlib
from pathlib import Path

from reverify.eval.general import SAMPLING, generate_raw, gsm8k_gold, gsm8k_pred, num

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "selfgen"
OUT = ROOT / "data" / "processed"
BASE = "Qwen/Qwen3-0.6B"
SEED = 37
PLAN = {  # source: (prompts, share with thinking on, max_new_tokens)
    "gsm8k": (1600, 1.0, 2048),
    "alpaca": (1600, 0.25, 1024),
}
DEV_FRACTION = 0.05


# ------------------------------------------------------------------ prompts
def load_prompts(source: str) -> list[dict]:
    from datasets import load_dataset
    n, think_share, _ = PLAN[source]
    rng = random.Random(f"{SEED}-{source}")
    if source == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        from reverify.eval.general import GSM8K_SUFFIX
        rows = [{"id": f"gsm8k-train-{i}", "prompt": ds[i]["question"] + GSM8K_SUFFIX, "gold": gsm8k_gold(ds[i]["answer"])}
                for i in rng.sample(range(len(ds)), n)]
    elif source == "alpaca":
        ds = load_dataset("yahma/alpaca-cleaned", split="train")
        pool = [i for i in range(len(ds)) if 15 <= len(ds[i]["instruction"]) + len(ds[i]["input"]) <= 1200]
        rows = []
        for i in rng.sample(pool, n):
            r = ds[i]
            p = r["instruction"].strip() + (("\n\n" + r["input"].strip()) if r["input"].strip() else "")
            rows.append({"id": f"alpaca-{i}", "prompt": p, "gold": None})
    else:
        raise ValueError(source)
    for k, r in enumerate(rows):
        r["source"], r["think"] = source, k < round(think_share * len(rows))
    return rows


def chat_prompt(tok, user: str, think: bool) -> str:
    """Exactly the string training uses (reverify.train.sft.build_example for kind == 'chat')."""
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=think)


# ------------------------------------------------------------------ filters
def degenerate(text: str) -> bool:
    """Looping output (the failure step 1 saw in Hindi): highly compressible long text or a line repeated 4+ times."""
    if len(text) > 400 and len(zlib.compress(text.encode())) / len(text.encode()) < 0.2:
        return True
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 10]
    return any(lines.count(l) >= 4 for l in set(lines))


def check(row: dict, gen: dict) -> str | None:
    """None if the answer is kept, else the rejection reason."""
    text = gen["text"]
    if not gen["finished"]:
        return "unfinished"
    if row["think"]:
        if not text.startswith("<think>") or text.count("</think>") != 1:
            return "think_format"
        answer = text.split("</think>", 1)[1].strip()
    else:
        if "<think>" in text or "</think>" in text:
            return "think_format"
        answer = text.strip()
    if len(answer) < 2:
        return "empty"
    if degenerate(text):
        return "degenerate"
    if row["source"] == "gsm8k":
        pred, _ = gsm8k_pred(text)
        if pred is None or pred != num(row["gold"]):
            return "wrong"
    return None


# ------------------------------------------------------------------ state repo sync
class Sync:
    def __init__(self, repo: str | None, every_s: float = 600):
        self.repo, self.every, self.last = repo, every_s, time.time()
        if repo:
            from huggingface_hub import HfApi
            self.api = HfApi()

    def pull(self, path: Path):
        if not self.repo or path.exists():
            return
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            src = hf_hub_download(self.repo, rel(path), force_download=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(Path(src).read_bytes())
            print(f"[selfgen] resumed {rel(path)} from {self.repo}", flush=True)
        except EntryNotFoundError:
            pass

    def push(self, path: Path, force=False):
        if self.repo and path.exists() and (force or time.time() - self.last > self.every):
            self.api.upload_file(path_or_fileobj=str(path), path_in_repo=rel(path), repo_id=self.repo,
                                 commit_message=f"sync {rel(path)}")
            self.last = time.time()


def rel(path: Path) -> str:
    return "ws/" + path.resolve().relative_to(ROOT).as_posix()


# ------------------------------------------------------------------ commands
def generate(state_repo: str | None, batch_think: int, batch_off: int, limit: int | None):
    from reverify.eval.hf_eval import load_model
    import torch
    model, tok = load_model(BASE)
    sync = Sync(state_repo)
    for source, (_, _, max_new) in PLAN.items():
        path = RAW / f"raw_{source}.jsonl"
        sync.pull(path)
        done = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(line)["id"])
                except json.JSONDecodeError:  # torn last line of a killed session
                    pass
        rows = [r for r in load_prompts(source) if r["id"] not in done]
        print(f"[selfgen] {source}: {len(done)} done, {len(rows)} to generate", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        for think in (True, False):
            todo = sorted((r for r in rows if r["think"] == think), key=lambda r: len(r["prompt"]))[:limit]
            b, i, t0, n0 = (batch_think if think else batch_off), 0, time.time(), 0
            while i < len(todo):
                chunk = todo[i:i + b]
                try:
                    gens = generate_raw(model, tok, [chat_prompt(tok, r["prompt"], think) for r in chunk],
                                        max_new if think else min(max_new, 768), SAMPLING[think], seed=SEED + i)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if b == 1:
                        raise
                    b = max(1, b // 2)
                    print(f"[selfgen] OOM: batch -> {b}", flush=True)
                    continue
                with path.open("a", encoding="utf-8", newline="\n") as f:
                    for r, g in zip(chunk, gens):
                        f.write(json.dumps({**r, **g, "reject": check(r, g)}, ensure_ascii=False) + "\n")
                i += len(chunk)
                n0 += len(chunk)
                rate = n0 / (time.time() - t0)
                print(f"[selfgen] {source} think={think}: {i}/{len(todo)}  {rate * 60:.0f}/min  "
                      f"eta {(len(todo) - i) / max(rate, 1e-9) / 60:.0f} min", flush=True)
                sync.push(path)
        sync.push(path, force=True)


def build(seed: int = SEED) -> dict:
    """Kept answers -> data/processed/general_selfgen_{train,dev}.jsonl (rows with kind='chat' for the trainer)."""
    kept, stats = [], {}
    for source in PLAN:
        path = RAW / f"raw_{source}.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}: run `generate` first")
        seen, st = set(), {}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            reason = check(r, r)  # re-checked, so a changed filter applies without re-generating
            st[reason or "kept"] = st.get(reason or "kept", 0) + 1
            if reason is None:
                kept.append({"id": f"selfgen-{r['id']}", "dataset": "general_selfgen", "kind": "chat",
                             "source": source, "think": r["think"], "prompt": r["prompt"], "response": r["text"]})
        stats[source] = st
    if len(kept) < 2:
        raise SystemExit(f"[selfgen] only {len(kept)} answers kept ({stats}): nothing to train on")
    rng = random.Random(seed)
    rng.shuffle(kept)
    n_dev = max(1, round(DEV_FRACTION * len(kept)))
    for name, rows in (("general_selfgen_dev", kept[:n_dev]), ("general_selfgen_train", kept[n_dev:])):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8", newline="\n")
    stats["train"], stats["dev"] = len(kept) - n_dev, n_dev
    stats["think_share_train"] = round(sum(r["think"] for r in kept[n_dev:]) / max(1, len(kept) - n_dev), 3)
    (OUT / "general_selfgen_report.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("[selfgen] build:", json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "build"])
    ap.add_argument("--state-repo", default=None)
    ap.add_argument("--batch-think", type=int, default=24)
    ap.add_argument("--batch-off", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None, help="per source, for smoke tests")
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.state_repo, a.batch_think, a.batch_off, a.limit)
    else:
        build()


if __name__ == "__main__":
    main()
