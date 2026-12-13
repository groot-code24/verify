"""General-ability checks shared by scripts/general_eval.py (GGUF, CPU) and scripts/v11_check.py (transformers, GPU).

Items come from public *test* splits (ARC-Challenge, GSM8K). Step 1 (results/general_eval) used a seed-0 sample;
the v1.1 check uses different items from the same test sets (`disjoint_from_step1=True`), so its result is not
read off the items that motivated v1.1. Nothing here is ever used as training data: v1.1 trains on *train* splits.
"""
from __future__ import annotations

import random
import re

THINK_OFF = "<think>\n\n</think>\n\n"
STEP1_N = {"arc": 150, "gsm8k": 50}
CHAT_PROMPTS = [  # written for this check; not from any benchmark
    "Explain in three sentences why the sky looks blue.",
    "Write a short, polite email asking my landlord to fix a leaking kitchen tap.",
    "List three healthy breakfast ideas for a busy student, one line each.",
    "If a train leaves at 9:40 and the trip takes 2 hours 35 minutes, when does it arrive? Answer briefly.",
    "Translate into Hindi: 'The meeting has been moved to Friday afternoon.'",
]
GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
ARC_SUFFIX = "\nAnswer with the letter of the correct option only."


def chatml(user: str, think: bool) -> str:
    """Raw prompt identical to Qwen3's chat template (no system message) with thinking on or off."""
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if think else THINK_OFF)


def _indices(size: int, n: int, task: str, disjoint_from_step1: bool) -> list[int]:
    if not disjoint_from_step1:
        return random.Random(0).sample(range(size), n)
    used = set(random.Random(0).sample(range(size), STEP1_N[task]))
    rest = [i for i in range(size) if i not in used]
    return random.Random(1).sample(rest, min(n, len(rest)))


def arc_prompt(r: dict) -> str:
    opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
    return f"{r['question']}\n{opts}"


def load_items(task: str, n: int, disjoint_from_step1: bool = False) -> list[dict]:
    from datasets import load_dataset

    if task == "arc":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        return [{"id": ds[i]["id"], "gold": ds[i]["answerKey"], "prompt": arc_prompt(ds[i]) + ARC_SUFFIX}
                for i in _indices(len(ds), n, task, disjoint_from_step1)]
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [{"id": f"gsm8k-{i}", "gold": gsm8k_gold(ds[i]["answer"]), "prompt": ds[i]["question"] + GSM8K_SUFFIX}
                for i in _indices(len(ds), n, task, disjoint_from_step1)]
    if task == "chat":
        return [{"id": f"chat-{i}", "gold": None, "prompt": p} for i, p in enumerate(CHAT_PROMPTS)]
    raise ValueError(task)


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def num(s: str) -> str | None:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m[-1])
    return str(int(v)) if v == int(v) else str(v)


def gsm8k_pred(text: str) -> tuple[str | None, bool]:
    """(predicted number, finished thinking). Text = everything generated after the prompt's '<think>\\n'."""
    done = "</think>" in text
    ans = text.split("</think>")[-1] if done else ""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", ans)
    return (num(boxed[-1]) if boxed else num(ans)), done


def score(task: str, item: dict, text: str) -> dict:
    if task == "arc":
        t = text.strip()
        m = (re.search(r"answer is\W*([A-E1-5])\b", t, re.I) or re.match(r"\W*([A-E1-5])\b", t)
             or re.search(r"\b([A-E1-5])\b", t))
        pred = m.group(1) if m else None
        return {"pred": pred, "correct": pred == item["gold"]}
    if task == "gsm8k":
        pred, done = gsm8k_pred(text)
        return {"pred": pred, "finished_thinking": done, "correct": pred is not None and pred == num(item["gold"])}
    return {}


# ------------------------------------------------------------------ batched GPU generation (transformers)
SAMPLING = {  # Qwen3's recommended settings for each mode
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
}


def stop_ids(tok) -> list[int]:
    ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    return [i for i in ids if isinstance(i, int) and i >= 0]


def generate_raw(model, tok, prompts: list[str], max_new_tokens: int, sampling: dict | None, seed: int = 0) -> list[dict]:
    """Raw-prompt generation, left-padded batch. Returns per prompt {text, tokens, finished}. `text` keeps <think>
    tags (decoded without skipping special tokens, then cut at the first stop token); `finished` = a stop token came
    before max_new_tokens. sampling=None means greedy."""
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    stops = stop_ids(tok)
    kw = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id, "eos_token_id": stops}
    if sampling:
        torch.manual_seed(seed)
        kw.update(do_sample=True, **sampling)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    res = []
    for row in out[:, enc["input_ids"].shape[1]:].tolist():
        cut = next((k for k, t in enumerate(row) if t in stops), None)
        body = row[:cut] if cut is not None else [t for t in row if t != tok.pad_token_id]
        res.append({"text": tok.decode(body, skip_special_tokens=False), "tokens": len(body) + (cut is not None),
                    "finished": cut is not None})
    return res
