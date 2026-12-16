"""BHIMM-0.6B update acceptance check (D-037): did it get the reasoning back without losing relation extraction?
The candidate (v11 = v1.1, v12 = v1.2, ...) comes from BHIMM_CANDIDATE (scripts/candidate.py); "v11" below stands for it.

Runs on a GPU (Colab) with transformers, all models through the same code:
  general  GSM8K + ARC-Challenge test items NOT used in step 1 (results/general_eval), for
           base = Qwen3-0.6B, d1 = the current BHIMM-0.6B adapter (EXP-D1), v11 = the new adapter
  re       Re-DocRED / challenge / synthetic dev sets for d1 and v11 (reverify.eval.hf_eval, same scorer as always)

Pass rules (fixed in DECISIONS.md D-037 before any v1.1 result exists):
  1. GSM8K accuracy  v11 >= base - 0.05
  2. ARC accuracy    v11 >= base - 0.05
  3. RE selection score (mean B micro F1 on redocred_dev:150 + challenge_dev_v1:all)  v11 >= d1 - 0.01

  python scripts/v11_check.py general --model base= --model d1=PATH --model v11=PATH [--state-repo R]
  python scripts/v11_check.py re --model d1=PATH --model v11=PATH
  python scripts/v11_check.py report
"""
from __future__ import annotations

import argparse
import builtins
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from candidate import KEY, VERSION, verdict_name  # noqa: E402
from reverify.eval.general import SAMPLING, chatml, generate_raw, load_items, score  # noqa: E402

OUT = ROOT / "results" / "v11_check"
N = {"gsm8k": 200, "arc": 200}
MAX_NEW = {"gsm8k": 2400, "arc": 24}
RE_SETS = {"redocred_dev": 150, "challenge_dev_v1": 0, "synthetic_dev": 100}
SELECTION = ["redocred_dev", "challenge_dev_v1"]
TOL = {"gsm8k": 0.05, "arc": 0.05, "re": 0.01}


def run_general(name: str, adapter: str | None, tasks: list[str], batch: int, state_repo: str | None):
    def done_ids(out: Path) -> set:
        return {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    if all(len(done_ids(OUT / f"{name}__{t}.jsonl")) >= N[t] for t in tasks):  # finished in an earlier session
        print(f"[{name}] general check already done: skipped", flush=True)
        return
    import torch
    from reverify.eval.hf_eval import load_model
    model, tok = load_model("Qwen/Qwen3-0.6B", adapter or None)
    OUT.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        out = OUT / f"{name}__{task}.jsonl"
        done = done_ids(out)
        items = [it for it in load_items(task, N[task], disjoint_from_step1=True) if it["id"] not in done]
        if not items:
            continue
        think = task == "gsm8k"
        b, i, t0 = (batch if think else 4 * batch), 0, time.time()
        while i < len(items):
            chunk = items[i:i + b]
            try:
                gens = generate_raw(model, tok, [chatml(it["prompt"], think) for it in chunk], MAX_NEW[task],
                                    SAMPLING[True] if think else None, seed=1000 + len(done) + i)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if b == 1:
                    raise
                b //= 2
                print(f"[{name}/{task}] OOM: batch -> {b}", flush=True)
                continue
            with out.open("a", encoding="utf-8", newline="\n") as f:
                for it, g in zip(chunk, gens):
                    f.write(json.dumps({"id": it["id"], "model": name, "task": task, "gold": it["gold"],
                                        "output": g["text"], "tokens": g["tokens"], **score(task, it, g["text"])},
                                       ensure_ascii=False) + "\n")
            i += len(chunk)
            print(f"[{name}/{task}] {len(done) + i}/{len(done) + len(items)}  {(time.time() - t0) / 60:.1f} min",
                  flush=True)
        push(out, state_repo)
    del model
    torch.cuda.empty_cache()


def run_re(name: str, adapter: str, batch: int, state_repo: str | None):
    tag = f"V11CHECK-{name}"
    paths = [ROOT / "results" / "runs" / f"{tag}__{s}_{n or 'all'}.json" for s, n in RE_SETS.items()]
    if all(p.exists() for p in paths):  # finished in an earlier session (restored from the state repo)
        print(f"[{name}] relation-extraction check already done: skipped", flush=True)
        return
    sets = [f"{s}:{n}" for s, n in RE_SETS.items()]
    subprocess.run([sys.executable, "-m", "reverify.eval.hf_eval", "--base", "Qwen/Qwen3-0.6B", "--adapter", adapter,
                    "--tag", tag, "--sets", *sets, "--batch", str(batch), "--max-new-tokens", "384", "--no-think"],
                   cwd=ROOT, check=True)
    for p in paths:
        push(p, state_repo)


def push(path: Path, repo: str | None):
    if repo and path.exists():
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=str(path), path_in_repo="ws/" + path.relative_to(ROOT).as_posix(),
                            repo_id=repo, commit_message=f"v11 check {path.name}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def re_score(name: str, key: str = "B_verifier") -> dict:
    out = {}
    for s, n in RE_SETS.items():
        p = ROOT / "results" / "runs" / f"V11CHECK-{name}__{s}_{n or 'all'}.json"
        out[s] = json.loads(p.read_text())[key]["micro_f1"] if p.exists() else None
    sel = [out[s] for s in SELECTION]
    out["selection"] = None if None in sel else round(sum(sel) / len(sel), 4)
    return out


def report(quiet: bool = False) -> dict:
    """Score everything finished so far and write verdict.json; prints the table only when quiet is False."""
    print = builtins.print if not quiet else (lambda *a, **k: None)
    acc = {}
    print(f"{'model':6} {'task':6} {'n':>4} {'acc':>6} {'95% CI':>15}  extra")
    for f in sorted(OUT.glob("*.jsonl")):
        name, task = f.stem.split("__")
        if name not in ("base", "d1", KEY):  # other candidates' results stay in the folder but are not part of this check
            continue
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        k, n = sum(bool(r["correct"]) for r in recs), len(recs)
        lo, hi = wilson(k, n)
        acc[(name, task)] = (k / n if n else None, n)
        extra = f"finished thinking {sum(r['finished_thinking'] for r in recs)}/{n}" if task == "gsm8k" else \
            f"no letter {sum(r['pred'] is None for r in recs)}/{n}"
        print(f"{name:6} {task:6} {n:>4} {k / max(n, 1):6.3f} [{lo:.3f}, {hi:.3f}]  {extra}")
    re = {m: re_score(m) for m in ("d1", KEY)}
    for m, r in re.items():
        print(f"{m:6} RE dev B micro F1: " + "  ".join(f"{s}={v}" for s, v in r.items()))
    verdict = {}
    for task in ("gsm8k", "arc"):
        b, v = acc.get(("base", task), (None, 0)), acc.get((KEY, task), (None, 0))
        complete = b[1] == N[task] and v[1] == N[task]
        verdict[task] = None if not complete else v[0] >= b[0] - TOL[task]
    d, v = re["d1"]["selection"], re[KEY]["selection"]
    verdict["re"] = None if d is None or v is None else v >= d - TOL["re"]
    for k, ok in verdict.items():
        print(f"rule {k:6}: " + {True: "PASS", False: "FAIL", None: "not run yet"}[ok])
    final = f"PASS: v{VERSION} can replace BHIMM-0.6B" if all(verdict.values()) else \
        ("FAIL: keep the current BHIMM-0.6B" if False in verdict.values() else "INCOMPLETE")
    print(final)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / verdict_name()).write_text(json.dumps({"candidate": KEY, "version": VERSION, "verdict": verdict,
                                                 "final": final, "re": re,
                                                  "acc": {f"{m}/{t}": a for (m, t), a in acc.items()}}, indent=1))
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["general", "re", "report"])
    ap.add_argument("--model", action="append", default=[], help="name=adapter_dir (empty = base model)")
    ap.add_argument("--tasks", default="gsm8k,arc")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--state-repo", default=None)
    ap.add_argument("--quiet", action="store_true", help="report: write the verdict file without printing the table")
    a = ap.parse_args()
    models = [m.split("=", 1) for m in a.model]
    if a.cmd == "general":
        for name, ad in models:
            run_general(name, ad, a.tasks.split(","), a.batch, a.state_repo)
    elif a.cmd == "re":
        for name, ad in models:
            run_re(name, ad, 16, a.state_repo)
    report(quiet=a.quiet or a.cmd != "report")  # keep verdict.json current; the table is printed once, by "report"


if __name__ == "__main__":
    main()
