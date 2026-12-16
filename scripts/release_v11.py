"""Release a BHIMM-0.6B update (v1.1, v1.2, ... from BHIMM_CANDIDATE, scripts/candidate.py) after its check passed: export, CPU check, model card, upload.

  python scripts/release_v11.py export  --state-repo R          # merge LoRA -> fp16 safetensors + GGUF Q4_K_M, Q8_0
  python scripts/release_v11.py gguf-check --state-repo R       # relation extraction with llama.cpp on the CPU (dev sets)
  python scripts/release_v11.py card --model-repo M --github-url U [--website-url W]   # README.md into the release dir
  python scripts/release_v11.py publish --model-repo M --state-repo R [--private]     # ONE commit to the model repo

Nothing is published unless the candidate's verdict file in results/v11_check says PASS. The model repo is refused if it looks like a
progress repo (ws/, state/, private/ or a challenge_v1 file), so the private state can never be uploaded by mistake.
Every number in the card is read from result files written by scripts/v11_check.py and the gguf-check step.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from candidate import C, KEY, VERSION, gguf_prefix, release_dir, verdict_name  # noqa: E402

BASE = "Qwen/Qwen3-0.6B"
EXP = C["exp"]
NAME = "BHIMM-0.6B"
REL = release_dir(ROOT)
STAGE = REL / "upload"            # exactly what is uploaded
QUANTS = ["q4_k_m", "q8_0"]
GGUF_SETS = {"challenge_dev_v1": 0, "synthetic_dev": 100}   # the export check sets of the main pipeline
RUNTIME = {"mode": "auto", "n_ctx": 2048, "window": 8, "overlap": 2}  # the deployed runtime (D-029), as the website
KEEP_FRAC = 0.98
STATE_MARKERS = ("ws/", "state/", "private/")
CHECK = ROOT / "results" / "v11_check"


def sh(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def verdict() -> dict:
    p = CHECK / verdict_name()
    v = json.loads(p.read_text()) if p.exists() else {}
    return v if v.get("candidate", "v11") == KEY else {}


def passed() -> bool:
    return str(verdict().get("final", "")).startswith("PASS")


def adapter(state_repo: str | None) -> Path:
    local = ROOT / C["ckpt"] / "best_adapter"
    if (local / "adapter_model.safetensors").exists():
        return local
    if not state_repo:
        raise SystemExit(f"v{VERSION} adapter not found locally and no --state-repo given")
    from huggingface_hub import snapshot_download
    snapshot_download(state_repo, allow_patterns=[f"{EXP}/best_adapter/*"], local_dir=str(ROOT / "_hub"))
    p = ROOT / "_hub" / EXP / "best_adapter"
    if not (p / "adapter_model.safetensors").exists():
        raise SystemExit(f"{EXP}/best_adapter is not in {state_repo}: finish training first")
    return p


def ggufs() -> dict[str, Path]:
    return {q: REL / f"reverify-{q}.gguf" for q in QUANTS}


def published(q: str) -> str:
    return f"{NAME}-{q.upper()}.gguf"


# ------------------------------------------------------------------ export
def ensure_llama_cpp() -> Path:
    """llama.cpp checkout for convert_hf_to_gguf.py at the commit of the installed runtime (F-031)."""
    from reverify.export import LLAMA_CPP_COMMIT
    d = ROOT / "tools" / "llama.cpp"
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
        if (d / ".git").exists() else ""
    if head != LLAMA_CPP_COMMIT:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        sh(["git", "init", "-q", d])
        sh(["git", "-C", d, "fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP_COMMIT])
        sh(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"])
    sh([sys.executable, "-m", "pip", "install", "-q", d / "gguf-py"])
    return d


def export(state_repo: str | None):
    if (REL / "PACKAGE.json").exists() and all(p.exists() for p in ggufs().values()):
        print("[export] already done:", REL)
        return
    ad = adapter(state_repo)
    sh([sys.executable, "-m", "reverify.export", "--base", BASE, "--adapter", ad, "--out", REL, "--quants", *QUANTS,
        "--llama-cpp-dir", ensure_llama_cpp()])
    (REL / "reverify-f16.gguf").unlink(missing_ok=True)  # 1.2 GB intermediate, not published
    shutil.copytree(ad, REL / "adapter", dirs_exist_ok=True)


# ------------------------------------------------------------------ CPU check of the GGUF files
def gguf_run_id(q: str, s: str, n) -> str:
    return f"{gguf_prefix()}-{q}__{s}_{n or 'all'}"


def gguf_check(state_repo: str | None, threads: int):
    import os
    threads = threads or os.cpu_count() or 2
    for q, path in ggufs().items():
        if not path.exists():
            raise SystemExit(f"{path} missing: run `export` first")
        for s, n in GGUF_SETS.items():
            rid = gguf_run_id(q, s, n)
            out = ROOT / "results" / "runs" / f"{rid}.json"
            if not out.exists() and state_repo:
                _pull(state_repo, out)
            if not out.exists():
                sh([sys.executable, "-m", "reverify.inference.llamacpp_runner", "--model", path, "--data", s,
                    "--limit", n, "--run-id", rid, "--short-prompt", "--no-grammar", "--no-think",
                    "--threads", threads, "--mode", RUNTIME["mode"], "--n-ctx", RUNTIME["n_ctx"],
                    "--window", RUNTIME["window"], "--overlap", RUNTIME["overlap"]])
                _push(state_repo, out)
    rows = gguf_rows()
    for r in rows:
        print(f"[gguf-check] {r['quant']}: {r['mb']} MB  F1 {r['f1']:.3f} vs transformers {r['ref']:.3f}  "
              f"-> {'keeps quality' if r['keeps'] else 'BELOW 98% of the transformers score'}  "
              f"latency {r['latency_s']} s/doc", flush=True)
    chat_smoke(ggufs()["q4_k_m"], threads)


def _run(rid: str) -> dict | None:
    p = ROOT / "results" / "runs" / f"{rid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def gguf_rows() -> list[dict]:
    rows = []
    for q, path in ggufs().items():
        f1s, refs, lat = [], [], []
        for s, n in GGUF_SETS.items():
            r, ref = _run(gguf_run_id(q, s, n)), _run(f"V11CHECK-{KEY}__{s}_{n or 'all'}")
            if r is None or ref is None:
                raise SystemExit(f"missing run for {q}/{s}: run v11_check.py re and gguf-check first")
            f1s.append(r["B_verifier"]["micro_f1"])
            refs.append(ref["B_verifier"]["micro_f1"])
            lat.append(r["efficiency"]["mean_latency_s"])
        f1, ref = sum(f1s) / len(f1s), sum(refs) / len(refs)
        rows.append({"quant": q, "file": published(q), "mb": round(path.stat().st_size / 1e6, 1) if path.exists() else None,
                     "f1": round(f1, 4), "ref": round(ref, 4), "keeps": f1 >= KEEP_FRAC * ref,
                     "latency_s": round(sum(lat) / len(lat), 2)})
    return rows


def chat_smoke(path: Path, threads: int):
    """Two general prompts through llama.cpp (printed, not published), plus whether the GGUF carries the chat
    template that Ollama / LM Studio need."""
    from llama_cpp import Llama

    from reverify.eval.general import chatml
    llm = Llama(model_path=str(path), n_ctx=2048, n_threads=threads, verbose=False, seed=0)
    has_tpl = "tokenizer.chat_template" in (llm.metadata or {})
    print(f"[chat-smoke] chat template embedded in the GGUF: {'yes' if has_tpl else 'NO'}", flush=True)
    for q in ("In one sentence, what is photosynthesis?", "What is 17 * 23? Answer with the number only."):
        r = llm.create_completion(chatml(q, think=False), max_tokens=200, temperature=0.7, top_p=0.8, top_k=20,
                                  stop=["<|im_end|>"])
        print(f"[chat-smoke] Q: {q}\n             A: {r['choices'][0]['text'].strip()[:400]}", flush=True)
    del llm
    if not has_tpl:
        raise SystemExit("GGUF has no chat template: do not publish")


def _push(repo, path: Path):
    if repo and path.exists():
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=str(path), path_in_repo="ws/" + path.relative_to(ROOT).as_posix(),
                            repo_id=repo, commit_message=f"{KEY} release {path.name}")


def _pull(repo, path: Path):
    from huggingface_hub import hf_hub_download
    try:
        src = hf_hub_download(repo, "ws/" + path.relative_to(ROOT).as_posix(), force_download=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, path)
    except Exception:  # not there yet
        pass


# ------------------------------------------------------------------ model card
def arch_facts(merged: Path) -> dict:
    cfg = json.loads((merged / "config.json").read_text())
    total = emb = 0
    from safetensors import safe_open
    for f in sorted(merged.glob("*.safetensors")):
        with safe_open(str(f), "pt") as st:
            for k in st.keys():
                n = 1
                for d in st.get_slice(k).get_shape():
                    n *= d
                total += n
                if "embed_tokens" in k or "lm_head" in k:
                    emb += n
    return {"params": total, "non_embedding": total - emb, "layers": cfg["num_hidden_layers"],
            "q_heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
            "hidden": cfg["hidden_size"], "vocab": cfg["vocab_size"], "context": cfg["max_position_embeddings"],
            "tied": cfg.get("tie_word_embeddings", False)}


def _acc_rows(acc: dict) -> str:
    def cell(m, t):
        a = acc.get(f"{m}/{t}")
        return f"{a[0] * 100:.1f}" if a and a[0] is not None else "–"
    n = {t: next((a[1] for k, a in acc.items() if k.endswith("/" + t)), "–") for t in ("gsm8k", "arc")}
    return (f"| Benchmark (thinking mode) | Qwen3-0.6B | BHIMM-0.6B v1.0 | **BHIMM-0.6B v{VERSION}** |\n|---|---|---|---|\n"
            f"| GSM8K, maths word problems (thinking on, n={n['gsm8k']}) | {cell('base', 'gsm8k')} | {cell('d1', 'gsm8k')} | "
            f"**{cell(KEY, 'gsm8k')}** |\n"
            f"| ARC-Challenge, science multiple choice (thinking off, n={n['arc']}) | {cell('base', 'arc')} | "
            f"{cell('d1', 'arc')} | **{cell(KEY, 'arc')}** |")


def _re_rows(re: dict) -> str:
    names = {"redocred_dev": "Re-DocRED dev", "challenge_dev_v1": "Challenge dev (hand-written)",
             "synthetic_dev": "Synthetic dev"}
    sets = {"redocred_dev": 150, "challenge_dev_v1": 0, "synthetic_dev": 100}
    rows = []
    for s, label in names.items():
        r = _run(f"V11CHECK-{KEY}__{s}_{sets[s] or 'all'}")
        n = f" (n={r['meta']['n_docs']})" if r and "meta" in r else ""
        rows.append(f"| {label}{n} | {re['d1'].get(s) or 0:.3f} | **{re[KEY].get(s) or 0:.3f}** |")
    return f"| Relation extraction, micro F1 (with verifier) | BHIMM-0.6B v1.0 | **BHIMM-0.6B v{VERSION}** |\n|---|---|---|\n" + \
        "\n".join(rows)


def _cpu_note() -> str:
    r = _run(gguf_run_id("q4_k_m", "synthetic_dev", 100))
    m = (r or {}).get("meta", {})
    return f"{m['threads']} threads on {m.get('cpu') or 'the Colab CPU'}" if m.get("threads") else "the Colab CPU"


def card(model_repo: str, github_url: str, website_url: str | None) -> str:
    from reverify.ontology import load_ontology
    onto = load_ontology()
    v = verdict()
    acc, re = v.get("acc", {}), {"d1": {}, KEY: {}, **v.get("re", {})}
    facts = arch_facts(REL / "merged")
    rows = gguf_rows()
    sg = json.loads((ROOT / "data" / "processed" / "general_selfgen_report.json").read_text()) \
        if (ROOT / "data" / "processed" / "general_selfgen_report.json").exists() else {}
    general_n = (sg.get("train", 0) + sg.get("dev", 0)) or None
    gsm_kept = (sg.get("gsm8k") or {}).get("kept")
    alp_kept = (sg.get("alpaca") or {}).get("kept")
    import yaml
    tcfg = yaml.safe_load((ROOT / C["config"]).read_text())
    n_cfg = tcfg["data"]["train"].get("general_selfgen_train", "all")
    general_used = sg.get("train") if n_cfg == "all" else min(int(n_cfg), sg.get("train") or int(n_cfg))
    pool_note = "" if n_cfg == "all" or not general_n else f", a random sample of {general_n:,} kept answers"
    q4 = next(r for r in rows if r["quant"] == "q4_k_m")
    primary = q4 if q4["keeps"] else next(r for r in rows if r["quant"] == "q8_0")
    gguf_table = "| File | Size | Relation-extraction F1, llama.cpp CPU* | Same model with transformers | Mean CPU time per document |\n" \
                 "|---|---|---|---|---|\n" + "\n".join(
                     f"| [`{r['file']}`](https://huggingface.co/{model_repo}/blob/main/{r['file']}) | {r['mb']} MB | "
                     f"{r['f1']:.3f} | {r['ref']:.3f} | {r['latency_s']} s |" for r in rows)
    site = f" · [Try it in your browser]({website_url})" if website_url else ""
    p = facts["params"] / 1e9
    date = time.strftime("%Y-%m-%d")
    return f"""---
license: apache-2.0
license_link: https://huggingface.co/{model_repo}/blob/main/LICENSE
language:
- en
base_model: {BASE}
pipeline_tag: text-generation
library_name: transformers
tags:
- bhimm
- qwen3
- relation-extraction
- information-extraction
- reasoning
- gguf
- llama-cpp
- cpu
- lora
datasets:
- tonytan48/Re-DocRED
- openai/gsm8k
- yahma/alpaca-cleaned
---

# {NAME}

<p align="left">
<a href="{github_url}">GitHub</a> · <a href="https://huggingface.co/{model_repo}/tree/main">Files</a> ·
<a href="https://huggingface.co/{model_repo}/blob/main/{primary['file']}">GGUF ({primary['quant'].upper()})</a>{site}
</p>

## Highlights

**BHIMM** is an open-source model family built in India. **{NAME}** (version {VERSION}) is a {p:.1f}B-parameter
language model fine-tuned from [Qwen3-0.6B](https://huggingface.co/{BASE}). It combines:

- **General chat with a thinking mode.** Like Qwen3-0.6B, it can reason step by step before answering (thinking on)
  or answer directly (thinking off). Version {VERSION} is trained to keep the base model's reasoning; the measured effect is
  in *Evaluation*.
- **Evidence-grounded relation extraction.** Given English text, it lists only the relations the text **explicitly**
  states, from a fixed set of {len(onto.names)} relation types, each with the sentence that supports it. A
  deterministic verifier drops anything the text doesn't support.
- **Runs on a CPU.** The {primary['quant'].upper()} GGUF file is {primary['mb']} MB and runs with llama.cpp, Ollama or
  LM Studio on an ordinary laptop, offline.
- **Fully open.** Apache-2.0 weights, the LoRA adapter, GGUF files, training code, configs and evaluation scripts.

## Model overview

| | |
|---|---|
| Type | Causal language model (decoder-only transformer) |
| Base model | [{BASE}](https://huggingface.co/{BASE}) (pretrained and post-trained by the Qwen team) |
| BHIMM training | LoRA fine-tune (r={tcfg['lora']['r']}, alpha={tcfg['lora']['alpha']}, all linear layers), merged into the weights |
| Parameters | {p:.2f}B total, {facts['non_embedding'] / 1e9:.2f}B without embeddings |
| Layers | {facts['layers']} |
| Attention heads (GQA) | {facts['q_heads']} for queries, {facts['kv_heads']} for keys/values |
| Hidden size | {facts['hidden']} |
| Vocabulary | {facts['vocab']:,} tokens |
| Context length | {facts['context']:,} tokens (base model); BHIMM training examples were at most {tcfg['seq_len']:,} tokens |
| Languages | English (relation extraction); general chat inherits the base model's languages, best in English |
| Release | version {VERSION}, {date} |

## Quickstart

### transformers

Requires `transformers>=4.51` (for the Qwen3 architecture).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "{model_repo}"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

messages = [{{"role": "user", "content": "A shop sells pens at 3 for $4. How much do 12 pens cost?"}}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True)  # False = answer directly, without thinking
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=2048, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
ids = out[0][len(inputs.input_ids[0]):].tolist()

try:  # split the thinking part from the answer: 151668 is </think>
    end = len(ids) - ids[::-1].index(151668)
except ValueError:
    end = 0
print("thinking:", tokenizer.decode(ids[:end], skip_special_tokens=True).strip())
print("answer:", tokenizer.decode(ids[end:], skip_special_tokens=True).strip())
```

### llama.cpp, Ollama, LM Studio (CPU)

```bash
# llama.cpp
llama-cli -hf {model_repo}:{primary['quant'].upper()}
# Ollama
ollama run hf.co/{model_repo}:{primary['quant'].upper()}
```
In LM Studio, search for `{model_repo}` and pick `{primary['file']}`.

### Relation extraction

Use the `reverify` package, so the prompt, the decoding settings and the verifier match training exactly:

```bash
pip install "re-verify[infer] @ git+{github_url}" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
re-verify extract --repo {model_repo} --file-name {primary['file']} \\
    --text "Ingvar Kamprad founded IKEA in 1943. Atlassian developed Jira."
```
```python
from reverify.engine import Engine
eng = Engine.from_hub("{model_repo}", "{primary['file']}", mode="{RUNTIME['mode']}", n_ctx={RUNTIME['n_ctx']},
                      window={RUNTIME['window']}, overlap={RUNTIME['overlap']})
print(eng.extract("Ingvar Kamprad founded IKEA in 1943. Atlassian developed Jira."))
```
Output: a JSON list of `{{subject, relation, object, evidence}}` items. Relation types (ontology v{onto.version}):
{", ".join(f"`{n}`" for n in onto.names)}.

## Best practices

- **Thinking on** (reasoning, maths): temperature 0.6, top_p 0.95, top_k 20. Don't use greedy decoding in this mode;
  it can repeat itself.
- **Thinking off** (quick answers, chat): temperature 0.7, top_p 0.8, top_k 20.
- **Relation extraction:** thinking off, greedy decoding, the `reverify` prompt. Keep the verifier on.
- Leave enough room for the answer: up to 2,048 new tokens with thinking on.

## Evaluation

All numbers were measured by the scripts in the GitHub repository; per-item outputs are in `eval/`.

**General ability** (transformers, fp16, on a GPU; the same code for all three models). Items are random samples of
the public **test** splits that were not used while building version {VERSION}; BHIMM was trained on GSM8K's *train* split
only. Accuracy in %; with 200 items the 95% interval is about ±6–7 points.

{_acc_rows(acc)}

**Relation extraction** (dev sets, transformers, greedy, thinking off). These dev sets were used to choose models,
so they are not an independent test; no frozen test result is reported for version {VERSION}.

{_re_rows(re)}

**GGUF files on a CPU** (llama.cpp, the relation-extraction runtime above):

{gguf_table}

*Mean micro F1 on challenge dev and synthetic dev; used to check that quantization keeps at least
{KEEP_FRAC:.0%} of the transformers score. CPU times: {_cpu_note()}.

## Training

- **Relation extraction:** [Re-DocRED](https://huggingface.co/datasets/tonytan48/Re-DocRED) train (MIT), mapped to the
  ontology; about 3,000 template-generated documents with correct-by-construction labels (including hard negatives:
  speculation, negation, failed deals); and Wikipedia and SEC EDGAR documents labelled by a fine-tuned Qwen3-4B
  teacher with self-consistency voting. The unlabelled corpus is not redistributed.
- **Keeping general ability (new in {VERSION}):** {general_used or 'a few thousand'} training answers written by Qwen3-0.6B
  itself{pool_note} ({gsm_kept or '–'} for GSM8K *train* problems in thinking mode, kept only when the final answer was correct;
  {alp_kept or '–'} for [Alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) prompts, CC BY 4.0,
  whose original responses were not used). Unfinished, badly formatted and looping answers were removed. No outputs
  of any proprietary model were used.
- **Recipe:** LoRA r={tcfg['lora']['r']}, alpha {tcfg['lora']['alpha']}, dropout {tcfg['lora']['dropout']}, learning rate
  {tcfg['lr']}, {tcfg['epochs']} epochs, effective batch 16, sequences up to {tcfg['seq_len']} tokens, loss on the
  answer tokens only; best checkpoint by validation loss. One NVIDIA T4 GPU (Google Colab).
- Configs, data hashes and decision log: {github_url} (`{C['config']}`, `DECISIONS.md` D-037, {C['decision']}).

## Limitations

- **Small model.** At 0.6B parameters it knows far less than large models, makes factual and arithmetic mistakes and
  can state wrong things confidently. Check anything important.
- **Languages.** Relation extraction is English only. Other languages, including Hindi, are weak and can produce
  repetitive text.
- **Relation extraction.** Trained mostly on Wikipedia-style and template text, so expect lower accuracy elsewhere.
  `ACQUIRED`, `INVESTED_IN` and `PARTNERED_WITH` were learned from templates only. `EMPLOYEE_OF` / `EXECUTIVE_OF` mean
  "is or was". It extracts what a text says, not whether that is true.
- **Not for** medical, legal, financial or other high-stakes decisions without human review.

## License

Apache-2.0, the same as the base model [Qwen3-0.6B](https://huggingface.co/{BASE}). Training data licences: Re-DocRED
(MIT), GSM8K (MIT), Alpaca-cleaned prompts (CC BY 4.0), Wikipedia text used for labelling (CC BY-SA 4.0).

## Citation

```bibtex
@software{{bhimm_2026,
  title  = {{BHIMM: an open-source model family built in India}},
  author = {{BHIMM contributors}},
  year   = {{2026}},
  url    = {{{github_url}}}
}}

@misc{{qwen3technicalreport,
  title         = {{Qwen3 Technical Report}},
  author        = {{Qwen Team}},
  year          = {{2025}},
  eprint        = {{2505.09388}},
  archivePrefix = {{arXiv}},
  primaryClass  = {{cs.CL}},
  url           = {{https://arxiv.org/abs/2505.09388}}
}}
```

## Contact

Open an issue at {github_url}/issues or start a discussion in the *Community* tab.
"""


def stage(model_repo: str, github_url: str, website_url: str | None):
    """Everything that will be uploaded, in one folder (read it before publishing)."""
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    merged = REL / "merged"
    for f in merged.iterdir():
        if f.suffix in (".json", ".safetensors", ".txt", ".jinja"):
            shutil.copy(f, STAGE / f.name)
    for q, path in ggufs().items():
        shutil.copy(path, STAGE / published(q))
    shutil.copytree(REL / "adapter", STAGE / "adapter")
    (STAGE / "eval").mkdir()
    for rid in [f"V11CHECK-{m}__{s}_{n or 'all'}" for m in ("d1", KEY) for s, n in
                {"redocred_dev": 150, "challenge_dev_v1": 0, "synthetic_dev": 100}.items()] + \
               [gguf_run_id(q, s, n) for q in QUANTS for s, n in GGUF_SETS.items()]:
        p = ROOT / "results" / "runs" / f"{rid}.json"
        if p.exists():
            shutil.copy(p, STAGE / "eval" / p.name)
    for p in [p for p in sorted(CHECK.glob("*.jsonl")) if p.stem.split("__")[0] in ("base", "d1", KEY)] + \
            [CHECK / verdict_name()]:
        if p.exists():
            shutil.copy(p, STAGE / "eval" / p.name)
    shutil.copy(ROOT / "LICENSE", STAGE / "LICENSE")
    (STAGE / "README.md").write_text(card(model_repo, github_url, website_url), encoding="utf-8", newline="\n")
    assert not any("challenge_v1." in p.name and "dev" not in p.name for p in STAGE.rglob("*")), "private test file staged"
    mb = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file()) / 1e6
    print(f"[card] staged {sum(1 for p in STAGE.rglob('*') if p.is_file())} files, {mb:.0f} MB in {STAGE}")


PROGRESS_NAME = "bhimm-0.6b-progress"  # private repo that holds training progress; the model itself is BHIMM-0.6B


def progress_repo_for(model_repo: str) -> str:
    return f"{model_repo.split('/')[0]}/{PROGRESS_NAME}"


def real_id(api, repo: str | None) -> str | None:
    """The repo's current id (Hugging Face follows old names after a rename), or None if it does not exist."""
    if not repo:
        return None
    try:
        return api.model_info(repo).id
    except Exception:
        return None


def is_progress(files) -> list[str]:
    return [f for f in files if f.startswith(STATE_MARKERS) or "challenge_v1.jsonl" in f]


def move_progress(api, model_repo: str, progress_repo: str, workdir: Path):
    """Copy every file of model_repo into the PRIVATE progress_repo, check the copy, then empty model_repo and drop
    its history (so the private test set is no longer downloadable from it). Safe to run again after an interruption."""
    from huggingface_hub import CommitOperationDelete, snapshot_download
    if real_id(api, progress_repo) not in (None, progress_repo):
        raise SystemExit(f"{progress_repo} is an old name of another repo: set a different progress repo name")
    src = {s.rfilename: s.size for s in api.model_info(model_repo, files_metadata=True).siblings
           if s.rfilename != ".gitattributes"}
    if not is_progress(src):
        return
    api.create_repo(progress_repo, repo_type="model", private=True, exist_ok=True)
    api.update_repo_settings(progress_repo, private=True)
    if not api.model_info(progress_repo).private:
        raise SystemExit(f"{progress_repo} is not private: nothing moved")

    def missing():
        have = {s.rfilename: s.size for s in api.model_info(progress_repo, files_metadata=True).siblings}
        return [f for f, n in src.items() if have.get(f) != n]

    todo = missing()
    if todo:
        print(f"[move] copying {len(todo)} progress files {model_repo} -> {progress_repo} (private)", flush=True)
        snapshot_download(model_repo, allow_patterns=todo, local_dir=str(workdir))
        api.upload_folder(folder_path=str(workdir), repo_id=progress_repo, allow_patterns=todo,
                          commit_message=f"move progress files from {model_repo}")
        todo = missing()
        if todo:
            raise SystemExit(f"[move] copy incomplete ({len(todo)} files, e.g. {todo[0]}): nothing deleted, run again")
    print(f"[move] copy checked ({len(src)} files). Emptying {model_repo} and dropping its history", flush=True)
    api.create_commit(model_repo, operations=[CommitOperationDelete(path_in_repo=f) for f in src],
                      commit_message=MOVE_MSG)
    drop_old_history(api, model_repo)
    shutil.rmtree(workdir, ignore_errors=True)


MOVE_MSG = "move progress files to a private repo"


def drop_old_history(api, model_repo: str):
    """Squash the history if it still has the commits from before the move (also after an interrupted run)."""
    if any(c.title == MOVE_MSG for c in api.list_repo_commits(model_repo)):
        api.super_squash_history(model_repo, commit_message=f"{NAME}")
        print(f"[move] old history of {model_repo} dropped", flush=True)


def safe_target(api, model_repo: str, state_repo: str | None):
    model_id = real_id(api, model_repo)
    if state_repo and (model_repo.lower() == state_repo.lower()
                       or (model_id is not None and model_id == real_id(api, state_repo))):
        raise SystemExit("MODEL_REPO is the progress repo: choose a different name")
    try:
        files = api.list_repo_files(model_repo)
    except Exception:
        return  # does not exist yet: created clean
    bad = is_progress(files)
    if bad:
        raise SystemExit(f"{model_repo} still holds PROGRESS files ({len(bad)} files such as {bad[0]}): nothing published")


def publish(model_repo: str, state_repo: str | None, private: bool, force: bool):
    if not passed() and not force:
        raise SystemExit(f"the v{VERSION} check did not PASS: nothing published")
    if not (STAGE / "README.md").exists():
        raise SystemExit("run `card` first")
    from huggingface_hub import HfApi
    api = HfApi()
    model_id = real_id(api, model_repo)
    if model_id and model_id.lower() != model_repo.lower():
        raise SystemExit(f"{model_repo} is an old name of {model_id}: set MODEL_REPO to a name that is not taken")
    if model_id and is_progress(api.list_repo_files(model_repo)):
        progress = progress_repo_for(model_repo)
        move_progress(api, model_repo, progress, REL / "_move")
        state_repo = progress
    if model_id:
        drop_old_history(api, model_repo)
    safe_target(api, model_repo, state_repo)
    api.create_repo(model_repo, repo_type="model", private=private, exist_ok=True)
    try:
        api.update_repo_settings(model_repo, private=private)
    except Exception as e:  # older huggingface_hub
        print("[publish] could not set visibility:", type(e).__name__, flush=True)
    api.upload_folder(folder_path=str(STAGE), repo_id=model_repo, commit_message=f"{NAME} v{VERSION}",
                      delete_patterns=["*.gguf", "eval/*", "adapter/*", "*.safetensors"])
    print(f"[publish] https://huggingface.co/{model_repo} ({'private' if private else 'public'})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "gguf-check", "card", "publish"])
    ap.add_argument("--state-repo", default=None)
    ap.add_argument("--model-repo", default=None)
    ap.add_argument("--github-url", default="https://github.com/groot-code24/verify")
    ap.add_argument("--website-url", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--force", action="store_true", help="publish even if the check did not pass (not recommended)")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.state_repo)
    elif a.cmd == "gguf-check":
        gguf_check(a.state_repo, a.threads)
    elif a.cmd == "card":
        stage(a.model_repo, a.github_url, a.website_url)
    else:
        publish(a.model_repo, a.state_repo, a.private, a.force)


if __name__ == "__main__":
    main()
