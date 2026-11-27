"""Preflight: run every GPU code path of the pipeline on a tiny random Qwen3 in ~2-3 minutes, before any real work.

Colab's preinstalled packages change without notice (torch, Python, torchao ...). A broken combination used to
surface only when its stage was reached, possibly many hours in (FAILURES.md F-034). This runs the *real* modules:

  1. reverify.train.sft (subprocess, exactly as the pipeline calls it): LoRA student path, 4-bit QLoRA teacher path
     (GPU only), and logit-KD training on a top-k table
  2. reverify.eval.hf_eval CLI (merged-adapter fp16 eval, greedy) + sampled generation (silver labeling)
  3. reverify.distill.topk.compute (teacher logits for KD)
  4. export: merge -> convert_hf_to_gguf (pinned llama.cpp) -> quantize -> llama_cpp load + generate   [--gguf]

The tiny model uses the real tokenizer and chat template, so data/prompt/label alignment is exercised too.
Exit code 0 = everything needed for stages 1-14 works. A GGUF problem is reported as WARN (it only affects export,
which can be fixed later without losing training progress).

    python -m reverify.preflight [--tokenizer Qwen/Qwen3-0.6B] [--gguf]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RESULTS: list[tuple[str, str, str]] = []


def step(name: str, fatal: bool = True):
    def deco(fn):
        def run(*a, **kw):
            t0 = time.time()
            print(f"[preflight] {name} ...", flush=True)
            try:
                out = fn(*a, **kw)
                RESULTS.append((name, "OK", f"{time.time() - t0:.0f}s"))
                return out
            except Exception as e:  # noqa: BLE001 - report everything
                tb = traceback.format_exc()
                print(tb, flush=True)
                RESULTS.append((name, "FAIL" if fatal else "WARN", f"{type(e).__name__}: {str(e)[:300]}"))
                if fatal:
                    raise
                return None
        return run
    return deco


def sh(cmd: list) -> None:
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-40:])
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(str(c) for c in cmd[:5])} ...\n{tail}")


@step("versions")
def versions() -> bool:
    import platform

    import torch
    mods = {}
    for m in ("transformers", "peft", "accelerate", "datasets", "huggingface_hub", "bitsandbytes", "llama_cpp"):
        try:
            mods[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            mods[m] = f"IMPORT ERROR {type(e).__name__}: {e}"
    try:
        import torchao  # noqa: F401
        mods["torchao"] = getattr(torchao, "__version__", "?") + " (should be uninstalled: F-034)"
    except ImportError:
        mods["torchao"] = "not installed (ok)"
    cuda = torch.cuda.is_available()
    print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "cuda": cuda,
                      "gpu": torch.cuda.get_device_name(0) if cuda else None, **mods}, indent=1), flush=True)
    bad = [m for m, v in mods.items() if str(v).startswith("IMPORT ERROR") and (m != "bitsandbytes" or cuda)]
    if bad:
        raise RuntimeError(f"cannot import {bad}")
    return cuda


@step("tiny Qwen3 model with the real tokenizer")
def tiny_model(tok_name: str, d: Path) -> Path:
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(tok_name)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=2048,
                      tie_word_embeddings=True, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    base = d / "base"
    model.save_pretrained(base, safe_serialization=True)
    tok.save_pretrained(base)
    return base


def train_cfg(base: Path, d: Path, name: str, params_b: float, extra: dict | None = None) -> Path:
    lora = yaml.safe_load(open(ROOT / "configs" / "train_qwen3_06b_lora.yaml", encoding="utf-8"))["lora"]
    cfg = {"experiment_id": f"PREFLIGHT-{name}", "base_model": str(base), "model_params_b": params_b,
           "data_version": "preflight", "seq_len": 1024, "seed": 13,
           "data": {"train": {"synthetic_train": 8, "redocred_train_clean": 4}, "eval": {"synthetic_dev": 4}},
           "lora": lora, "lr": 2e-4, "max_steps": 2, "warmup_steps": 0, "logging_steps": 1, "eval_steps": 2,
           "save_steps": 2, "save_total_limit": 1, "output_dir": str(d / name), "sync_dir": None, "overrides": {},
           **(extra or {})}
    p = d / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8", newline="\n")
    return p


def check_adapter(d: Path, name: str) -> Path:
    from reverify.train.sft import verify_checkpoint
    out = d / name
    assert (out / "final_adapter" / "adapter_config.json").exists(), f"{name}: no final_adapter"
    ck = sorted(out.glob("checkpoint-*"))
    assert ck and verify_checkpoint(ck[-1]), f"{name}: checkpoint missing or failed sha256 verification"
    return out / "final_adapter"


@step("student LoRA training (reverify.train.sft)")
def train_lora(base: Path, d: Path) -> Path:
    sh([PY, "-m", "reverify.train.sft", "--config", train_cfg(base, d, "lora", 0.6), "--resume", "auto"])
    return check_adapter(d, "lora")


@step("teacher 4-bit QLoRA training (bitsandbytes, paged 8-bit AdamW)")
def train_qlora(base: Path, d: Path) -> Path:
    # model_params_b=4.0 makes reverify.hardware choose the same 4-bit path as the real Qwen3-4B teacher
    sh([PY, "-m", "reverify.train.sft", "--config", train_cfg(base, d, "qlora", 4.0), "--resume", "auto"])
    return check_adapter(d, "qlora")


@step("dev evaluation CLI (reverify.eval.hf_eval, merged adapter)")
def dev_eval(base: Path, adapter: Path) -> None:
    tag = "PREFLIGHT"
    try:
        sh([PY, "-m", "reverify.eval.hf_eval", "--base", base, "--adapter", adapter, "--tag", tag,
            "--sets", "synthetic_dev:2", "--batch", 2, "--max-new-tokens", 16, "--no-think"])
        res = json.loads((ROOT / "results" / "runs" / f"{tag}__synthetic_dev_2.json").read_text(encoding="utf-8"))
        assert "B_verifier" in res, "eval result without B_verifier"
    finally:
        for sub, ext in (("runs", "json"), ("raw_outputs", "jsonl")):
            (ROOT / "results" / sub / f"{tag}__synthetic_dev_2.{ext}").unlink(missing_ok=True)


@step("sampled generation + teacher top-k logits (silver labeling, KD)")
def sample_and_topk(base: Path, adapter: Path, d: Path, kd_cfg: Path) -> Path:
    from reverify.distill import topk
    from reverify.eval.hf_eval import build_prompt, generate, load_model
    from reverify.train.sft import load_mix
    model, tok = load_model(str(base), str(adapter))
    docs = load_mix(yaml.safe_load(open(kd_cfg, encoding="utf-8")), "train")
    outs = generate(model, tok, [build_prompt(docs[0]["sents"], True)], max_new_tokens=8,
                    sample={"temperature": 0.7, "top_p": 0.95}, num_return=2)
    assert len(outs) == 1 and len(outs[0]) == 2, "sampled generation returned the wrong shape"
    tok.padding_side = "right"
    table = topk.compute(model, tok, docs, seq_len=1024, k=4, batch=2)
    path = d / "topk"
    topk.save(table, path)
    return path


@step("logit-KD student training (KDTrainer)")
def train_kd(kd_cfg: Path, d: Path) -> None:
    sh([PY, "-m", "reverify.train.sft", "--config", kd_cfg, "--resume", "auto"])
    check_adapter(d, "kd")


@step("GGUF export: merge -> convert (pinned llama.cpp) -> q4_0 -> llama.cpp generate", fatal=False)
def gguf(base: Path, adapter: Path, d: Path) -> None:
    from llama_cpp import Llama

    from reverify import export, pipeline
    lc = pipeline._llama_cpp(None)
    merged = export.merge(str(base), str(adapter), d / "export")
    f16 = export.to_gguf(merged, d / "export", lc)
    q = export.quantize(f16, "q4_0")
    llm = Llama(model_path=str(q), n_ctx=256, n_threads=2, verbose=False)
    out = llm.create_completion("Hello", max_tokens=4, temperature=0.0)
    assert "choices" in out
    del llm
    # the deployed runtime on a real GGUF: a document too long for the context must be read in windows (D-029)
    from reverify.engine import Engine
    eng = Engine(str(q), mode="auto", n_ctx=512, window=3, overlap=1, max_tokens=16, threads=2)
    sents = [f"Company number {i} reported results for the quarter." for i in range(30)]
    o = eng.run(sents)
    assert o["windows"] > 1 and "raw" in o, f"auto runtime did not window a long document: {o.get('windows')}"
    res = eng.extract(" ".join(sents[:3]))
    assert "relations" in res and res["meta"]["sentences"] == 3
    del eng


@step("corpus streaming (Wikipedia + EDGAR via datasets)", fatal=False)
def corpus() -> None:
    from reverify.distill.corpus import collect
    docs, stats = collect(n_wiki=2, n_edgar=2)
    assert stats["wiki"] >= 1 and stats["edgar"] >= 1, f"too few documents streamed: {stats}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--gguf", action="store_true", help="also test the export chain (fetches llama.cpp, ~1 min)")
    ap.add_argument("--no-corpus", action="store_true", help="skip the corpus streaming check (needs network)")
    a = ap.parse_args()
    if not (ROOT / "data" / "processed" / "synthetic_train.jsonl").exists():
        print("[preflight] build the data first: python -m reverify.data.build")
        return 2
    d = Path(tempfile.mkdtemp(prefix="reverify_preflight_"))
    try:
        cuda = versions()
        base = tiny_model(a.tokenizer, d)
        adapter = train_lora(base, d)
        if cuda:
            train_qlora(base, d)
        else:
            RESULTS.append(("teacher 4-bit QLoRA training", "SKIP", "no GPU"))
        dev_eval(base, adapter)
        real_kd = yaml.safe_load(open(ROOT / "configs" / "train_student_distill_kd.yaml", encoding="utf-8"))
        kd_cfg = train_cfg(base, d, "kd", 0.6, {"kd": {"topk_path": str(d / "topk"), "alpha": 0.5, "temperature": 2.0},
                                                "overrides": real_kd["overrides"]})  # same precision as the real run
        sample_and_topk(base, adapter, d, kd_cfg)
        train_kd(kd_cfg, d)
        if a.gguf:
            gguf(base, adapter, d)
        if not a.no_corpus:
            corpus()
        ok = True
    except Exception:  # noqa: BLE001 - already printed by @step
        ok = False
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("\n[preflight] summary")
    for name, status, note in RESULTS:
        print(f"  {status:4}  {name}  ({note})")
    print("[preflight] " + ("PASS: the pipeline's GPU code paths work in this environment" if ok else
                            "FAIL: fix the error above before running the pipeline"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
