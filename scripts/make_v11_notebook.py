"""Build notebooks/BHIMM_v1_1_Colab.ipynb: BHIMM-0.6B v1.1 (D-037) on one free Colab T4, resumable across sessions:
self-generated general data -> training -> acceptance check -> GGUF export -> model card + publish (only on PASS).

Same embedded-code approach as the main notebook (scripts/make_colab_notebook.py). Regenerate after code changes:

    python scripts/make_v11_notebook.py

Cell sources use @NAME@ placeholders (filled in by fill()) instead of f-strings, so code braces need no escaping.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_colab_notebook as m  # noqa: E402

D1 = "EXP-D1-qwen3-06b-seqkd"
V11 = "EXP-V11-qwen3-06b-mix"
OUT = m.ROOT / "notebooks" / "BHIMM_v1_1_Colab.ipynb"
CODE_CELL = 3  # index of the cell that holds the embedded code (scripts/check_colab_notebook.py reads it)

# Written to /content by cell 2 and exec'd at the top of every later cell, so the notebook still works after Colab
# restarts the Python session (F-035). It holds settings only; the token is read again from Colab Secrets.
ENV = '''# restores settings after a Colab session restart (written by cell 2; contains no token)
import os, subprocess, shutil, sys, json
from google.colab import userdata
from huggingface_hub import HfApi
globals().update(json.load(open("/content/bhimm_v11_settings.json")))
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if os.path.isdir("/content/re-verify"):
    os.chdir("/content/re-verify")

def check(cmd, what):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    print(r.stdout[-4000:])
    assert r.returncode == 0, what + " FAILED:\\n" + r.stderr[-3000:]

def run(cmd):
    cmd = [str(c) for c in cmd]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    assert r.returncode == 0, "this step failed - read the output above, then Run all again (finished work is kept)"

def check_passed():
    p = "results/v11_check/verdict.json"
    return os.path.exists(p) and json.load(open(p))["final"].startswith("PASS")
'''

RESTORE = 'exec(open("/content/bhimm_v11_env.py").read())'

INTRO = """# BHIMM-0.6B v1.1 — train, check and publish

**What this does:** trains BHIMM-0.6B v1.1 so it keeps Qwen3-0.6B's reasoning *and* does relation extraction, checks
it against fixed pass rules, and — only if every rule passes — publishes it to `<your user>/BHIMM-0.6B` on Hugging
Face with full model weights, GGUF files for CPUs, the LoRA adapter and a model card (DECISIONS.md D-037).

**How to use:** *Runtime → Change runtime type → **T4 GPU*** → ***Runtime → Run all***. Keep the tab open.
Everything is saved to your private progress repo, so after a disconnect or the daily GPU limit just open the notebook
again and *Run all* (any Google account with the same `HF_TOKEN` secret). Finished steps are skipped. Run one session
at a time. If Colab offers *Restart session* after the installs, click Cancel (restarting is also fine).

| Step | What | Time (estimate, T4) |
|---|---|---|
| A | Qwen3-0.6B answers 1,600 GSM8K *train* problems (thinking on) and 1,600 Alpaca prompts; wrong, unfinished or looping answers are dropped | 2–4 h |
| B | Train the v1.1 adapter: the current BHIMM recipe + the kept general answers | 2–4 h |
| C | Check: GSM8K + ARC on test items not used before (Qwen3-0.6B, current BHIMM, v1.1); relation extraction on dev sets (current BHIMM, v1.1) | ~1.5 h |
| D | Export to GGUF (Q4_K_M, Q8_0) and check them on the CPU with llama.cpp | ~1 h |
| E | Publish to Hugging Face with the model card (only if C passed) | ~10 min |

**Pass rules (fixed before any result):** GSM8K and ARC within 5 points of Qwen3-0.6B, and relation-extraction dev
score within 1 point of the current BHIMM-0.6B. If a rule fails, nothing is published and the current model stays.

**Model name:** the model is published as **`<your HF user>/BHIMM-0.6B`**. Nothing needs renaming.
If your training progress files (`ws/`, `EXP-…` folders) are still inside `BHIMM-0.6B`, step E first copies them to a
separate **private** repo `<your HF user>/bhimm-0.6b-progress` and checks the copy. Then it empties `BHIMM-0.6B`, deleting
its old history so the private test set can no longer be downloaded from it, and uploads the model. If the check in
step C fails, nothing is moved or published.

**Before the first run (once):** 🔑 *Secrets* panel → `HF_TOKEN` = a Hugging Face **write** token, *Notebook access*
on. Never paste it here.

Embedded code: @NFILES@ files, sha256 `@SHA16@…`."""

SETTINGS = """# 1. SETTINGS (defaults are fine)
HF_USER     = ""     # "" = read from your HF_TOKEN secret
MODEL_REPO  = ""     # "" = <HF_USER>/BHIMM-0.6B   (the model name)
STATE_REPO  = ""     # "" = found automatically: <HF_USER>/bhimm-0.6b-progress, or BHIMM-0.6B itself until step E moves it
PUBLISH     = True   # step E: publish v1.1 if the check passes
MAKE_PUBLIC = True   # True = anyone can download it (needed for the website); False = private
GITHUB_URL  = "https://github.com/groot-code24/verify"
WEBSITE_URL = ""     # optional link for the model card, e.g. "https://groot-code24.github.io/verify/" once it is live"""

SECRETS = """# 2. secrets, progress repo, GPU (tokens are never printed)
import os, subprocess, json
from google.colab import userdata
try:
    tok = userdata.get("HF_TOKEN")
except Exception:
    tok = None
if not tok:
    raise SystemExit("Secret HF_TOKEN missing: add it in the key-icon Secrets panel and switch 'Notebook access' on.")
os.environ["HF_TOKEN"] = tok
from huggingface_hub import HfApi, whoami
from huggingface_hub.errors import RepositoryNotFoundError
HF_USER = HF_USER or whoami(token=tok)["name"]
MODEL_REPO = MODEL_REPO or f"{HF_USER}/BHIMM-0.6B"
PROGRESS = f"{HF_USER}/bhimm-0.6b-progress"
def repo_info(repo):  # Hugging Face follows old names after a rename
    try:
        return HfApi().model_info(repo)
    except RepositoryNotFoundError:
        return None
has_ws = lambda i: i is not None and any(f.rfilename.startswith("ws/") for f in i.siblings)
m = repo_info(MODEL_REPO)
if m is not None and m.id.lower() != MODEL_REPO.lower():
    raise SystemExit(f"{MODEL_REPO} is an old name of {m.id}. Rename {m.id} back to {MODEL_REPO.split('/')[1]} on "
                     "huggingface.co, or set MODEL_REPO.")
p = repo_info(PROGRESS)
if p is not None and p.id.lower() != PROGRESS.lower():
    raise SystemExit(f"{PROGRESS} is an old name of {p.id}: set STATE_REPO to your private progress repo.")
# progress still inside the model repo (not moved yet, or a move was interrupted) -> keep reading it from there
STATE_REPO = STATE_REPO or (MODEL_REPO if has_ws(m) else PROGRESS)
info = repo_info(STATE_REPO)
if not has_ws(info):
    raise SystemExit(f"No training progress found in {STATE_REPO}. Train BHIMM-0.6B v1.0 first with "
                     "notebooks/RE_Verify_Colab.ipynb, then Run all again.")
STATE_REPO = info.id
if m is not None and m.id == STATE_REPO:
    print(f"progress files are inside {MODEL_REPO} for now; step E moves them to {PROGRESS} (private) before publishing")
elif not info.private:
    raise SystemExit(f"{STATE_REPO} is PUBLIC. Make it private on huggingface.co (Settings) before running this notebook.")
print("model:", MODEL_REPO, "| progress:", STATE_REPO, "| publishing", "on" if PUBLISH else "off")
import shutil
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                     text=True) if shutil.which("nvidia-smi") else None
if gpu is None or gpu.returncode != 0:
    raise SystemExit("No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all.")
print("GPU:", gpu.stdout.strip())
json.dump({k: globals()[k] for k in ("HF_USER", "STATE_REPO", "PUBLISH", "MODEL_REPO", "MAKE_PUBLIC", "GITHUB_URL",
                                     "WEBSITE_URL")}, open("/content/bhimm_v11_settings.json", "w"))
open("/content/bhimm_v11_env.py", "w").write(@ENV@)
@RESTORE@"""

UNPACK = """# 3. unpack the embedded code (checked by sha256)
import base64, hashlib, io, zipfile, os
CODE_B64 = "@B64@"
data = base64.b64decode(CODE_B64)
assert hashlib.sha256(data).hexdigest() == "@SHA@", "embedded code corrupted - download the notebook again"
zipfile.ZipFile(io.BytesIO(data)).extractall("/content/re-verify")
os.chdir("/content/re-verify")
print("code unpacked to /content/re-verify")"""

INSTALL = """# 4. install (3-5 min)
@RESTORE@
!pip -q install -e ".[train,dev]" 2>&1 | grep -v -i "warning\\|notice" | tail -3
!pip -q install --only-binary=llama-cpp-python "llama-cpp-python==@LLAMA@" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu 2>&1 | tail -2
# Colab preinstalls torchao, which makes peft refuse to create LoRA layers (F-034). Not used here.
!pip -q uninstall -y torchao 2>&1 | tail -1
check([sys.executable, "-c", "import torch, transformers, peft, llama_cpp; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| llama_cpp', llama_cpp.__version__, '| cuda', torch.cuda.is_available())"], "library import check")"""

DATA = """# 5. relation-extraction data (rebuilt, hash-checked) + silver data from the progress repo + unit tests
@RESTORE@
check([sys.executable, "-m", "reverify.data.download"], "data download")
check([sys.executable, "-m", "reverify.data.build"], "data build")
EXPECTED = @EXPECTED@
got = json.load(open("data/processed/DATASET_REPORT.json"))["files"]
bad = sorted(k for k in EXPECTED if got.get(k) != EXPECTED[k])
assert not bad, f"data hash MISMATCH in {bad} - do not train"
from huggingface_hub import hf_hub_download
shutil.copy(hf_hub_download(STATE_REPO, "ws/data/processed/silver_train.jsonl", force_download=True),
            "data/processed/silver_train.jsonl")
print("data hashes: ALL MATCH | silver docs:", sum(1 for _ in open("data/processed/silver_train.jsonl")))
check([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], "unit tests")"""

STEP_A = """# 6. STEP A: general answers written by Qwen3-0.6B itself (resumes; raw files are synced to the progress repo)
@RESTORE@
run([sys.executable, "-u", "-m", "reverify.distill.selfgen", "generate", "--state-repo", STATE_REPO])
run([sys.executable, "-u", "-m", "reverify.distill.selfgen", "build"])
HfApi().upload_file(path_or_fileobj="data/processed/general_selfgen_report.json",
                    path_in_repo="ws/data/processed/general_selfgen_report.json", repo_id=STATE_REPO)"""

STEP_B = """# 7. STEP B: train BHIMM-0.6B v1.1 (a checkpoint goes to the progress repo every ~15 min; resumes automatically)
@RESTORE@
import yaml
if "@V11@/best_adapter/adapter_model.safetensors" in HfApi().list_repo_files(STATE_REPO):
    print("v1.1 training already finished in an earlier session: skipped")
else:
    cfg = yaml.safe_load(open("configs/train_bhimm_v11_mix.yaml"))
    cfg["hub_repo"] = STATE_REPO
    yaml.safe_dump(cfg, open("configs/_active_v11.yaml", "w"))
    run([sys.executable, "-u", "-m", "reverify.train.sft", "--config", "configs/_active_v11.yaml", "--resume", "auto"])
    assert os.path.isdir("checkpoints/v11_mix/best_adapter"), "training finished without best_adapter"
    print("v1.1 adapter: checkpoints/v11_mix/best_adapter")"""

STEP_C = """# 8. STEP C: the check (each part resumes; results are uploaded to the progress repo)
@RESTORE@
from huggingface_hub import snapshot_download
V11_ADAPTER = "checkpoints/v11_mix/best_adapter"
if not os.path.isdir(V11_ADAPTER):  # new session after training finished
    snapshot_download(STATE_REPO, allow_patterns=["@V11@/best_adapter/*"], local_dir="_hub")
    V11_ADAPTER = "_hub/@V11@/best_adapter"
snapshot_download(STATE_REPO, allow_patterns=["@D1@/best_adapter/*", "ws/results/v11_check/*", "ws/results/runs/V11*"],
                  local_dir="_hub")
for sub in ("v11_check", "runs"):
    if os.path.isdir(f"_hub/ws/results/{sub}"):
        shutil.copytree(f"_hub/ws/results/{sub}", f"results/{sub}", dirs_exist_ok=True)
D1_ADAPTER = "_hub/@D1@/best_adapter"
run([sys.executable, "-u", "scripts/v11_check.py", "re", "--model", f"d1={D1_ADAPTER}", "--model", f"v11={V11_ADAPTER}",
     "--state-repo", STATE_REPO])
run([sys.executable, "-u", "scripts/v11_check.py", "general", "--model", "base=", "--model", f"d1={D1_ADAPTER}",
     "--model", f"v11={V11_ADAPTER}", "--state-repo", STATE_REPO])
run([sys.executable, "scripts/v11_check.py", "report"])
HfApi().upload_file(path_or_fileobj="results/v11_check/verdict.json", path_in_repo="ws/results/v11_check/verdict.json",
                    repo_id=STATE_REPO)
print("\\nRESULT:", json.load(open("results/v11_check/verdict.json"))["final"])"""

STEP_D = """# 9. STEP D: export to GGUF + CPU check with llama.cpp (only if the check passed)
@RESTORE@
if not check_passed():
    print("The v1.1 check did not pass: no export, nothing will be published. The current BHIMM-0.6B stays.")
else:
    run([sys.executable, "-u", "scripts/release_v11.py", "export", "--state-repo", STATE_REPO])
    run([sys.executable, "-u", "scripts/release_v11.py", "gguf-check", "--state-repo", STATE_REPO])"""

STEP_E = """# 10. STEP E: model card + publish to Hugging Face (only if the check passed and PUBLISH is True)
@RESTORE@
if not check_passed():
    print("Not published: the v1.1 check did not pass.")
elif not PUBLISH:
    print("PUBLISH is False: not published.")
else:
    card = [sys.executable, "-u", "scripts/release_v11.py", "card", "--model-repo", MODEL_REPO, "--github-url", GITHUB_URL]
    run(card + (["--website-url", WEBSITE_URL] if WEBSITE_URL else []))
    print(open("exports/v11_release/upload/README.md").read()[:3000])
    run([sys.executable, "-u", "scripts/release_v11.py", "publish", "--model-repo", MODEL_REPO, "--state-repo", STATE_REPO]
        + ([] if MAKE_PUBLIC else ["--private"]))
    if STATE_REPO == MODEL_REPO:  # progress was moved by publish: use the private repo from now on
        s = json.load(open("/content/bhimm_v11_settings.json"))
        s["STATE_REPO"] = STATE_REPO = f"{HF_USER}/bhimm-0.6b-progress"
        json.dump(s, open("/content/bhimm_v11_settings.json", "w"))
        print("progress files now live in", STATE_REPO, "(private)")
    print("\\nDone. Model page: https://huggingface.co/" + MODEL_REPO)"""

OUTRO = """**After it finishes:** open the model page and read the card. The website loads `BHIMM-0.6B-Q4_K_M.gguf` from
`<your user>/BHIMM-0.6B`, so it uses v1.1 as soon as the upload ends. If the check failed, send the RESULT table from
step C back; the current model stays and any change is chosen on dev data only."""


def fill(src: str, subs: dict) -> str:
    for k, v in subs.items():
        src = src.replace(f"@{k}@", v)
    return src


def cells(b64: str, sha: str, n_files: int):
    expected = json.loads((m.ROOT / "data" / "processed" / "DATASET_REPORT.json").read_text())["files"]
    subs = {"RESTORE": RESTORE, "V11": V11, "D1": D1, "B64": b64, "SHA": sha, "SHA16": sha[:16], "NFILES": str(n_files),
            "LLAMA": m.LLAMA_CPP_PY_VERSION, "EXPECTED": json.dumps(expected), "ENV": repr(ENV)}
    out = [("markdown", INTRO), ("code", SETTINGS), ("code", SECRETS), ("code", UNPACK), ("code", INSTALL),
           ("code", DATA), ("code", STEP_A), ("code", STEP_B), ("code", STEP_C), ("code", STEP_D), ("code", STEP_E),
           ("markdown", OUTRO)]
    out = [(kind, fill(src, subs)) for kind, src in out]
    for _, src in out:  # every placeholder must be filled
        left = re.findall(r"@[A-Z0-9]+@", src)
        assert not left, f"unfilled placeholders {left}"
    assert out[CODE_CELL][1].startswith("# 3. unpack")
    return out


def main():
    b64, sha, size = m.build_zip()
    n = len(m.repo_files())
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": [],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4"}}}
    for kind, src in cells(b64, sha, n):
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}: {n} files embedded, notebook {OUT.stat().st_size / 1e3:.0f} kB, sha {sha[:16]}")


if __name__ == "__main__":
    main()
