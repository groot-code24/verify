"""Build notebooks/RE_Verify_Colab.ipynb: ONE self-contained notebook for the whole project on free Colab T4.

The repository code is embedded as a base64 zip (checked by sha256 when unpacked), so the notebook needs no GitHub
access and every session runs exactly the code that was tested. Regenerate after any code change:

    python scripts/make_colab_notebook.py
"""
import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reverify.colab import KEYS as COLAB_KEYS  # noqa: E402
from reverify.export import LLAMA_CPP_PY_VERSION  # noqa: E402  (one pin for notebook, export and Space)
SKIP_PREFIXES = ("results/", "notebooks/", "configs/_active", ".github/")


def repo_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split("\n")
    files = sorted({f.strip() for f in out if f.strip() and not f.startswith(SKIP_PREFIXES) and (ROOT / f.strip()).is_file()})
    assert "benchmark/challenge_v1.jsonl" not in files, "private test set must never be embedded"
    return files


def build_zip() -> tuple[str, str, int]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in repo_files():  # fixed timestamps: the sha depends on file contents only
            info = zipfile.ZipInfo(f, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (ROOT / f).read_bytes())
    data = buf.getvalue()
    return base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest(), len(data)


def cells(b64: str, sha: str, n_files: int):
    expected = json.loads((ROOT / "data" / "processed" / "DATASET_REPORT.json").read_text())["files"]
    return [
("markdown", f"""# RE-Verify — complete project on Google Colab (free T4, or Colab Pro)

**How to use:** *Runtime → Change runtime type → **T4 GPU*** → ***Runtime → Run all***. Nothing to edit: your Hugging Face
username is read from your token. Keep the tab open while it runs.

**Colab Pro / Pro+ (paid compute units):** pick **L4 GPU** (or A100) and switch **High-RAM** on. Teacher labeling then
uses bigger batches automatically and the 4B teacher has plenty of CPU RAM; results and resumption are unchanged.
Free accounts and paid ones can take turns on the same progress.

**Several free accounts:** progress lives in *your* private Hugging Face repo, not in Colab. When a session ends (GPU
quota used up, disconnect, 12-hour limit), open this notebook in **any** of your Google accounts and *Run all*: it
continues where it stopped. At most ~15 minutes of training (or one small batch of generation) is lost per interruption.
A dead session's lock clears after 8 minutes. Run **one account at a time**.

**Save GPU quota:** after stage 13 every remaining stage runs on the CPU (export, final test, publishing). The notebook
says when; then use *Runtime → Change runtime type → CPU*. A GPU stage never starts on a CPU runtime; it waits for you.

**What it does** (18 resumable stages; the full guide is `docs/COLAB_RUNBOOK.md` inside the code):
1. Train the **student** (Qwen3-0.6B, LoRA) and evaluate it on dev data.
2. Train the **teacher** (Qwen3-4B, QLoRA) and evaluate it. **Gate:** the teacher must clearly beat the student.
3. *(optional)* Measure **Claude Opus 5.5** on dev data (needs `ANTHROPIC_API_KEY`, costs API credits).
4. The teacher labels ~8,000 real Wikipedia/EDGAR documents, with self-consistency voting.
   **Gate:** labeling precision measured on gold dev data.
5. Distill into the student in two ways (silver data; teacher logits). Then pick the best student by the pre-registered rule.
6. Export to GGUF, choose the smallest quantization (≤ 400 MB) that keeps ≥ 98% of the accuracy, and measure it on CPU.
7. **One** frozen final test and a report. (Opus comparison: off for now.)
8. Choose the deployed CPU runtime on dev data (long documents read in sentence windows) and measure it, including RAM,
   on held-out documents. *(optional)* Publish model + demo to Hugging Face.

**Once per Google account:** 🔑 *Secrets* panel (left sidebar) → add `HF_TOKEN` = a Hugging Face **write** token, and
switch *Notebook access* ON. Use the **same token in every account** (that is what makes them share progress).
**Never paste the token into this notebook** — anyone who sees the file could use it. `ANTHROPIC_API_KEY` *(optional)*:
only for `RUN_OPUS = True`.

Embedded code: {n_files} files, sha256 `{sha[:16]}…`. Nothing private is embedded; the frozen test set is uploaded by
you once, at the final stage."""),
("code", """# 1. SETTINGS (defaults are fine; then Runtime -> Run all)
BHIMM_SIZE = "0.6B"  # "0.6B" = BHIMM-0.6B (Qwen3-0.6B student, Qwen3-4B teacher; T4 is enough)
                     # "4B"   = BHIMM-4B (Qwen3-4B student, Qwen3-32B teacher; needs L4/A100, teacher training A100)
                     # Each size has its own private progress repo; use a fresh runtime when you switch sizes.
HF_USER    = ""      # "" = read from your HF_TOKEN secret (recommended). Same token in every account.
STATE_REPO = ""      # "" = <HF_USER>/bhimm-0.6b-progress (0.6B; was re-verify-state) or <HF_USER>/bhimm-4b-state (4B): PRIVATE

RUN_OPUS   = False   # off for now: this phase compares with Qwen only. (True = also measure Claude Opus 5.5;
                     # dev ~$10-15, final test ~$25-35 in API credits, estimates)
PUBLISH    = False   # True = after the final test, publish model + demo Space on Hugging Face
MODEL_REPO = ""      # "" = <HF_USER>/BHIMM-0.6B or <HF_USER>/BHIMM-4B
SPACE_REPO = ""      # "" = <HF_USER>/BHIMM-demo or <HF_USER>/BHIMM-4B-demo ; "none" = no demo Space
GITHUB_URL = "https://github.com/groot-code24/verify"  # public repo: model card link; the demo Space installs the code
                     # from it, so push your latest code there before the publish stage ("" = no Space)
PUBLISH_PRIVATE = True   # publish privately first; make public on huggingface.co after reading the model card

RUN_BASELINES = False  # True = cell 9 compares with UNTUNED Qwen (0.6B: Qwen3-0.6B/1.7B/Qwen2.5-1.5B/Qwen3-4B; 4B: Qwen3-32B in 4-bit + Qwen3-4B, needs L4/A100). Finished runs are skipped
RUN_CPU_BENCH = False  # True = cell 10: the same models head-to-head on the CPU (speed, tokens/s, RAM, F1; finished runs are skipped, Qwen3-4B alone ~2 h; estimate)
RUN_SPARSITY = False   # True = cell 11 (GPU): how many neurons can be skipped per token at what accuracy cost (dev only, D-036)

FORCE_UNLOCK = False # only if the previous session died less than 8 min ago and you are sure it is not running
STOP_AFTER   = ""    # optional: a stage name to stop after (e.g. "student_dev"); "" = run everything"""),
("code", """# 2. environment checks + secrets (tokens are never printed)
import os, subprocess, shutil, json
from google.colab import userdata
def secret(name, required):
    try:
        v = userdata.get(name)
    except Exception:
        v = None
    if required and not v:
        raise SystemExit(f"Secret {name} missing: add it in the key-icon Secrets panel and switch 'Notebook access' on.")
    return v
os.environ["HF_TOKEN"] = secret("HF_TOKEN", True)
if not HF_USER:
    from huggingface_hub import whoami
    HF_USER = whoami(token=os.environ["HF_TOKEN"])["name"]
if BHIMM_SIZE not in ("0.6B", "4B"):
    raise SystemExit('BHIMM_SIZE must be "0.6B" or "4B"')
PROFILE = "configs/pipeline_colab_t4.yaml" if BHIMM_SIZE == "0.6B" else "configs/pipeline_bhimm4b.yaml"
MODEL_REPO = MODEL_REPO or f"{HF_USER}/BHIMM-{BHIMM_SIZE}"
if not STATE_REPO and BHIMM_SIZE == "0.6B":
    # progress moved out of BHIMM-0.6B by the v1.1 notebook -> bhimm-0.6b-progress; before that it is reached by its
    # old name re-verify-state. Never write progress into the published model repo.
    from huggingface_hub import HfApi
    try:
        STATE_REPO = HfApi().model_info(f"{HF_USER}/bhimm-0.6b-progress").id
    except Exception:
        STATE_REPO = f"{HF_USER}/re-verify-state"
STATE_REPO = STATE_REPO or f"{HF_USER}/bhimm-4b-state"
SPACE_REPO = "" if SPACE_REPO == "none" else (SPACE_REPO or f"{HF_USER}/" + ("BHIMM-demo" if BHIMM_SIZE == "0.6B" else "BHIMM-4B-demo"))
print("Hugging Face user:", HF_USER, "| model: BHIMM-" + BHIMM_SIZE, "| progress repo:", STATE_REPO)
if RUN_OPUS:
    key = secret("ANTHROPIC_API_KEY", False)
    if key: os.environ["ANTHROPIC_API_KEY"] = key
    else: print("RUN_OPUS=True but no ANTHROPIC_API_KEY secret: Opus stages will be skipped.")
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                     text=True) if shutil.which("nvidia-smi") else None
ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
if gpu is not None and gpu.returncode == 0:
    print("GPU:", gpu.stdout.strip(), f"| CPU RAM: {ram_gb:.0f} GB")
    if ram_gb < 20:
        print("  (Colab Pro/Pro+: Runtime -> Change runtime type -> High-RAM is recommended for the 4B teacher stages;")
        print("   free tier: fine as is, a RAM kill is retried automatically)")
else:
    print(f"NO GPU (CPU runtime, CPU RAM {ram_gb:.0f} GB): only CPU stages will run (export, final test, publishing).")
    print("If a GPU stage is next, the pipeline stops and asks for one: Runtime -> Change runtime type -> T4 GPU")
    print("(or L4/A100 with Colab Pro), then Run all.")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("disk free GB:", shutil.disk_usage("/content").free // 2**30)
# saved so cells 6-8 still work if Colab restarts the Python session (F-035)
json.dump({k: globals()[k] for k in KEYS_PLACEHOLDER}, open("/content/re_verify_settings.json", "w"))""".replace("KEYS_PLACEHOLDER", repr(COLAB_KEYS))),
("code", f"""# 3. unpack the embedded code (checked by sha256)
import base64, hashlib, io, zipfile
CODE_B64 = "{b64}"
data = base64.b64decode(CODE_B64)
assert hashlib.sha256(data).hexdigest() == "{sha}", "embedded code corrupted - download the notebook again"
WORK = "/content/re-verify"
zipfile.ZipFile(io.BytesIO(data)).extractall(WORK)
os.chdir(WORK)
print("code unpacked to", WORK)"""),
("code", """# 4. install (about 2-4 min). Heavy work runs in subprocesses, so no runtime restart is needed.
!pip -q install -e ".[train,dev]" 2>&1 | grep -v -i "warning\\|notice" | tail -3
!pip -q install --only-binary=llama-cpp-python "llama-cpp-python=={LLAMA_CPP_VERSION}" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu 2>&1 | tail -2
if RUN_OPUS:
    !pip -q install "anthropic>=1.0" 2>&1 | tail -1
# Colab preinstalls torchao 0.10, which makes peft refuse to create LoRA layers (F-034). This project does not use it.
!pip -q uninstall -y torchao 2>&1 | tail -1
import sys
def check(cmd, what):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-6000:])
    assert r.returncode == 0, f"{what} FAILED:\\n{r.stderr[-3000:]}"
check([sys.executable, "-c", "import torch, transformers, peft, llama_cpp; print('python', __import__('platform').python_version(), '| torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| llama_cpp', llama_cpp.__version__, '| cuda', torch.cuda.is_available())"], "library import check")
check([sys.executable, "-m", "reverify.hardware"], "hardware check")
print("If Colab offers 'Restart session' after these installs: not needed, click Cancel. (If you restart anyway, "
      "cells 6-8 recover by themselves.)")""".replace("{LLAMA_CPP_VERSION}", LLAMA_CPP_PY_VERSION)),
("code", f"""# 5. data (deterministic) + integrity check + unit tests
import json
check([sys.executable, "-m", "reverify.data.download"], "data download")
check([sys.executable, "-m", "reverify.data.build"], "data build")
EXPECTED = {json.dumps(expected)}
got = json.load(open("data/processed/DATASET_REPORT.json"))["files"]
bad = sorted(k for k in EXPECTED if got.get(k) != EXPECTED[k])
for k in bad:
    print(f"  {{k}}: expected {{EXPECTED[k][:16]}}  got {{str(got.get(k))[:16]}}")
assert not bad, f"data hash MISMATCH in {{bad}} - do not train; send this output to the maintainer"
print("data hashes: ALL MATCH")
check([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], "unit tests")
# preflight (~3-4 min): every GPU code path of the 18 stages on a tiny model - LoRA, 4-bit QLoRA, eval, sampling,
# teacher logits, KD training, GGUF export. Catches a broken Colab package combination before hours of training.
check([sys.executable, "-m", "reverify.preflight", "--gguf"], "preflight")"""),
("code", """# 6. RUN THE PIPELINE (resumes automatically; safe to re-run from any account)
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
args = ["--profile", PROFILE, "--state-repo", STATE_REPO]
if RUN_OPUS: args.append("--run-opus")
if PUBLISH:
    args += ["--publish", "--model-repo", MODEL_REPO] + (["--space-repo", SPACE_REPO] if SPACE_REPO else [])
    args += (["--github-url", GITHUB_URL] if GITHUB_URL else []) + (["--private"] if PUBLISH_PRIVATE else [])
if FORCE_UNLOCK: args.append("--force-unlock")
if STOP_AFTER: args += ["--stop-after", STOP_AFTER]
cmd = " ".join(["python", "-u", "-m", "reverify.pipeline", "run"] + [f'"{a}"' for a in args])
print(cmd)
!{cmd}"""),
("code", """# 7. progress report (also saved in your state repo as ws/results/FINAL_REPORT.md)
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
import os
from IPython.display import Markdown, display
p = "results/FINAL_REPORT.md"
display(Markdown(open(p).read()) if os.path.exists(p) else "no report yet")"""),
("code", """# 8. (optional) download results to your computer: set to True and run this cell
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
DOWNLOAD_RESULTS = False
if DOWNLOAD_RESULTS:
    !cd /content/re-verify && zip -qr /content/re-verify-results.zip results data/extra/silver_audit.csv 2>/dev/null
    from google.colab import files
    files.download("/content/re-verify-results.zip")
else:
    print("Everything is also stored in your private repo:", f"https://huggingface.co/{STATE_REPO}/tree/main/ws/results")"""),
("code", """# 9. (optional, GPU) who wins: RE-Verify or an UNTUNED Qwen 0.6B-4B model? Pre-registered in configs/baselines_qwen.yaml
# Set RUN_BASELINES = True in cell 1. Resumable like everything else; results appear in the cell 7 report.
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
if globals().get("RUN_BASELINES"):
    cmd = " ".join(["python", "-u", "-m", "reverify.pipeline", "baselines", "--profile", PROFILE,
                    "--state-repo", f'"{STATE_REPO}"'] + (["--force-unlock"] if FORCE_UNLOCK else []))
    print(cmd)
    !{cmd}
    from IPython.display import Markdown, display
    display(Markdown(open("results/FINAL_REPORT.md").read()))
else:
    print("RUN_BASELINES is False: skipped.")"""),
("code", """# 10. (optional, CPU) the same Qwen models on the same CPU runtime as RE-Verify: speed, peak RAM, file size, F1.
# Pre-registered in configs/baselines_qwen.yaml (cpu_bench). Needs stage 17 (runtime) done. Set RUN_CPU_BENCH = True in
# cell 1; use a CPU runtime. Resumable per document; results appear in the cell 7 report.
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
if globals().get("RUN_CPU_BENCH"):
    cmd = " ".join(["python", "-u", "-m", "reverify.pipeline", "cpu_bench", "--profile", PROFILE,
                    "--state-repo", f'"{STATE_REPO}"'] + (["--force-unlock"] if FORCE_UNLOCK else []))
    print(cmd)
    !{cmd}
    from IPython.display import Markdown, display
    display(Markdown(open("results/FINAL_REPORT.md").read()))
else:
    print("RUN_CPU_BENCH is False: skipped.")"""),
("code", """# 11. (optional, GPU) activation sparsity, Phase 0 (D-036, docs/SPARSITY_PLAN.md): skip small neuron inputs at 25/40/50%
# and measure the dev accuracy cost. Needs stage 14 (select). Dev sets only; nothing becomes faster yet (kernels: Phase 1-2).
import sys
sys.path.insert(0, "/content/re-verify")
from reverify.colab import restore
restore(globals())  # restores settings/secrets if the Python session was restarted (F-035)
if globals().get("RUN_SPARSITY"):
    cmd = " ".join(["python", "-u", "-m", "reverify.pipeline", "sparsity", "--profile", PROFILE,
                    "--state-repo", f'"{STATE_REPO}"'] + (["--force-unlock"] if FORCE_UNLOCK else []))
    print(cmd)
    !{cmd}
else:
    print("RUN_SPARSITY is False: skipped.")"""),
    ]


def main():
    b64, sha, size = build_zip()
    n = len(repo_files())
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": [],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4"}}}
    for kind, src in cells(b64, sha, n):
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    out = ROOT / "notebooks" / "RE_Verify_Colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out}: {n} files embedded, zip {size / 1e3:.0f} kB, notebook {out.stat().st_size / 1e3:.0f} kB, sha {sha[:16]}")


if __name__ == "__main__":
    main()
