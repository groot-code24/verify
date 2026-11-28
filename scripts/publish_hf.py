"""Publish a trained RE-Verify model (public name BHIMM, D-033) (and optionally the demo Space) to the Hugging Face Hub.

python scripts/publish_hf.py --model-repo USER/re-verify-qwen25-0.5b \
    --gguf exports/EXP-004.../reverify-q4_0.gguf exports/EXP-004.../reverify-q8_0.gguf \
    --adapter checkpoints/qwen25_05b_lora/best_adapter --base-model Qwen/Qwen2.5-0.5B-Instruct \
    --runs EXP-004-qwen25-05b-lora-r16_q4_0_dev150 EXP-004-qwen25-05b-lora-r16_q4_0_syndev100 \
    --github-url https://github.com/USER/re-verify --space-repo USER/re-verify-demo [--private] [--dry-run]

The model card is generated ONLY from results/runs/<run>.json files passed with --runs. A comparison with
Claude Opus 5.5 appears only if --competitor-runs is given; otherwise the card states it was not run.
Token: HF_TOKEN env var (or `hf auth login`) with write access.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reverify.ontology import load_ontology  # noqa: E402


def fmt_runs(run_ids):
    rows = []
    for rid in run_ids:
        r = json.loads((ROOT / "results" / "runs" / f"{rid}.json").read_text())
        m, e = r["meta"], r["efficiency"]
        for arch in ("A_raw", "B_verifier", "B+_verifier_hedge"):
            x = r[arch]
            lo, hi = x["micro_f1_ci95"]
            rows.append(f"| {m['data']} (n={m['n_docs']}{', ' + m['mode'] + ' runtime' if m.get('mode') else ''}) | {arch} | {x['precision']:.3f} | {x['recall']:.3f} | "
                        f"**{x['micro_f1']:.3f}** [{lo:.3f}, {hi:.3f}] | {x['macro_f1']:.3f} | {x['unsupported_rate']:.3f} | "
                        f"{x['evidence_f1'] if x['evidence_f1'] is not None else '-'} | "
                        f"{x['abstention_accuracy'] if x['abstention_accuracy'] is not None else '-'} | "
                        f"{e['mean_latency_s']} s |")
    head = ("| Data | Pipeline | P | R | Micro F1 [95% CI] | Macro F1 | Unsupported rate | Evidence F1 | "
            "Abstention acc. | Mean CPU latency |\n|---|---|---|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(rows) if rows else "_No evaluation runs supplied._"


DATASETS = {  # model-index entries for the frozen final test sets (D-031)
    "redocred_test": ("Re-DocRED (test)", "tonytan48/Re-DocRED", "test"),
    "challenge_v1": ("RE-Verify challenge_v1 (private, hand-written)", "challenge_v1", "test"),
}


def model_index(name: str, run_ids: list[str]) -> str:
    """YAML model-index from the FINAL_* runs only (the frozen test), so the Hub shows exactly what was measured once."""
    rows = []
    for rid in run_ids:
        if not rid.startswith("FINAL_"):
            continue
        r = json.loads((ROOT / "results" / "runs" / f"{rid}.json").read_text())
        ds = DATASETS.get(r["meta"]["data"])
        if not ds:
            continue
        b = r["B_verifier"]
        rows.append(f"""  - task: {{type: text-generation, name: Relation extraction}}
    dataset: {{name: "{ds[0]} (n={r['meta']['n_docs']})", type: {ds[1]}, split: {ds[2]}}}
    metrics:
    - {{type: f1, value: {b['micro_f1']}, name: Micro F1 (pipeline B)}}
    - {{type: precision, value: {b['precision']}, name: Precision (pipeline B)}}
    - {{type: recall, value: {b['recall']}, name: Recall (pipeline B)}}""")
    if not rows:
        return ""
    return f"model-index:\n- name: {name}\n  results:\n" + "\n".join(rows) + "\n"


MODEL_NAME = "BHIMM"            # public model name (D-033); the code package and CLI stay `reverify` / `re-verify`
FILE_PREFIX = "BHIMM-0.6B"      # published GGUF names: BHIMM-0.6B-Q4_K_M.gguf (same bytes as the tested file)
TAGLINE = "an open-source model family built in India"  # D-034: no "smallest"/"fastest" superlatives (not measured)


def dir_mb(d) -> float:
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 1e6 if d and Path(d).exists() else 0.0


def published_name(local: str, prefix: str = FILE_PREFIX) -> str:
    """exports/.../reverify-q4_k_m.gguf -> BHIMM-0.6B-Q4_K_M.gguf (the file is renamed, never changed)."""
    quant = local.rsplit("/", 1)[-1].removesuffix(".gguf").split("-", 1)[1]
    return f"{prefix}-{quant.upper()}.gguf"


def files_table(gguf_sizes: dict, info: dict, primary: str, merged: bool, prefix: str = FILE_PREFIX,
                merged_mb: float = 0.0, adapter_mb: float = 0.0) -> str:
    dev = {published_name(f"reverify-{q['quant']}.gguf", prefix): q for q in info.get("quants", [])}
    rows = []
    for n, mb in gguf_sizes.items():
        q = dev.get(n)
        f1 = f"{q['f1']:.3f}" if q else "–"
        note = "**recommended**: the file every reported test and CPU number uses" if n == primary else \
            "same model, other size (rebuilt by the same export procedure; dev F1 measured at export)"
        rows.append(f"| `{n}` | {mb:.1f} MB | {f1} | {note} |")
    if merged:
        size = f"{merged_mb / 1000:.1f} GB" if merged_mb else "–"
        rows.append(f"| `*.safetensors` + `config.json` + tokenizer | {size} | – | merged fp16 weights for "
                    "`transformers` (GPU or CPU) |")
    rows.append(f"| `adapter/` | {f'{adapter_mb:.0f} MB' if adapter_mb else '–'} | – | the LoRA adapter (PEFT) on the base model |")
    return ("| File | Size | Dev F1 at export* | Use |\n|---|---|---|---|\n" + "\n".join(rows) +
            "\n\n*Mean micro F1 (pipeline B) on the export check sets (challenge_dev_v1, synthetic_dev:100); used only to "
            "choose the quantization, not a benchmark.")


def model_card(a, gguf_sizes):
    onto = load_ontology()
    info = json.loads(Path(a.release_info).read_text()) if a.release_info else {}
    files = files_table(gguf_sizes, info, a.primary_gguf, bool(a.merged_dir), a.file_prefix, dir_mb(a.merged_dir),
                        dir_mb(a.adapter))
    teacher = info.get("teacher", "Qwen/Qwen3-4B").split("/")[-1]
    teacher_note = f", distilled from a fine-tuned {teacher} teacher" if info.get("distilled") else ""
    ram = f"about {info['peak_rss_mb'] / 1024:.1f} GB peak RAM, measured" if info.get("peak_rss_mb") else "about 1 GB of RAM"
    qwen = Path(a.extra_md).read_text(encoding="utf-8") if a.extra_md and Path(a.extra_md).exists() else ""
    mi = model_index(a.model_repo.split("/")[-1], a.runs)
    silver = info.get("silver", {})
    distill_note = ""
    if info.get("distilled"):
        tried = (silver.get("tried") or [{}])[-1]
        distill_note = (f"- **Distillation:** a fine-tuned {teacher} teacher labeled {silver.get('silver', {}).get('docs', 'about 5,000')} "
                        "unlabeled Wikipedia (CC BY-SA 4.0) and SEC EDGAR documents with self-consistency voting "
                        f"(precision {tried.get('precision', '–')} on gold dev data at the chosen vote threshold); the "
                        "student was trained on these silver labels plus the data below. The corpus is not redistributed.\n")
    comp = (fmt_runs(a.competitor_runs) if a.competitor_runs else
            "**Not part of this release.** No comparison with Claude Opus 5.5 has been performed, so no claim about "
            "relative performance is made. The frozen protocol and runner are in the GitHub repository "
            "(`docs/benchmark_protocol.md`, `reverify/eval/opus_competitor.py`).")
    window_note = (f" (documents that don't fit, or whose answer would be cut off, are read in overlapping windows of "
                   f"{a.window} sentences)") if a.mode == "auto" else ""
    hedge_note = " with the hedge filter" if a.hedge == "1" else ""
    return f"""---
license: apache-2.0
base_model: {a.base_model}
library_name: {"transformers" if a.merged_dir else "gguf"}
pipeline_tag: text-generation
language: [en]
datasets: [tonytan48/Re-DocRED]
tags: [relation-extraction, information-extraction, evidence, gguf, llama-cpp, lora, cpu, distillation]
{mi}---

# {MODEL_NAME}

**{MODEL_NAME}** (`{a.model_repo.split('/')[-1]}`), {TAGLINE}, is a compact model for **evidence-grounded relation
extraction**, built with the open-source RE-Verify pipeline ([code]({a.github_url})). It is fine-tuned (LoRA) from
[`{a.base_model}`](https://huggingface.co/{a.base_model}) and quantized to GGUF for offline CPU inference with llama.cpp.

Given text, it returns only the relations that the text **explicitly** states, from a fixed ontology of
{len(onto.names)} relations, each with the sentence(s) that support it. It is trained to leave out speculative,
planned, negated and merely implied relations, and to return an empty list when nothing qualifies.

**Status: research prototype.** Read *Evaluation* and *Bias, risks and limitations* before use.

## Model details
- **Developed by:** the RE-Verify contributors ([GitHub]({a.github_url}))
- **Model type:** decoder-only language model with a LoRA fine-tune, distributed as GGUF (llama.cpp) and merged safetensors
- **Language:** English
- **License:** Apache-2.0
- **Fine-tuned from:** [`{a.base_model}`](https://huggingface.co/{a.base_model}){teacher_note}
- **Repository:** {a.github_url}

## Uses
- **Direct use:** extract explicit, evidence-backed relations ({len(onto.names)} types) from English text on a laptop or server CPU, offline.
- **Downstream use:** a pre-filter or draft for human review in knowledge-graph, due-diligence or document-search pipelines.
- **Out of scope:** fact-checking, reasoning or math, other languages, legal, medical or financial decisions without human review, and any use that treats an output as verified truth.

## Files
{files}

## Usage (CPU only, {ram})
```bash
pip install "re-verify[infer] @ git+{a.github_url}" \\
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
re-verify extract --repo {a.model_repo} --file-name {a.primary_gguf} --text "Ingvar Kamprad founded IKEA in 1943. Atlassian developed Jira."
re-verify serve --repo {a.model_repo} --file-name {a.primary_gguf} --port 8080      # POST {{"text": "..."}} to http://127.0.0.1:8080/extract
```
```python
from reverify.engine import Engine
eng = Engine.from_hub("{a.model_repo}", "{a.primary_gguf}", mode="{a.mode}", n_ctx={a.n_ctx}, window={a.window}, overlap={a.overlap})
print(eng.extract("Ingvar Kamprad founded IKEA in 1943. Atlassian developed Jira."))
```
**transformers** (merged weights; same prompt and verifier, greedy):
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from reverify.engine import chatml
from reverify.format import parse_output, split_sentences, system_prompt, to_public_json, user_prompt
from reverify.verifier import verify

tok = AutoTokenizer.from_pretrained("{a.model_repo}")
model = AutoModelForCausalLM.from_pretrained("{a.model_repo}")
sents = split_sentences("Ingvar Kamprad founded IKEA in 1943. Atlassian developed Jira.")
ids = tok(chatml(system_prompt(with_definitions=False), user_prompt(sents), no_think=True), return_tensors="pt")
out = model.generate(**ids, max_new_tokens=512, do_sample=False)
rels, _ = parse_output(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
print(to_public_json(verify(rels, sents).kept, sents))
```
The published test and CPU numbers are for the GGUF file with llama.cpp. These are the settings used in the evaluation below: runtime `{a.mode}`{window_note}, the short training prompt, greedy
decoding and the deterministic verifier{hedge_note}. Use the `reverify` package rather than writing your own prompt:
the format must match training exactly.

## Relations (ontology v{onto.version})
{", ".join(f"`{n}`" for n in onto.names)}. Each relation has one canonical direction (e.g. `ACQUIRED` is
acquirer → acquired). Definitions: `reverify/resources/ontology_v{onto.version}.yaml` in the GitHub repository.

## Evaluation
Scored with the project's single scorer (`reverify/eval/metrics.py`; lenient unique entity matching, protocol v1.1).
Pipelines: **A** = raw model output, **B** = + deterministic verifier, **B+** = + verifier + hedge-cue filter.
95% CIs are document-level bootstrap. Measured on: {a.hardware}.

{fmt_runs(a.runs)}

{qwen}
### Comparison with Claude Opus 5.5
{comp}

## Training data
{distill_note}- [Re-DocRED](https://huggingface.co/datasets/tonytan48/Re-DocRED) train (MIT), mapped to the ontology. Documents
  describing acquisitions, investments or partnerships are removed, because DocRED's schema cannot label them.
- About 3,000 template-generated documents with correct-by-construction labels: positives for relations DocRED lacks
  (`ACQUIRED`, `INVESTED_IN`, `PARTNERED_WITH`) plus hard negatives (speculation, negation, failed deals, future
  events, co-mentions).
- Full pipeline, hashes and leakage reports: {a.github_url}

## Bias, risks and limitations
- English only; trained on Wikipedia-style and template text. Expect lower accuracy on other domains.
- `ACQUIRED`, `INVESTED_IN` and `PARTNERED_WITH` were learned from templates only.
- No current-vs-former distinction: `EMPLOYEE_OF` / `EXECUTIVE_OF` mean "is or was".
- It can still output unsupported relations. Keep the verifier on and check the evidence before relying on a result.
- Not a fact checker: it extracts what the text says, not whether that is true.

## Technical specifications
- **Training hardware:** a single NVIDIA T4 or L4 GPU (Google Colab); inference measured on CPU only (see *Evaluation*).
- **Software:** transformers, peft, trl, llama.cpp (pinned commit; see the GitHub repository for the exact versions and training configs).
- **Training configs and run logs:** `configs/` and `EXPERIMENT_LOG.md` in the GitHub repository.

## Environmental impact
Not measured. Training used a single cloud GPU for a few hours per run; the exact figures are not recorded, so none are claimed.

## License
Apache-2.0 (same as the base model). Re-DocRED is MIT-licensed.

## Model card contact
Open an issue at {a.github_url}/issues or start a discussion in this model's *Community* tab.

## Citation
```bibtex
@software{{reverify_2026,
  title  = {{{MODEL_NAME}: evidence-grounded relation extraction on a CPU}},
  author = {{RE-Verify contributors}},
  year   = {{2026}},
  url    = {{{a.github_url}}}
}}
```
"""


def render(src: Path, dst: Path, subs: dict):
    text = src.read_text(encoding="utf-8")
    for k, v in subs.items():
        text = text.replace("{{" + k + "}}", v)
    dst.write_text(text, encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", required=True)
    ap.add_argument("--gguf", nargs="+", required=True, help="first file is the default for the demo")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--competitor-runs", nargs="*", default=[])
    ap.add_argument("--github-url", required=True)
    ap.add_argument("--git-ref", default="main")
    ap.add_argument("--space-repo", default=None)
    ap.add_argument("--hardware", default="the CPU recorded in each run's meta")
    ap.add_argument("--private", action="store_true", help="create repos private (recommended for a first upload)")
    ap.add_argument("--dry-run", action="store_true", help="render into exports/publish_preview/ without uploading")
    ap.add_argument("--mode", choices=["plain", "auto"], default="plain", help="deployed runtime (D-029)")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--hedge", choices=["0", "1"], default="0", help="1 = pipeline B+ (hedge filter on)")
    ap.add_argument("--merged-dir", default=None, help="merged fp16 HF model folder, uploaded at the repo root")
    ap.add_argument("--extra-md", default=None, help="markdown inserted into Evaluation (the untuned-Qwen comparison)")
    ap.add_argument("--release-info", default=None, help="JSON with export quant rows, measured peak RAM, data notes")
    ap.add_argument("--attach-runs", nargs="*", default=[], help="more run JSONs uploaded to eval/ (not rendered)")
    ap.add_argument("--attach-files", nargs="*", default=[], help="other result files uploaded to eval/ (e.g. tokens/s)")
    ap.add_argument("--file-prefix", default=FILE_PREFIX, help="published file names, e.g. BHIMM-4B (D-034)")
    a = ap.parse_args()
    ggufs = [Path(g) for g in a.gguf]
    names = {g: published_name(g.name, a.file_prefix) for g in ggufs}
    a.primary_gguf = names[ggufs[0]]
    sizes = {names[g]: g.stat().st_size / 1e6 for g in ggufs}

    stage = ROOT / "exports" / "publish_preview"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "space").mkdir(parents=True)
    (stage / "README.md").write_text(model_card(a, sizes), encoding="utf-8", newline="\n")
    subs = {"MODEL_NAME": MODEL_NAME, "MODEL_REPO": a.model_repo, "GGUF_FILE": a.primary_gguf, "GITHUB_URL": a.github_url,
            "GIT_REF": a.git_ref, "NO_THINK": "1" if "Qwen3" in a.base_model else "0", "MODE": a.mode,
            "N_CTX": str(a.n_ctx), "WINDOW": str(a.window), "OVERLAP": str(a.overlap), "HEDGE": a.hedge}
    for f in ("app.py", "requirements.txt", "README.md"):
        render(ROOT / "space" / f, stage / "space" / f, subs)
    print(f"rendered model card + Space files in {stage}")
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.model_repo, repo_type="model", private=a.private, exist_ok=True)
    for g in ggufs:
        api.upload_file(path_or_fileobj=str(g), path_in_repo=names[g], repo_id=a.model_repo, commit_message=f"add {names[g]}")
    if a.adapter:
        api.upload_folder(folder_path=a.adapter, path_in_repo="adapter", repo_id=a.model_repo, commit_message="add LoRA adapter")
    if a.merged_dir:
        api.upload_folder(folder_path=a.merged_dir, repo_id=a.model_repo, commit_message="add merged fp16 weights",
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    for rid in a.runs + a.competitor_runs + a.attach_runs:
        api.upload_file(path_or_fileobj=str(ROOT / "results" / "runs" / f"{rid}.json"), path_in_repo=f"eval/{rid}.json",
                        repo_id=a.model_repo, commit_message=f"eval {rid}")
    for f in a.attach_files:
        api.upload_file(path_or_fileobj=f, path_in_repo=f"eval/{Path(f).name}", repo_id=a.model_repo,
                        commit_message=f"eval {Path(f).name}")
    api.upload_file(path_or_fileobj=str(stage / "README.md"), path_in_repo="README.md", repo_id=a.model_repo,
                    commit_message="model card")
    print(f"model: https://huggingface.co/{a.model_repo}")
    if a.space_repo:
        api.create_repo(a.space_repo, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=str(stage / "space"), repo_id=a.space_repo, repo_type="space",
                          commit_message=f"{MODEL_NAME} demo")
        print(f"space: https://huggingface.co/spaces/{a.space_repo}")


if __name__ == "__main__":
    main()
