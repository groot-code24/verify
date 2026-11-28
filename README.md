# RE-Verify

Evidence-grounded relation extraction with a compact model that runs offline on a CPU.
This repository trains and evaluates **BHIMM**, an open-source model family built in India: **BHIMM-0.6B** (released
first) and **BHIMM-4B** (Qwen3-4B distilled from a fine-tuned Qwen3-32B, D-035; training not started). Plan: [docs/BHIMM_PLAN.md](docs/BHIMM_PLAN.md).
**Model:** BHIMM-0.6B, _release pending_ · **Demo:** _release pending_ · **Status: v1.0 trained and tested; launch in preparation** ([docs/LAUNCH_PLAN.md](docs/LAUNCH_PLAN.md)). No comparison with Claude Opus 5.5 has been run.

| Measured (protocol v1.1, pipeline B, 2 CPU threads, q4_k_m 397 MB) | Result |
|---|---|
| Frozen test, run once: Re-DocRED (500 docs) / challenge_v1 (76 items) | micro F1 0.334 / 0.790 |
| Deployed runtime, 349 held-out Re-DocRED dev docs | micro F1 0.368 · peak RAM 1.21 GB · p50 6.5 s/doc |
| Frozen test vs untuned Qwen3-0.6B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct (GPU fp16, full prompt) | Re-DocRED 0.334 vs 0.000 / 0.043 / 0.053 · challenge_v1 0.790 vs 0.271 / 0.535 / 0.403 |
| Frozen test vs untuned Qwen3-4B | Re-DocRED 0.334 vs 0.130 (better) · challenge_v1 0.790 vs 0.703 (not demonstrated) |
| Same CPU, 50 held-out docs: RE-Verify vs untuned Qwen3-0.6B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct | F1 0.414 vs 0.000 / 0.054 / 0.000 · RAM 1.13 vs 1.38 / 2.58 / 1.92 GB |

Details, confidence intervals and verdicts: `results/FINAL_REPORT.md` in the state repo and [CHANGELOG.md](CHANGELOG.md).

```
text (numbered sentences) ──► small LM (GGUF, llama.cpp, CPU) ──► compact JSON ──► deterministic verifier ──► public JSON
                                                                  {"s","r","o","ev"}   (entity-in-text, ontology,     (evidence ids expanded to
                                                                                         evidence check, dedup)        exact sentence text)
```

## Layout
| Path | Contents |
|---|---|
| `reverify/resources/ontology_v0.1.yaml` | 15 relations, canonical directions, DocRED mapping layer |
| `configs/train_*.yaml` | Experiment configs (CPU pilot, Qwen2.5-0.5B, Qwen3-0.6B, Qwen2.5-1.5B) |
| `reverify/data/` | download (sha256 manifest) · Re-DocRED conversion · synthetic hard negatives · build + validation + leakage report · challenge loader |
| `reverify/format.py` | prompts, target serialization, robust JSON parsing, public output |
| `reverify/verifier.py` | deterministic verifier (Architecture B) |
| `reverify/eval/metrics.py` | the single scorer used for every system, plus bootstrap CIs |
| `reverify/inference/llamacpp_runner.py` | resumable CPU evaluation runs |
| `reverify/eval/opus_competitor.py` | Claude Opus 5.5 runner (same inputs and scorer) |
| `reverify/train/sft.py` | LoRA/QLoRA SFT with hash-verified, resumable checkpoints |
| `reverify/export.py` | merge → GGUF → quantize |
| `notebooks/RE_Verify_Colab.ipynb` | **the one notebook**: whole project on free Colab T4, resumable across accounts |
| `reverify/pipeline.py`, `reverify/report.py` | 18-stage resumable pipeline (state in a private HF repo) and report |
| `reverify/distill/` | corpus streaming, silver labeling with voting, teacher top-k logits |
| `benchmark/challenge_v1.entity_hashes.txt` | public hashes of the private, frozen hand-written test set (D-014) |
| `scripts/publish_hf.py`, `space/` | Hugging Face model card generator + upload; Gradio demo Space |
| `scripts/rescore.py`, `scripts/eval_hf_adapter.py`, `scripts/make_colab_notebook.py` | re-score saved outputs; evaluate an adapter; regenerate the notebook |
| `PROJECT_STATE.md`, `EXPERIMENT_LOG.md`, `DECISIONS.md`, `FAILURES.md`, `docs/` | project memory |

## Install
```bash
# CPU inference only
pip install "re-verify[infer] @ git+https://github.com/groot-code24/verify" \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```
Usage with a released GGUF is shown in the model card.

## Reproduce (CPU, Windows/Linux, Python 3.10+)
```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Linux: .venv/bin/pip
python -m reverify.data.download        # Re-DocRED + rel_info, sha256-verified
python -m reverify.data.build           # data/processed/*.jsonl + DATASET_REPORT.json (deterministic)
python -m pytest -q                     # the private challenge-set test is skipped in public clones
python -m reverify.inference.llamacpp_runner --model models/qwen2.5-0.5b-instruct-q4_0.gguf \
       --data redocred_dev --limit 40 --run-id my_run --one-shot --no-grammar
```

## Train and publish
Step by step: **[docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md)**.
In short: upload `notebooks/RE_Verify_Colab.ipynb` to Colab, add an `HF_TOKEN` secret, choose a T4, set `HF_USER`, Run all, and repeat (in any account) until all 18 stages are done.

## Deploy (CPU, about 1 GB of RAM)
See [docs/DEPLOY.md](docs/DEPLOY.md): `pip install`, then `re-verify extract`, `re-verify serve` (local HTTP API) or the Python `Engine`.
Checkpoints go to a private Hub repo, so a disconnected session resumes where it stopped.

## Licences
Code and released weights: Apache-2.0 (`LICENSE`). Data: Re-DocRED (MIT), DocRED relation info (MIT). Base models: Qwen2.5 / Qwen3 / SmolLM2 (Apache-2.0).
