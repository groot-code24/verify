# BHIMM plan: two models

BHIMM is an open-source model family built in India for **evidence-grounded relation extraction**. It reads English
text and returns only the relations the text explicitly states, each with its evidence sentence. It runs offline on a
CPU. Decisions: DECISIONS.md D-033 (name), D-034 (claims not adopted), D-035 (BHIMM-4B).

| | BHIMM-0.6B | BHIMM-4B |
|---|---|---|
| Base / student | Qwen3-0.6B + LoRA | Qwen3-4B + LoRA |
| Teacher | fine-tuned Qwen3-4B | fine-tuned Qwen3-32B (QLoRA, A100) |
| Status | trained, tested once, ready to publish | configured (`configs/pipeline_bhimm4b.yaml`), not started |
| File (q4_k_m) | 397 MB | ~2.5 GB (expected; measured at export) |
| Peak RAM, 2 CPU threads | 1.13 GB measured; `--low-ram` preset: lower (measured on held-out docs before any claim) | ~3-5 GB expected; measured at stage 17 |
| Writing speed, 2 threads | 21 tokens/s measured | ~5 tokens/s expected (untuned Qwen3-4B measured 4.6) |
| Best for | phones, low-RAM laptops, batch jobs | laptops/servers where accuracy matters more than speed |
| Progress repo (private) | `<HF_USER>/bhimm-0.6b-progress` (was `re-verify-state`) | `<HF_USER>/bhimm-4b-state` |
| Hub repo | `<HF_USER>/BHIMM-0.6B` | `<HF_USER>/BHIMM-4B` |

## BHIMM-4B: how it is trained to get as close to its teacher as possible
1. **Student baseline:** Qwen3-4B LoRA on the gold data (EXP-B4S).
2. **Teacher:** Qwen3-32B QLoRA on the same data (EXP-T2). Gate: the teacher must beat the baseline by 3 F1 points on
   dev, or distillation is skipped (a teacher that is not better cannot teach).
3. **Silver data:** the teacher labels ~8,000 unlabeled Wikipedia and SEC EDGAR documents, 4 samples each; a relation
   is kept only with >= 3 votes; the labeler must reach >= 0.80 precision on gold dev documents.
4. **Distillation:** sequence-level (EXP-B4D1: gold + silver) and logit-level (EXP-B4D2: + the teacher's top-32
   next-token probabilities).
5. **Selection:** a distilled model replaces the baseline only if it is >= 1 F1 point better on dev **and** does not
   hallucinate more (unsupported rate on Re-DocRED dev not higher).
6. **Export and test:** smallest GGUF that keeps 98% of dev F1; final test once on Re-DocRED test (500) and
   challenge_v1 (76); deployed runtime on 349 held-out documents; tokens/s and RAM on a 2-thread CPU.

## What is measured and can be claimed (only where the pre-registered rule is met)
- BHIMM-4B vs **untuned Qwen3-32B** and **untuned Qwen3-4B** on our task (`configs/baselines_bhimm4b.yaml`).
- BHIMM-4B vs its **fine-tuned 32B teacher** on dev and test: reported as the gap to the ceiling. A student can
  match or exceed its teacher on one task (the teacher's silver labels are filtered by voting), but this is an outcome
  to measure, not a target that can be guaranteed.
- BHIMM-4B vs BHIMM-0.6B: accuracy, unsupported rate, RAM and speed on the same CPU.
- Hallucination: unsupported rate (relations not supported by the gold annotation) on every set.

## Not claimed (and why)
| Claim | Why not |
|---|---|
| Beats Qwen3-32B (or its teacher) in intelligence, math, reasoning | Different tasks, data and benchmarks; BHIMM is trained for relation extraction only. Distillation transfers the trained task; a 4B student does not exceed a 32B model in general reasoning. |
| "Faster than any LLM on Earth" | Writing speed on a CPU is bound by memory bandwidth: a smaller file is faster. llama.cpp already memory-maps the model and uses the CPU's vector instructions; there is no extra "direct hardware" path. Speed is reported as measured, on stated hardware. |
| A 4B model in 400 MB of RAM | ~0.8 bits per weight; even 2-bit 4B files are ~1.2 GB. |
| India's smallest LLM | Smaller open models exist; BHIMM is a task model. |
| 500 tokens/s written on a CPU | Measured: 21 (0.6B) and ~5 (4B) on 2 threads. Reading the prompt is faster (172 tokens/s, 0.6B). |

## Speed research track
Reading only active neurons (activation sparsity): docs/SPARSITY_PLAN.md (D-036). Phase 0 measures the accuracy cost
on dev; the architecture caps the gain at about 1.6x (0.6B) and 1.8x (4B) at 50% sparsity.

## Order of work
1. Push code to GitHub, tag v1.0.0; publish BHIMM-0.6B privately, review, make public (docs/LAUNCH_PLAN.md).
2. BHIMM-4B stages 1-15 on A100/L4 (`BHIMM_SIZE = "4B"`; docs/COLAB_RUNBOOK.md section 4b). Estimate: 30-60 GPU hours.
3. Stages 16-18 on a CPU High-RAM runtime; optional comparisons (cells 9 and 10).
4. Publish BHIMM-4B privately, review the model card against the report, make public; release notes in CHANGELOG.md.
