# Changelog

## Unreleased — BHIMM-0.6B update (D-037, D-038)
- v1.1 (EXP-V11, all ~2,500 self-generated general answers) was checked: GSM8K 0.745 and ARC 0.520 (Qwen3-0.6B:
  0.700 / 0.505) but RE dev 0.519 vs 0.569, so it FAILED the RE rule and was not published.
- v1.2 (EXP-V12) trains with 1,000 of those answers; same check and pass rules. `BHIMM_v1_1_Colab.ipynb` runs it by
  default (`CANDIDATE = "v12"`); step A's data and the Qwen3-0.6B / v1.0 results are reused.
- Notebook fixes: the HF token is kept on the Colab machine after cell 2 (no Secrets timeouts in later cells);
  step output is shown in the cell; finished check parts are skipped without loading the model; one results table.

## Unreleased — BHIMM-4B (D-035)
- New profile `configs/pipeline_bhimm4b.yaml`: BHIMM-4B = Qwen3-4B distilled from a fine-tuned Qwen3-32B teacher,
  the same 18 stages in a separate private state repo. Notebook: `BHIMM_SIZE = "4B"` in cell 1.
- Teacher in 4-bit for inference (`teacher_quant4`), minimum GPU memory per stage (`gpu_min_gb`), a hallucination gate
  at model selection (`gates.max_unsup_increase`), one profile per working folder, per-model file names.
- Pre-registered comparison with untuned Qwen3-32B (4-bit) and Qwen3-4B: `configs/baselines_bhimm4b.yaml`.
- `--low-ram` preset (CLI, engine, evaluation runner, speed probe, CPU head-to-head row): 756 MB vs 1182 MB peak RAM
  measured locally on a 0.6B model; opt-in, accuracy measured separately.
- Model cards: "an open-source model family built in India"; the CLI example names its GGUF file; sizes measured.
- Measured and rejected: prompt-lookup speculative decoding (slower on CPU, changed outputs, more RAM).
- Activation sparsity, Phase 0 (D-036): `python -m reverify.pipeline sparsity` / notebook cell 11 measures the dev
  accuracy cost of skipping 25/40/50% of neuron inputs; `python -m reverify.sparsity bound` gives the speed ceiling.
- Results: none yet.

## v1.0.0 — BHIMM-0.6B, first public release (unreleased)

**Model:** `EXP-D1-qwen3-06b-seqkd`: Qwen3-0.6B + LoRA, distilled from a fine-tuned Qwen3-4B teacher; GGUF q4_k_m
(396.7 MB); runtime `auto` (sentence windows for long or cut-off documents, D-029).

**Measured once on the frozen test (protocol v1.1, pipeline B, 2 CPU threads):**
- Re-DocRED test (500 docs): micro F1 0.334 [0.292, 0.370]
- challenge_v1 (76 hand-written items): micro F1 0.790 [0.703, 0.867]

**Deployed runtime, 349 held-out Re-DocRED dev docs:** micro F1 0.368, 11.8% of answers cut off (28.6% without
windows), p50 6.5 s per document, peak RAM 1.21 GB.

**Same CPU, same llama.cpp, q4_k_m, 50 held-out docs (D-030):** RE-Verify F1 0.414 vs 0.000 / 0.054 / 0.000 for
untuned Qwen3-0.6B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct (claim rule met against all three); peak RAM 1.13 GB vs
1.38 / 2.58 / 1.92 GB; faster than Qwen3-1.7B and Qwen2.5-1.5B (paired bootstrap); against Qwen3-0.6B the speed
difference is not demonstrated (mean latency 20.0 s vs 20.6 s; p50 6.6 s vs 21.6 s).

**Untuned Qwen, GPU fp16, full prompt (D-028), micro F1:** frozen Re-DocRED test 0.334 vs 0.000 / 0.043 / 0.053 and
challenge_v1 0.790 vs 0.271 / 0.535 / 0.403 for Qwen3-0.6B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct; the claim rule is met
on all 15 cells (dev, held-out, test).

**Untuned Qwen3-4B (D-032):** frozen Re-DocRED test 0.334 vs 0.130 (claim rule met); challenge_v1 0.790 vs 0.703
(not demonstrated). Same CPU: 397 MB vs 2497 MB, peak RAM 1.13 vs 4.96 GB, writing 21.1 vs 4.6 tokens/s.

**Added:** `re-verify` CLI (`extract`, `serve`, `bench`), `reverify.engine.Engine`, Gradio demo Space, merged fp16
weights for `transformers`, GGUF q4_k_m / q5_k_m / q8_0, model-index metadata, CITATION.cff.

**Known limits:** English only; one fixed ontology of 15 relations; Wikipedia-style and template training text;
not a fact checker. `--kv-cache q8_0` lowers RAM by about 0.13 GB but measured lower F1 (0.344 vs 0.414) and is not
recommended.
