# BHIMM v1.0 (built with RE-Verify) — launch plan (GitHub + Hugging Face)

Goal: a release that someone who has never heard of the project can find, run on a laptop CPU in five minutes, and
trust, because every number on the page links to a measured run. That is how serious open-weights releases look:
weights in standard formats, an honest model card with machine-readable results, a working demo, a tagged code
release, a citation, and a clear licence.

## Where we stand (measured, 2026-11-26)
| Evidence | Result | Status |
|---|---|---|
| Frozen final test, Re-DocRED (500) | micro F1 **0.334** [0.292, 0.370] | done, run once |
| Frozen final test, challenge_v1 (76) | micro F1 **0.790** [0.703, 0.867] | done, run once |
| Deployed runtime on 349 held-out docs | F1 0.368, peak RAM 1.21 GB, p50 6.5 s/doc | done |
| CPU head-to-head vs untuned Qwen (50 held-out docs) | F1 0.414 vs 0.000 / 0.054 / 0.000; RAM 1.13 vs 1.38 / 2.58 / 1.92 GB | done; **won all three on accuracy and RAM** |
| Speed vs Qwen3-1.7B, Qwen2.5-1.5B | faster (paired-bootstrap CI above 0) | done |
| Speed vs Qwen3-0.6B | not demonstrated on the mean (p50 6.6 s vs 21.6 s) | done, report as is |
| Accuracy vs untuned Qwen3-0.6B / 1.7B / Qwen2.5-1.5B on dev, held-out **and both frozen test sets** (GPU) | Re-DocRED test 0.334 vs 0.000 / 0.043 / 0.053; challenge_v1 0.790 vs 0.271 / 0.535 / 0.403 | done; **won 15/15 cells** |
| Untuned Qwen3-4B (D-032), GPU + CPU | Re-DocRED test 0.334 vs 0.130 (better); challenge_v1 0.790 vs 0.703 (not demonstrated); RAM 1.13 vs 4.96 GB | done |
| Tokens/s (read / write), 2 threads | BHIMM 172 / 21.1 · Qwen3-4B 35 / 4.6 · Qwen3-0.6B 245 / 21.2 | done |

## Phase 1 — finish the evidence (0.6B-1.7B done; Qwen3-4B about 2–3 h on an L4 + about 2 h CPU, estimate)
1. Colab → L4 GPU → cell 1: `RUN_BASELINES = True` (keep `RUN_CPU_BENCH`, `RUN_OPUS`, `PUBLISH` off) → Run all.
   Only the new Qwen3-4B runs execute; finished runs are skipped.
2. Colab → CPU runtime → cell 1: `RUN_CPU_BENCH = True`, `RUN_BASELINES = False` → Run all (Qwen3-4B row + tokens/s).
3. Send the cell 7 report. The card then states the 4B verdict exactly as the report does, whatever it is.

## Phase 2 — GitHub release (code first: the demo Space installs from it)
1. Checks: `python scripts/check_test_exposure.py`, `python -m pytest`, `python scripts/check_colab_notebook.py`.
2. Commit and push to `github.com/groot-code24/verify` (`main`). CI (`.github/workflows/tests.yml`) must be green.
3. Tag `v1.0.0` and create a GitHub Release with `CHANGELOG.md` as the notes, linking the model and the Space.
4. Repository page: description "Evidence-grounded relation extraction on a CPU (397 MB GGUF)", topics
   `relation-extraction information-extraction llama-cpp gguf small-language-models`, website = model page.
   `LICENSE` (Apache-2.0) and `CITATION.cff` are in the repo, so GitHub shows "Cite this repository".

## Phase 3 — Hugging Face, private first (about 30–45 min on a CPU runtime, estimate)
1. Colab → CPU runtime → cell 1: `PUBLISH = True`, `PUBLISH_PRIVATE = True`, `GITHUB_URL` set → Run all.
2. Stage 18 uploads to `<HF_USER>/BHIMM-0.6B` (D-033):
   - `BHIMM-0.6B-Q4_K_M.gguf` (the tested file, renamed), `BHIMM-0.6B-Q5_K_M.gguf`, `BHIMM-0.6B-Q8_0.gguf`
   - merged fp16 `model.safetensors` + config + tokenizer (plain `transformers`), and `adapter/` (PEFT)
   - `eval/*.json`: every run behind every number, including the Qwen runs
   - model card with `model-index` (the Hub shows the test scores), usage for llama.cpp / CLI / Python /
     transformers, the Qwen comparison tables, training data, limitations, licence, citation
3. Demo Space `<HF_USER>/BHIMM-demo` (free CPU, Gradio) running the same `Engine`.

## Phase 4 — review gate (nothing goes public before every box is ticked)
- [ ] Every number on the card matches `FINAL_REPORT.md`; nothing claims more than its verdict.
- [ ] No test item appears anywhere (the exposure check passed; `re-verify-state` stays **private**).
- [ ] From a clean machine: `pip install ...` then `re-verify extract --repo <HF_USER>/BHIMM-0.6B --text "..."` works.
- [ ] The Space answers the three example texts; "Use this model → llama.cpp" on the Hub loads the q4_k_m file.
- [ ] Licences: Apache-2.0 (model, code), Re-DocRED MIT; Wikipedia/EDGAR text used for distillation is not redistributed.

## Phase 5 — go public
1. Hugging Face: model and Space → Settings → **Public**. Create a Collection "BHIMM v1.0" with both.
   Before this: check "BHIMM" for trademark conflicts ("BHIM" is an existing payments brand).
2. GitHub: the release links the model and Space; README "Model" and "Demo" lines point to them.
3. Announce with only these claims (copy as is):
   - "397 MB, runs offline on 2 CPU threads in about 1.2 GB of RAM."
   - "On 50 held-out Re-DocRED documents on the same CPU, F1 0.414 vs 0.000–0.054 for untuned Qwen3-0.6B,
     Qwen3-1.7B and Qwen2.5-1.5B-Instruct, with less RAM than each and faster than the two larger ones."
   - "Frozen test, run once: Re-DocRED F1 0.334, hand-written challenge set F1 0.790."
   - "On the frozen Re-DocRED and challenge test sets, more accurate than untuned Qwen3-0.6B, Qwen3-1.7B and
     Qwen2.5-1.5B-Instruct (paired bootstrap, pre-registered rule)."
   - "On the frozen Re-DocRED test, F1 0.334 vs 0.130 for untuned Qwen3-4B, with 6x less RAM (1.1 vs 5.0 GB) and
     4.6x faster writing on the same CPU. On the hand-written challenge set the difference is within noise."
4. Do **not** claim: "beats Qwen on all benchmarks" (we measured relation extraction only), anything about reasoning
   or math, "beats Qwen3-4B" without the set (it is not demonstrated on the challenge set; our fine-tuned 4B teacher is better), anything about Claude Opus
   (not compared), "fact checking", medical or legal use, or "state of the art".
   Say plainly that the Qwen models were untuned and prompted, while RE-Verify is fine-tuned for this task.

## Phase 6 — after launch
- Answer Hub discussions and GitHub issues; label bugs vs. model errors; keep a known-issues list in the card.
- Versioning: v1.x changes are decided on dev data and measured on a **new** held-out test; the v1.0 test is never
  re-used for tuning. Each version gets its own GGUF file name, tag and changelog entry.
- Rotate the HF write token used in Colab after publishing; the Space needs no token.
- Next candidates (dev-first): fewer cut-off answers on long documents (largest error source), healthcare variant
  (`docs/HEALTHCARE_PLAN.md`), Opus comparison when wanted (`RUN_OPUS`, protocol already fixed).
