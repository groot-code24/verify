# Decisions

Each entry: problem → options → choice → evidence → status. Newest last.

## D-001 Training happens on free cloud GPUs; this machine does data, CPU inference and pilots (2026-11-20)
- **Measured:** Ryzen 3 7320U (4C/8T), 7.3 GB RAM with ~0.7 GB available during the session, AMD iGPU (no CUDA), 125 GB free on D:, 9.7 GB on C:.
- **Choice:** Full LoRA runs go through the GPU notebook (now `notebooks/RE_Verify_Colab.ipynb`, D-021). Locally: data pipeline, GGUF CPU inference/benchmarks, and a 135M-parameter CPU pilot that proves the mechanics.
- **Consequence:** Gates 4–8 need the user to run the notebook (no Kaggle/Colab credentials here).

## D-002 Datasets: Re-DocRED (+ DocRED relation info) as the real-data backbone; TACRED excluded (2026-11-20)
- **Options:** TACRED / Re-TACRED (LDC licence, only a loader script on HF, data not downloadable), DocRED (MIT, test labels hidden), Re-DocRED (MIT, re-annotated DocRED with labeled test split and evidence sentences), FewRel (relation classification only, no evidence and not document-level), REBEL (distantly supervised, noisy, CC BY-NC-SA).
- **Choice:** Re-DocRED train/dev/test. It has document-level relations, evidence sentences for 55% of labels, and a permissive licence.
- **Gap:** Re-DocRED has no ACQUIRED, INVESTED_IN or PARTNERED_WITH labels. These come only from the template generator (D-007) and are measured on the hand-written challenge set.

## D-003 One canonical direction per relation (2026-11-20)
- The spec listed inverse pairs (ACQUIRED/ACQUIRED_BY, OWNS/OWNED_BY, PARENT_OF/SUBSIDIARY_OF). Keeping both makes "X ACQUIRED_BY Y" and "Y ACQUIRED X" two correct answers and hides direction errors.
- **Choice:** One canonical label per relation; inverse surface forms are normalized in the mapping layer (`P749^-1`, `P127^-1`, ...). A reversed triple is scored as `fp_reversed`.

## D-004 Evidence is emitted as sentence ids, not copied text (2026-11-20)
- On CPU every output token costs ~40–100 ms. Copying evidence sentences would roughly triple output length.
- **Choice:** The model emits `"ev":[i,...]`; the API layer (`format.to_public_json`) expands ids to the exact sentence text, so the evidence string is always an exact substring by construction. Evidence quality is scored as sentence-set F1 against gold evidence.

## D-005 LOCATED_IN removed from ontology v0.1 (2026-11-20)
- **Evidence:** After mapping, LOCATED_IN (P131/P17/P276) was 14,867 of 20,987 explicit training triples (71%).
- Most of it is geographic containment that DocRED annotators inferred from world knowledge (P17 "country"). It is off-mission for business relation extraction and would dominate both the loss and the output length (latency).
- **Choice:** Excluded. HEADQUARTERED_IN kept. Revisit only if a user need appears.

## D-006 No current/former temporal attribute in v0.1 (2026-11-20)
- Re-DocRED's P108 (employer) does not distinguish current from former employment, so any temporal label on the real data would be a guess.
- **Choice:** EMPLOYEE_OF/EXECUTIVE_OF cover "is or was". Future and planned roles ("will join") are NOT extracted. A temporal attribute is deferred to v0.2 and needs curated data. **This spec requirement is not yet met.**

## D-007 Synthetic data: templates with correct-by-construction labels; no LLM teacher yet (2026-11-20)
- No API access means no teacher model. The template engine (`reverify/data/synthetic.py`) generates positives for the missing relations plus hard negatives (speculation, negation, failed deals, future, co-mention, publisher-vs-developer, seller-vs-manufacturer, customer-vs-employee).
- Name pools exclude every challenge-set entity. The leakage check finds 0 shared sentences with the challenge set.
- **Mix:** 3,000 synthetic + 3,053 Re-DocRED training docs (synthetic is ≤50% by doc count). Risk: template phrasing generalizes poorly. That is exactly what the challenge set measures.

## D-008 Gold triples with no textual support are ignored in scoring (2026-11-20)
- **Classification:** `explicit` = gold evidence exists, or subject and object co-occur in a sentence (heuristic evidence). `implicit` = neither (2,199 of 6,017 dev triples before the D-005 filter).
- Implicit triples are excluded from training targets, and predictions that match them are neither TP nor FP. The model is trained not to infer from world knowledge, but isn't penalized when it does on those few cases.

## D-009 Benchmark governance (2026-11-20)
- **Test sets:** `challenge_v1` (100 hand-written items, sha256 `86efe21d…`) and `redocred_test` (500 docs). Both frozen; neither is used for training, prompt tuning or error analysis.
- **Development data:** `redocred_dev` (499 docs after leakage removal) and `synthetic_dev` (300) only.
- **Disclosed bias:** the challenge set was written by Claude Opus 5.5 (this session), which is also the competitor. If anything this favours Opus (shared labelling conventions).

## D-010 No GBNF grammar in production decoding (2026-11-20)
- **Measured:** Qwen2.5-0.5B Q4_0 with a one-shot prompt took 40.2 s/doc with grammar vs 9.5 s/doc without (8 synthetic dev docs).
- The zero-shot model under grammar always emitted an empty list.
- **Choice:** Decode freely; rely on `parse_output` (salvages truncated JSON) plus the deterministic verifier.

## D-011 Opus competitor: no refusal fallbacks, explicit effort, no temperature (2026-11-20)
- A server-side fallback would answer some documents with a different model and invalidate the comparison. Refusals are logged and scored as empty predictions.
- Opus 5.5 rejects `temperature` and always thinks; effort is pinned (`high`) and stored with every output.
- Opus gets the full definitions + one-shot prompt; RE-Verify gets the short prompt. The prompt gap favours Opus.

## D-012 LoRA in 16-bit for ≤1.5B models; QLoRA only when weights exceed ~45% of GPU memory (2026-11-20)
- A 0.5–1.5B model in fp16 takes 1–3 GB, which fits a T4/P100 (16 GB) with room for batch 8×1024. 4-bit would add quantization noise for no memory benefit.
- `reverify/hardware.py:adapt` switches to QLoRA automatically for larger models.

## D-013 Train on Re-DocRED minus documents that state unlabelable relations (2026-11-20)
- **Evidence:** F-011.
- **Choice:** `redocred_train_clean` (2,880 of 3,053 docs) in all GPU configs. Ontology policy: an acquisition statement yields ACQUIRED only.
- **Cost:** some Re-DocRED evaluation gold labels an acquisition as OWNS/PARENT_ORG_OF. A model following the policy loses those points on `redocred_dev`/`redocred_test` (conservative for RE-Verify).
- **Ablation EXP-007:** same config with `redocred_train`. Keep the filter only if challenge-relevant dev metrics don't drop.

## D-014 The challenge set stays private until the frozen comparison has run (2026-11-20)
- Publishing it on GitHub makes it trainable for future models, including the competitor. It is git-ignored; only entity-name hashes are public, which is enough to rebuild the data byte-for-byte.
- **User action:** keep a private backup (sha256 `86efe21d…`). Publish it, with that hash, after Gate 8.

## D-015 Benchmark protocol v1.1: lenient *unique* entity matching is primary; strict is also reported (2026-11-20)
- Decided before any test-set evaluation of any system (no test numbers exist yet), so it cannot favour anyone. Applies identically to every system. Rationale: F-009.

## D-016 ~~Linux runtime pins llama-cpp-python 0.3.19~~ (superseded by D-025: those wheels need musl, F-031)
- The wheel index has no 0.3.20 Linux wheel. Source builds on Kaggle/Spaces take 10+ min and can time out.

## D-017 Licence: Apache-2.0 for code and released weights (2026-11-20)
- Matches the base models (Qwen2.5/Qwen3: Apache-2.0); Re-DocRED is MIT. The project owner can change this before the first public push.

## D-018 Publishing flow: private first, model card generated from measured results only (2026-11-20)
- `scripts/publish_hf.py` builds the card from `results/runs/*.json` passed explicitly. With no competitor run supplied, the card states that no Opus comparison was made.
- Repos are created private by default; the owner flips visibility after reading the card.

## D-019 Distillation route uses the Qwen3 family; Qwen3-0.6B becomes the leading student (2026-11-20)
- **Verified on the Hub:** Qwen3 0.6B–14B are all Apache-2.0 with a byte-identical tokenizer.json (vocab 151,936), which enables exact logit-level KD.
- Qwen2.5-3B is not Apache-2.0 (licence "other"): excluded as a teacher.
- Qwen3-0.6B Q4_0 = 381.6 MB (inside the target) vs Qwen2.5-0.5B Q4_0 = 428.7 MB. EXP-004 (Qwen2.5) still runs as a comparison point.

## D-020 Opus 5.5 is measured, never used as a training-data source (2026-11-20)
- Anthropic's terms restrict using Claude outputs to develop competing models. No Opus output is used as a label, filter or training example.
- Teachers are open Apache-2.0 models; silver data is audited by a human.

## D-021 One self-contained Colab notebook + resumable 17-stage pipeline; the Kaggle path is retired (2026-11-20)
- `notebooks/RE_Verify_Colab.ipynb` embeds the code (sha256-checked zip; never the private test set) and runs `reverify.pipeline`.
- All state lives in one private HF repo, so several free Colab accounts can continue the same project. A single-runner lock with heartbeat prevents two sessions at once.
- Heavy stages run as subprocesses, which releases GPU memory between stages and avoids runtime restarts after pip installs.

## D-022 Free-tier adaptations of the distillation plan (2026-11-20)
- One teacher (Qwen3-4B QLoRA). The 8B teacher and the second-family agreement teacher are dropped: they would roughly double GPU time on free T4s.
- Silver voting: 4 samples, keep ≥ 3/4, drop docs with any 2/4 key.
- Gate Q is automatic: the same procedure on gold dev docs must reach ≥ 0.80 precision. The human audit CSV is optional.
- Corpus: 6k Wikipedia + 2k EDGAR.
- Gate T compares the teacher with the student (+3 F1 points). An Opus dev score is reported when available but does not stop the pipeline.

## D-023 `challenge_dev_v1` (56 hand-written items) for model selection and gates (2026-11-20)
- Same categories as `challenge_v1`, with disjoint names. Used for evaluation only, never for training.
- Written in a Claude session (see D-020 for the training-data rule, which this does not touch).

## D-024 Dev evaluation on GPU with transformers; llama.cpp on CPU only for export and the final test (2026-11-20)
- Colab free tier has 2 vCPUs. CPU dev evaluation of every candidate would cost hours.
- Dev latency numbers are therefore not deployment latency. Deployment latency comes only from llama.cpp runs.

## D-025 One llama-cpp-python release everywhere: 0.3.36, converter pinned to its vendored llama.cpp commit (2026-11-20)
- Supersedes D-016. 0.3.36 (released 2026-10-01) ships glibc `manylinux2014` CPU wheels (checked: no musl dependency) and a
  Windows wheel. Notebook, Space, requirements and the dev box all use it. `--only-binary` prevents slow source builds.
- `reverify/export.py` holds `LLAMA_CPP_PY_VERSION` and `LLAMA_CPP_COMMIT` (0c1e5709…, the `vendor/llama.cpp` submodule of
  v0.3.36). The export stage checks out that exact commit for `convert_hf_to_gguf.py`, so the converter never writes a
  GGUF the runtime cannot read. Checked via the GitHub API: Qwen3ForCausalLM is registered there; `--outfile/--outtype f16` unchanged.
- Verified locally on 0.3.36: Q8_0→Q4_0 = 381.6 MB (same as on 0.3.20), Q4_K_M = 396.7 MB, load + generate with and without grammar.

## D-026 Private test scored on the 76 unexposed items; prompt/demo examples never use evaluation entities (2026-11-22)
- **Why:** the public GitHub repo (commit ac6eb7b) contains private test content: the Space demo used the sentences of
  ch-001/023/042, two ontology examples were sentences of ch-074, and test cases/docstrings used gold entity names of 20
  more items (F-036). Pushed history stays public, so those items are no longer a clean held-out test.
- **Rule (mechanical, `scripts/check_test_exposure.py`):** an item is exposed if any sentence (>= 20 chars) or gold entity
  name (>= 4 chars) appears in any file of any commit or in the publishable tree. Exposed: 24 items. They are excluded by id
  in `load_eval_docs`, so RE-Verify, Opus and every re-score use the same 76 items. The test file itself is unchanged
  (sha256 86efe21d...).
- **Decided before any real test-set evaluation** (only the CPU rehearsal's toy model ran on 3 items, F1 0.0), so it cannot
  favour any system. The full-100 number is not reported: 24 items are known to be contaminated.
- Ontology examples (in the Opus prompt) also put ch-074's answers in front of Opus, and "YouTube is a subsidiary of Google"
  sat next to abstention items about Google/YouTube. All examples now use entities found in no evaluation set
  (`test_f036_examples_never_use_entities_from_evaluation_sets`). The data build is unaffected (hashes unchanged).
- Before every push: `python scripts/check_test_exposure.py` must pass. If a future push exposes more items, rerun it
  with `--write` before any final-test run, never after.


## D-027 Paid Colab GPUs (L4/A100) may run the remaining stages; only speed may change (2026-11-24)
- **Why:** the owner now has a Colab paid plan. L4 (~22 GB) or A100 (40/80 GB) GPUs and High-RAM runtimes may run any GPU
  stage, possibly alternating with free T4 sessions on the same progress.
- **What adapts:** the generation batch of teacher labeling and top-k logits (x2 on >= 20 GB, x4 on >= 35 GB GPU memory,
  `gen_scale`). Same documents, prompts, sampling settings and fp16 teacher weights on every GPU; top-k now halves its
  batch on out-of-memory and the rows are identical (`test_topk_out_of_memory_halves_the_batch_with_identical_rows`).
- **What is fixed:** distillation training uses the student baseline's precision on every GPU (fp32 weights, fp16
  autocast; `overrides` in both distill configs). Otherwise L4/A100 would pick bf16, so a distilled student would differ
  from the baseline in precision as well as in training data, and a run resumed on another GPU type would switch
  precision halfway. Micro-batch still adapts to GPU memory with a constant effective batch (as the OOM back-off already
  does). Dev-evaluation batch sizes are unchanged. The dev sets, gates, selection rule and frozen test are unchanged.
- CPU stages (14-17) keep `threads: 2`, so the reported CPU latency is measured the same way on any runtime.

## D-028 Untuned Qwen 0.6B-2B baselines, pre-registered after RE-Verify's Re-DocRED test run (2026-11-25)
- **Question (owner):** would an untuned Qwen model of 0.6B-2B parameters beat RE-Verify?
- **Fixed in `configs/baselines_qwen.yaml` before any run:** Qwen3-0.6B, Qwen3-1.7B (no thinking), Qwen2.5-1.5B-Instruct;
  full prompt (definitions + one example, as Opus gets), fp16 on a GPU, 768 new tokens, same verifier, same dev subsets
  and the same frozen test sets, same claim rule (`report.verdict`).
- **Test-set use is safe:** baselines touch the test sets only after RE-Verify's final test is done (`planned_sets`),
  and nothing about RE-Verify changes afterwards. EXP-002 already measured untuned Qwen3-0.6B at Re-DocRED dev F1 0.000
  (40 docs, GGUF); this repeats it on the full dev subsets and the test, and adds the 1.5B/1.7B models.
- Run: notebook cell 9 (`RUN_BASELINES = True`) or `python -m reverify.pipeline baselines ...` on any GPU.

## D-029 Deployed runtime: sentence windows for long documents, chosen on dev data only (2026-11-26)
- **Why:** on the Re-DocRED final test, 21.2% of answers were cut off at 512 tokens (parse_ok 0.788); a cut-off answer
  loses every relation after the cut. The frozen test result stays as recorded and is never re-run (protocol).
- **What:** `reverify.engine.Engine`, mode `auto`: a document that fits n_ctx=2048 and finishes is read exactly as in
  the final test; otherwise it is read in 8-sentence windows (overlap 2; documents of ≤ 8 sentences in halves),
  evidence ids are mapped back, duplicates merged, then the same verifier runs. The CLI, local server, demo Space and
  the evaluation all use this one class.
- **Decision rule (pre-registered, dev only):** `auto` is deployed if its mean selection F1 (redocred_dev:150,
  challenge_dev_v1) is not lower than `plain` and its unsupported rate on redocred_dev is not worse by more than 0.02.
- **Held-out measurement:** the 349 Re-DocRED dev documents outside the seeded 150-doc subset were never used for any
  decision (`redocred_dev_holdout`). Both runtimes and the untuned Qwen baselines (D-028 amendment, before any baseline
  run) are measured there, so the deployed configuration has an honest held-out number. It is not called the final test.
- RAM: peak resident memory is recorded for every llama.cpp run (`meta.peak_rss_mb`).

## D-030 CPU head-to-head with the Qwen baselines; opt-in low-RAM KV cache; Opus paused (2026-11-26)
- **Owner request:** run on CPU, use less RAM and be faster than Qwen 0.6B-2B; no Opus comparison for now.
- **Opus paused:** `RUN_OPUS` stays False; the report says Opus is not part of this phase. Nothing about Opus is claimed.
- **CPU head-to-head (`configs/baselines_qwen.yaml` `cpu_bench`, fixed before any run):** RE-Verify as deployed (the
  `runtime` stage's choice, short prompt) and the three untuned Qwen models (full prompt, no thinking for Qwen3), every
  one a q4_k_m GGUF converted at the same pinned llama.cpp commit, llama.cpp, 2 threads, greedy, no grammar, at most
  512 output tokens, on the same 50 seeded held-out Re-DocRED dev documents (never a test set), one process each.
  Speed claim only if the paired-bootstrap CI95 of the mean per-doc latency difference is entirely above 0; peak RAM
  reported as measured; F1 on 50 documents is supporting evidence (the GPU baselines remain the accuracy comparison).
- **Low-RAM option:** `--kv-cache q8_0` (flash attention + q8_0 K/V cache). Measured locally on an untuned Qwen3-0.6B
  GGUF: peak memory −~100 MB at n_ctx 2048, but greedy outputs changed on 3/3 test texts. So it is opt-in, never the
  default and never the tested configuration; its accuracy is measured as one row of the CPU head-to-head.
- **Rejected:** prompt-lookup speculative decoding. In llama-cpp-python 0.3.36 it forces `logits_all` (an
  n_ctx × 151,936 float array, >1 GB at n_ctx 2048) and crashed with a shape error in a local test.
- **Claim-rule clarification (before any baseline run):** a competitor that makes no predictions on a set has no
  unsupported rate (0/0, stored as 0); condition 2 does not apply to it (`report.verdict(other_pred=0)`). With one or
  more predictions the rule is unchanged. Without this, a silent baseline would block every verdict at any F1 gap.
- **No promise of the outcome:** each set is reported with its verdict, including "not demonstrated" or "Qwen better".

## D-031 Release format for v1.0 (2026-11-26)
- **Results that allow it:** CPU head-to-head (D-030): claim rule met against all three untuned Qwen models (F1 0.414
  vs 0.000 / 0.054 / 0.000), lower peak RAM than each, faster than Qwen3-1.7B and Qwen2.5-1.5B; speed vs Qwen3-0.6B
  not demonstrated (mean 20.0 vs 20.6 s). The q8_0 KV-cache option measured worse (F1 0.344, slower): not recommended.
- **One model repo:** tested `reverify-q4_k_m.gguf` + q5_k_m / q8_0 (the other sizes that passed the export rule,
  rebuilt by the same export procedure) + merged fp16 safetensors for `transformers` + `adapter/` + `eval/*.json`.
  Engine.from_hub keeps working; `library_name: transformers`, GGUF files are detected by the Hub.
- **model-index** only from the FINAL_* runs (the frozen test). The untuned-Qwen tables are copied from the report,
  verdicts included; the card claims nothing beyond them. Opus: "not part of this release".
- **Order:** cell 9 (GPU baselines incl. test sets) → GitHub push + tag v1.0.0 → private HF publish → review gate →
  public. Plan: docs/LAUNCH_PLAN.md.

## D-032 Untuned Qwen3-4B added; tokens/s measured (2026-11-27, before any Qwen3-4B run)
- **Owner question:** does RE-Verify beat Qwen 0.6B *and* 4B, and how many tokens/s does it reach on a CPU?
- **Already measured (cell 9, D-028):** RE-Verify won every set against all three untuned 0.6B-1.7B models: dev
  (3 sets), held-out (349 docs) and the frozen test (Re-DocRED 500, challenge_v1 76); 15/15 cells "claim rule met".
- **Amendment:** `Qwen/Qwen3-4B` (untuned, no-think) appended to `configs/baselines_qwen.yaml` with the same prompt,
  decoding, sets and claim rule; batch 4 (memory only; greedy outputs do not depend on it). The existing rows and their
  results are unchanged. It also enters the CPU head-to-head (q4_k_m, 2 threads, 50 held-out docs).
- **Our own fine-tuned Qwen3-4B teacher is not a baseline:** it is better than RE-Verify on dev (selection F1 0.660
  vs 0.568) and RE-Verify is distilled from it. It is reported as the accuracy ceiling, never as "beaten".
- **Tokens/s:** `reverify/speed.py` reads llama.cpp's own counters (prompt reading vs answer writing separately) on one
  fixed synthetic text, the same for every model; results in `results/speed/` (not `results/runs/`), a column in the
  CPU table, and in `re-verify bench`. Reported as measured; no speed target is promised.
- **Not adopted (owner targets that conflict with each other or with physics, see the reply of 2026-11-27):** a 2B
  model in 300 MB (needs ~1.2 bits/weight); 500 written tokens/s on any CPU (memory-bandwidth bound: a 400 MB model
  on 2 threads writes tens of tokens/s); "best in reasoning and math" (a different task with different training data
  and benchmarks; RE-Verify is a relation extractor). The q4_0 file (382 MB) already failed the export rule.

## D-033 Public model name: BHIMM (2026-11-27, owner)
- **Model** (Hub repo, card title, demo, GGUF files) is called **BHIMM**: `<HF_USER>/BHIMM-0.6B`, Space
  `<HF_USER>/BHIMM-demo`, files `BHIMM-0.6B-Q4_K_M.gguf` / `-Q5_K_M` / `-Q8_0`. The size suffix follows the base model
  (Qwen3-0.6B) so nobody mistakes it for a larger model.
- **Renamed, not changed:** `publish_hf.published_name()` only renames the tested `reverify-q4_k_m.gguf` at upload;
  the bytes are identical, so every measured number still applies. `Engine.DEFAULT_GGUF` follows the new name.
- **Unchanged:** the code (`reverify` package, `re-verify` CLI, GitHub repo, internal run ids, the pipeline report).
  The card says "built with the RE-Verify pipeline", like a model named differently from its training code.
- Hub search on 2026-11-27: no model named BHIMM. Note: "BHIM" is an existing Indian payments brand (NPCI); the
  owner should check the name for trademark conflicts before a public launch.

## D-034 BHIMM family: BHIMM-4B release track; owner targets that are not adopted (2026-11-28, owner + analysis)
- **Owner request:** "BHIMM, India's smallest open-source LLM"; BHIMM-0.6B to beat Qwen 4B and BHIMM-4B to beat
  "Qwen 40B" in intelligence and reasoning; both at 500+ tokens/s on any CPU.
- **Adopted - BHIMM-4B:** the stage-3 teacher (`EXP-T1-qwen3-4b-qlora-r16`: Qwen3-4B + LoRA, our data) becomes its
  own release, `<HF_USER>/BHIMM-4B` (files `BHIMM-4B-Q4_K_M.gguf`, `-Q8_0`). Pre-registered today in
  `configs/bhimm4b.yaml`, before it or any competitor ran on held-out or test data: held-out (349 docs) and frozen test
  sets, transformers fp16, its training prompt; competitor **untuned Qwen3-32B** (the largest dense Qwen3; there is
  no Qwen 40B), 4-bit NF4 on one >=22 GB GPU, full prompt, 768 tokens; the D-032 untuned Qwen3-4B runs are reused.
  Same claim rule. GGUF: q4_k_m is primary only if its CPU F1 on challenge_dev_v1 keeps 98% of fp16, else q8_0.
  Command `python -m reverify.pipeline bhimm4b`, notebook cell 11.
- **Wording adopted:** "BHIMM, an open-source model family built in India". Every comparison is stated as
  task-specific (evidence-grounded relation extraction).
- **Not adopted, and why:**
  - "India's smallest LLM": not true and not checkable (many smaller open models exist, e.g. 135M-parameter ones), and
    BHIMM is a task model, not a general LLM. No superlative goes into a card (a test checks for it).
  - "beats Qwen 4B / 32B in intelligence and reasoning": general intelligence and reasoning are different tasks with
    different benchmarks and training data. Only the task comparison is measured; the 0.6B result against untuned
    Qwen3-4B is already known (Re-DocRED test better, challenge_v1 not demonstrated, D-032).
  - "500 tokens/s on any CPU": writing speed is bound by memory bandwidth. Measured at 2 threads: 0.6B q4_k_m
    writes 21.1 tok/s, 4B 4.6 tok/s; on an 8-thread laptop the 0.6B writes about 33 tok/s. Reading (prefill) is
    already 172 tok/s at 2 threads and scales with cores. The number is reported as measured; no target is promised.
  - Prompt-lookup speculative decoding (llama-cpp-python `LlamaPromptLookupDecoding`, 10 tokens), measured locally
    2026-11-28 on a 4-bit Qwen3-0.6B: writing 13-19 tok/s vs 18-20 at 2 threads and 11-14 vs 24-33 at 8 threads, its
    greedy output differed from plain decoding, and it needs `logits_all` (about 1.2 GB more RAM at n_ctx 2048).
    Slower, different and heavier: not adopted.

## D-035 BHIMM-4B = Qwen3-4B distilled from a fine-tuned Qwen3-32B; low-RAM preset (2026-11-28, owner approved the plan)
- **Replaces the BHIMM-4B track of D-034** (releasing the stage-3 Qwen3-4B teacher as-is). It never ran; its module,
  config and notebook cell are removed. D-034's "not adopted" list stays valid.
- **Owner choices:** teacher Qwen3-32B (stronger, slower); L4 and A100 available.
- **Method:** the same 18 stages, profile `configs/pipeline_bhimm4b.yaml` (`profile: bhimm4b`), in its own private
  state repo (`<HF_USER>/bhimm-4b-state`). Student baseline EXP-B4S (Qwen3-4B LoRA, gold data); teacher EXP-T2 (Qwen3-32B
  QLoRA, A100 only: `gpu_min_gb`); gate T: teacher >= student + 3 F1 points on dev, otherwise no distillation;
  silver labels from the 32B teacher (4 samples, >= 3 votes, gate Q precision >= 0.80); EXP-B4D1 (sequence KD) and
  EXP-B4D2 (top-32 logit KD). The 32B teacher runs in 4-bit NF4 for dev runs, labels and logits (`teacher_quant4`).
- **Hallucination gate (new, 4B only):** a distilled student is selected only if it is >= 1 F1 point better on dev AND
  its unsupported rate on Re-DocRED dev is not higher than the baseline student's (`gates.max_unsup_increase: 0.0`).
- **Comparison, pre-registered now in `configs/baselines_bhimm4b.yaml`, before any of these models ran here:** untuned
  Qwen3-32B (4-bit NF4, full prompt, 768 tokens; >= 22 GB GPU) and untuned Qwen3-4B; dev, held-out (349 docs) and the
  frozen test sets (after BHIMM-4B's own final test); same claim rule. Same dev subsets, test sets and scorer as
  BHIMM-0.6B. The fine-tuned 32B teacher is the ceiling, reported, never claimed as beaten unless the rule says so.
- **Isolation:** one working folder serves one profile (`check_workdir`, marker `results/.profile`); the 4B top-k
  shards use their own path. File names published as `BHIMM-4B-*.gguf` (`publish.file_prefix`).
- **Low-RAM preset** (`re-verify ... --low-ram`, `reverify.engine.LOW_RAM`): n_ctx 1024 (long documents in windows),
  n_batch 128, q8_0 KV cache. Measured locally on a 4-bit Qwen3-0.6B, 2 threads: peak RAM 1182 -> 756 MB, 64 written
  tokens 3.7 -> 4.8 s. Opt-in only; measured as its own row in the 4B CPU head-to-head (`low_ram_preset`). The model
  file is memory-mapped (llama.cpp default); that is already the "direct RAM access" available on a CPU.
- **Not promised (unchanged from D-034):** beating Qwen3-32B in general reasoning, math or intelligence; a 4B model in
  400 MB (a 4B GGUF is ~2-2.5 GB); 500 written tokens/s on a CPU; beating every benchmark.

## D-036 Activation sparsity ("only active neurons are read from RAM"): Phase 0 built, later phases gated (2026-11-28)
- **Owner idea:** read only active neurons from RAM to raise tokens/s. Real research (Deja Vu, PowerInfer, LLM in a
  flash, CATS, TEAL, ProSparse/TurboSparse). Plan: docs/SPARSITY_PLAN.md.
- **Ceiling (architecture, `reverify.sparsity.speed_ceiling`):** the vocabulary projection is read in full every token
  (26% of BHIMM-0.6B's weight reads, 10% of BHIMM-4B's). At 50% skipped: at most 1.59x (0.6B) and 1.82x (4B). BHIMM-4B
  would need 94.3% of all decoder reads skipped to read as little as BHIMM-0.6B: not claimed, not planned.
- **Phase 0 (built):** `python -m reverify.pipeline sparsity` / notebook cell 11. TEAL-style magnitude thresholds per
  decoder linear layer, calibrated on 64 `redocred_train_clean` docs (never dev/test), levels 25/40/50%, evaluated on
  the dev sets only (run ids `SPARSE<level>_<tag>__<set>`). It simulates accuracy; it makes nothing faster.
- **Gate (fixed now, before any run):** a level passes if mean selection F1 drops by <= 0.01 and the Re-DocRED dev
  unsupported rate rises by <= 0.01. Phase 1 (CPU sparse kernel) starts only if a level passes; Phase 2 (runtime) only
  if the kernel is >= 1.3x per FFN layer; release only as an opt-in file measured on held-out data.

## D-037 BHIMM-0.6B v1.1: keep Qwen3-0.6B's reasoning with self-distilled general data (2026-12-13, owner approved the plan)
- **Why (step 1, `scripts/general_eval.py`, Q4_K_M GGUF on CPU, public test items):** BHIMM-0.6B (EXP-D1) vs
  Qwen3-0.6B: GSM8K 0.38 vs 0.68 on 50 items (15 solved only by Qwen, 0 only by BHIMM); ARC-Challenge 0.40 vs 0.43 on
  150 (within noise); same speed; one looping Hindi answer. The RE-only adapter lost multi-step reasoning.
- **Owner goal:** BHIMM-0.6B should match Qwen3-0.6B's speed, reasoning and general ability while keeping relation
  extraction. Pretraining from scratch is not planned (no compute for a model that would beat Qwen3-0.6B).
- **Recipe (v1.1, `EXP-V11-qwen3-06b-mix`):** the EXP-D1 recipe plus general data written by Qwen3-0.6B itself
  (`reverify.distill.selfgen`): 1,600 GSM8K *train* problems in thinking mode, kept only if the boxed answer is right;
  1,600 Alpaca-cleaned prompts (its responses are not used), 25% thinking on. Unfinished, badly formatted and looping
  answers are dropped. seq_len 2048 for the thinking answers. No other model's outputs (D-020 unchanged).
- **Acceptance check (fixed now, before any v1.1 result; `scripts/v11_check.py`, transformers on GPU):**
  GSM8K (200 test items) and ARC-Challenge (200 test items), both disjoint from the step-1 items, base vs v1.1:
  v1.1 >= base - 0.05 on each. RE: selection score (mean B micro F1, redocred_dev:150 + challenge_dev_v1:all) of
  v1.1 >= EXP-D1 - 0.01 on the same run. All three pass -> v1.1 replaces EXP-D1 as BHIMM-0.6B (export, then publish).
  Otherwise EXP-D1 stays and any change to the mix is chosen on dev data only. challenge_v1 is not used.
- **Release (added 2026-12-14, before any v1.1 result):** on PASS, `notebooks/BHIMM_v1_1_Colab.ipynb` exports GGUF
  Q4_K_M + Q8_0 (`scripts/release_v11.py`), measures both with llama.cpp on the CPU (challenge_dev_v1 + synthetic_dev:100,
  deployed `auto` runtime; Q4_K_M is recommended only if it keeps >= 98% of the transformers dev score, else Q8_0),
  and publishes merged fp16 weights, both GGUFs, the adapter, `eval/` and a model card to `<user>/BHIMM-0.6B` in one
  commit. The card reports only these dev/check numbers; it makes no frozen-test claim. Publishing is refused into a
  repo that holds progress files (ws/, state/, private/, challenge_v1).
- **Model name vs progress repo (added 2026-12-14, owner: "Model Name should Be BHIMM-0.6B"):** the old progress repo
  `re-verify-state` had been renamed to `BHIMM-0.6B` and is public, with the private test set inside. The model keeps
  the name `BHIMM-0.6B`. On PASS, the publish step first copies every progress file to the new private
  `<user>/bhimm-0.6b-progress` and checks it file by file (size). It then deletes the files from `BHIMM-0.6B` and
  squashes that repo's history, and only then uploads the model. An interrupted run resumes safely; nothing is deleted
  until the copy is complete. `RE_Verify_Colab.ipynb` now defaults to `bhimm-0.6b-progress`, because the old name
  redirects to the model repo.

## D-038 BHIMM-0.6B v1.2: same check, 1,000 general answers instead of ~2,500 (2026-12-16, owner approved)
- **v1.1 result (EXP-V11, `results/v11_check/verdict.json`, 2026-12-15):** GSM8K 0.745 vs Qwen3-0.6B 0.700 (PASS),
  ARC 0.520 vs 0.505 (PASS), RE dev selection score 0.519 vs EXP-D1 0.5686 (FAIL: -5.0 points, limit -1.0; Re-DocRED
  dev 0.296 vs 0.345, challenge dev 0.742 vs 0.792). FAIL: v1.1 is not published; EXP-D1 stays BHIMM-0.6B.
- **v1.2 (`EXP-V12-qwen3-06b-mix1k`, `configs/train_bhimm_v12_mix.yaml`):** one change only, chosen from the dev
  result above: `general_selfgen_train: 1000` (a seeded random sample of the same kept answers) instead of all 2,500,
  so relation extraction keeps more weight. v1.1 had 25 points of margin on GSM8K, so some general data can be given up.
- **Unchanged:** the D-037 pass rules and tolerances, the check items, the base/EXP-D1 results (reused, not re-run),
  export and publish steps. The frozen test sets are not used. If v1.2 fails, the next change is again chosen on dev
  data only (options noted: a short RE-only second stage; loss weighting).
- **Code:** `scripts/candidate.py` names each candidate (v11, v12); `BHIMM_CANDIDATE` selects it for
  `scripts/v11_check.py` and `scripts/release_v11.py`; the notebook setting is `CANDIDATE` (default `v12`). v1.1's
  files keep their names (`verdict.json`); v1.2 writes `verdict_v12.json`, `V11CHECK-v12__*`, `exports/v12_release`.
