# Experiment log

Machine for all local runs: AMD Ryzen 3 7320U (4C/8T), 7.3 GB RAM (~0.7 GB available), Windows 11, llama-cpp-python 0.3.20, 4 threads. Raw outputs are in `results/raw_outputs/`, scores in `results/runs/`.

---
## EXP-001 Data pipeline v1 (data-v1) — 2026-11-20 — DONE
- **Hypothesis:** Re-DocRED mapped to ontology v0.1 gives enough explicit business-relation supervision; templates fill relations missing from it.
- **Result:** `data/processed/DATASET_REPORT.json`.

  | Split | Docs | Explicit triples (ontology v0.1) |
  |---|---|---|
  | Re-DocRED train | 3,053 | ≈6,100 |
  | Re-DocRED dev | 499 | — |
  | Re-DocRED test | 500 | — |
  | Synthetic train | 3,000 | 4,399 (409 abstain docs) |
  | Synthetic dev | 300 | — |

  - 0 invalid spans, 0 dangling entities, 0 duplicate triples.
  - **Leakage:** train→test 0 near-duplicates; all train→challenge 0 shared sentences; one train→dev duplicate removed (F-003).
- **Decisions triggered:** D-005 (LOCATED_IN was 71% of mapped triples) and D-008.

---
## EXP-002 Gate 2 baselines: untuned base models, one-shot prompt, no grammar — 2026-11-20 — DONE
- **Setup:** full definitions prompt + one-shot example, greedy decoding, max 384 new tokens. Fixed seeded subsets of 40 docs per dataset. Runs: `base_*`.
- **Smoke tests (8 docs, not kept):** zero-shot with grammar → always empty; one-shot with grammar → 40.2 s/doc (vs 9.5 s without) → D-010.

| Model (file) | Data | Arch | P | R | Micro F1 [95% CI] | Unsupported | Abst. acc | Mean latency | Trunc. |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B Q4_0 (428 MB) | Re-DocRED dev | A | .002 | .014 | .004 [0, .011] | .998 | 0.0 | 12.2 s | 75% |
| | | B | .016 | .014 | .015 [0, .054] | .984 | 0.4 | | |
| | synthetic dev | A | .008 | .047 | .014 [0, .033] | .992 | 0.0 | 6.6 s | 48% |
| | | B | .045 | .047 | .046 [0, .099] | .955 | 0.25 | | |
| | | B+ | .064 | .047 | .054 [0, .112] | .936 | 0.5 | | |
| Qwen3-0.6B Q8_0 (639 MB) | Re-DocRED dev | A | .000 | .000 | .000 | 1.000 | 0.95 | 15.4 s | 15% |
| | | B | — | .000 | .000 | — (all dropped) | 1.0 | | |
| | synthetic dev | A | .165 | .328 | .220 [.126, .310] | .835 | 0.0 | 7.1 s | 15% |
| | | B | .250 | .328 | .284 [.184, .398] | .750 | 0.0 | | |
| | | B+ | .356 | .328 | **.342 [.220, .465]** | .644 | 0.75 | | |

- **Findings:**
  1. Untuned ≤0.6B models cannot do the task; Re-DocRED F1 ≈ 0.
  2. The dominant error is `fp_unresolved_entity`: argument strings that aren't real entities (e.g. "In 2000", "120 million").
  3. Neither the verifier (B) nor the hedge filter (B+) lost a single true positive in any run, while precision rose up to 2×. Early, low-n evidence for Gate 5; must be re-measured on fine-tuned models.
  4. Qwen3-0.6B > Qwen2.5-0.5B untuned on synthetic, but this says little about fine-tuned ranking (D-013 pending EXP-004/005).
- **Decision:** proceed to SFT (Gate 3).

---
## EXP-003 Gate 3 CPU pilot: SmolLM2-135M LoRA r8, 40 steps, interrupt + resume — 2026-11-20 — DONE (mechanics PASS; model quality FAIL, as expected)
- **Purpose:** prove mechanics (data → masked loss → eval → checkpoint → crash → resume from persistent mirror), not model quality.
- **Config:** `configs/train_pilot_cpu.yaml`. 395/450 train and 44/50 eval examples fit 512 tokens (the rest are dropped, never truncated). 2.44M trainable params (1.78%).
- **Session 1** (`--stop-after-steps 20`), 675 s wall, ~30 s/step on CPU:
  - Train loss 2.01 (step 5) → 1.34 (step 10) → 0.88 (step 20). Eval loss at step 20: **0.702**.
  - Checkpoints 10 and 20 manifest-verified (sha256) and mirrored to `checkpoints_sync/`.
- **Session 2:** local `checkpoints/pilot_cpu/` deleted to simulate a wiped notebook disk, then `--resume auto`, 655 s wall.
  - Found the newest verified checkpoint (step 20) in the mirror, copied it back, and resumed.
  - The LR continued mid-cosine (1.24e-4 at step 25; no warmup restart). Log history holds both sessions.
  - Train loss 0.63 (step 25) → 0.46 (step 40). **Eval loss 0.702 → 0.506.** Final adapter saved and mirrored.
- **Functional check** (`scripts/eval_hf_adapter.py`; 30 synthetic dev docs; same short prompt for both; greedy decoding; 256 max new tokens):

  | | schema prefix | 1st subject is a text span | 1st label in ontology | truncated | micro F1 (A/B/B+) |
  |---|---|---|---|---|---|
  | SmolLM2-135M base | 0/30 | 0/30 | 0/30 | 1/30 | 0 / 0 / 0 |
  | + pilot LoRA (40 steps) | 30/30 | 28/30 | 18/30 | **30/30** | 0 / 0 / 0 |

- **Conclusion:** the pipeline transmits signal end to end (format and grounding learned from ~160 examples). Termination and relation semantics are not learned: outputs loop on repeated keys. One observed hard-negative failure: "abandoned its bid" → ACQUIRED. A 135M model at 40 steps proves nothing about final quality; real runs need the GPU (EXP-004+).
- **Follow-ups:**
  1. Add a repetition guard to decoding (llama.cpp `repeat_penalty` or stop at the closing `]}`). To be measured on a trained model, not assumed.
  2. Watch termination rate as a first-class metric in EXP-004.

---
## Code review re-score — 2026-11-20 — DONE
- After F-006 to F-009 (grounding, parser sanitization, lenient unique matching), every saved run was re-scored from its raw outputs with `scripts/rescore.py`. No model was re-run.
- **Changes:** at most +0.002 micro F1. Qwen3-0.6B synthetic dev is now A 0.220 / B 0.286 / B+ 0.344; Qwen2.5-0.5B synthetic dev B 0.047 / B+ 0.055. All others unchanged.
- **Conclusions of EXP-002/003 unchanged.** Previous values are kept inside each run file as `previous_scores`.

## Quantization check — 2026-11-20 — DONE
- `python -m reverify.export --quantize-only models/Qwen3-0.6B-Q8_0.gguf --quants q4_0` → 381.6 MB, loads and generates in llama-cpp-python 0.3.20.
- This is a size measurement only. Accuracy after quantization must come from a fine-tuned model (Gate 6). Re-quantizing from Q8_0 loses slightly more than quantizing from f16, which is what the export path does for trained models.

## Planned
- **EXP-004** Qwen2.5-0.5B LoRA r16 (data-v1.1), Kaggle T4.
- **EXP-005** Qwen3-0.6B LoRA r16 (data-v1.1).
- **EXP-006** Qwen2.5-1.5B (optional, accuracy-first).
- **EXP-007** best of 004/005 with `redocred_train` instead of `redocred_train_clean`: ablation for D-013.

## EXP-008 Full pipeline rehearsal on CPU (profile cpu_smoke, SmolLM2-135M as student and teacher) — 2026-11-20 — DONE
- **Purpose:** prove the wiring of all 17 stages with real models, real streamed corpus, real training and evaluation code. Toy sizes, so all F1 = 0 by design. This proves nothing about quality.
- **Run 1:** all stages reached a terminal state, exit 0.
  - Gate Q correctly failed (the toy labeler produced no relations), so distillation was skipped and the baseline was selected.
  - Final test done; opus/publish "off"; export disabled in this profile.
- **Run 2** (stages from silver_gate onward reset, `force_distill`):
  - top-k: 4 shards, 18 docs.
  - distill_seq loss 2.66; distill_kd loss 4.69 (CE + KD; finite); **KD alignment: 0 missing, 0 misaligned**.
  - distill_dev evaluated both; select compared all 3 candidates.
- **Not exercised locally:** GGUF conversion inside `export` (needs a llama.cpp checkout), the HfApi network calls (covered by fake-hub tests), Opus, publish, and anything T4-specific (memory, speed, Qwen3 fp16 numerics).

## EXP-005 Student baseline: Qwen3-0.6B LoRA r16 on Colab T4 — 2026-11-21 — DONE (stage student_sft/student_dev)
- Data data-v1.1 (redocred_train_clean + synthetic_train), 2 epochs, fp32 weights + fp16 autocast, micro 2 x accum 8.
- Training 48.2 min. Selected adapter: best_adapter (lowest eval loss).
- Dev micro F1, pipeline B (verifier), with 95% bootstrap CI: redocred_dev (n=150) 0.333 [0.27, 0.40];
  challenge_dev_v1 (n=56) 0.742 [0.61, 0.84]; synthetic_dev (n=100) 0.980 [0.96, 0.99].
  Selection mean (redocred_dev, challenge_dev_v1) **0.5376**; B+ (hedge filter) 0.5408.
- Source: report generated by the pipeline (state repo ws/results/runs/EXP-005-qwen3-06b-lora-r16__*.json).

## EXP-T1 Teacher: Qwen3-4B QLoRA r16 on Colab T4 — 2026-11-22 — DONE (stage teacher_sft/teacher_dev)
- 4-bit NF4 base, paged 8-bit AdamW, same data and epochs as EXP-005. Training 233.9 min (several sessions).
- Dev micro F1, pipeline B: redocred_dev 0.415 [0.34, 0.48]; challenge_dev_v1 0.906 [0.84, 0.96]; synthetic_dev 0.980.
  Selection mean **0.6603** (B+ 0.6490).
- **Gate T (teacher margin >= 0.03): PASS** (0.6603 vs 0.5376, +0.123). Distillation proceeds.
- Observation: synthetic_dev is saturated for both (0.98); it does not separate models and is not a selection set.
  Re-DocRED dev stays low for both (DocRED-style documents, many implicit relations), the main room for improvement.

## EXP-D0 Corpus for distillation — 2026-11-22 — DONE (stage corpus): 7,754 documents (Wikipedia + EDGAR), 4.4 min.

## Silver labeling (stage silver_label) — 2026-11-23 — FAILED once, fixed (F-040), to be resumed on a T4.


## Stages 8-15 (Colab L4 + High-RAM, 2026-11-24) — DONE
- silver_label 337.8 min, 156 chunks; Gate Q precision 0.901 (recall 0.294) at 3/4 votes → PASS; 5,078 silver docs.
- topk 16.8 min (11 shards). EXP-D1 seq-KD 55.5 min, EXP-D2 logit-KD 59.2 min (fp16 pinned, D-027).
- Dev selection F1 (mean of redocred_dev:150 and challenge_dev_v1): EXP-005 0.5376, **EXP-D1 0.5684**, EXP-D2 0.5541
  → EXP-D1 selected (+3.1 points ≥ 1-point rule), pipeline B.
- Export: q4_0 381.6 MB F1 0.860 (< 98% of 0.886 → rejected), **q4_k_m 396.7 MB F1 0.886** (chosen), q5_k_m 444.4 MB
  0.896, q8_0 639.4 MB 0.876.
- Final test, Re-DocRED part (500 docs, q4_k_m, 2 CPU threads): B micro F1 **0.334** (P 0.385, R 0.294), unsupported
  0.615, parse_ok 0.788, **truncated 21.2%** at 512 tokens, mean 7.7 s / p50 2.2 s per doc. Recorded as is; the
  challenge_v1 part waits for the private file. Truncation is the largest error source → v2 item (HEALTHCARE_PLAN §3.6),
  to be measured on dev and a new held-out test, never on this one.

## EXP-B1 Untuned Qwen baselines (D-028) — DONE 2026-11-26 (result below)

## Final test, challenge_v1 part (76 items, q4_k_m, 2 CPU threads) — 2026-11-25 — DONE
B micro F1 **0.790** [0.703, 0.867], unsupported 0.130, evidence F1 0.972, abstention acc. 0.973, mean 1.43 s/doc.

## EXP-R1 Deployed runtime plain vs auto (stage `runtime`, D-029) — 2026-11-26 — DONE
- Dev decision: selection F1 plain 0.5584 vs **auto 0.577**; unsupported (redocred_dev) 0.6246 vs 0.5684 → `auto`.
- Held-out (349 docs): plain F1 0.363, cut off 28.6%, p50 6.45 s, peak RAM 1354 MB; **auto F1 0.368**, cut off
  11.8%, p50 6.48 s, peak RAM 1206 MB.

## EXP-R1 (plan, as pre-registered)
Dev decision on redocred_dev:150 + challenge_dev_v1 (+ synthetic_dev reported); both modes then on
redocred_dev_holdout (349 docs). q4_k_m, 2 CPU threads. Peak RAM recorded.

## EXP-B2 CPU head-to-head vs untuned Qwen (D-030) — PLANNED
50 seeded held-out Re-DocRED dev docs; RE-Verify as deployed (+ opt-in q8_0 KV cache row) and Qwen3-0.6B, Qwen3-1.7B,
Qwen2.5-1.5B-Instruct, all q4_k_m GGUF, llama.cpp, 2 threads, ≤ 512 output tokens. Notebook cell 10 (`RUN_CPU_BENCH`).
- Local plumbing check (2026-11-26, Windows CPU, 2 docs, stand-in models; numbers not results): base-model → GGUF →
  q4_k_m conversion at the pinned llama.cpp commit, per-process peak RAM, report table and bootstrap verdicts all work.
- Local speed-option probe (untuned Qwen3-0.6B Q8_0, 3 invented texts): q8_0 KV cache peak 849 vs 946 MB, outputs
  changed 3/3; flash attention alone changed 1/3; prompt-lookup speculative decoding crashed (llama-cpp-python 0.3.36).

## EXP-B2 result — 2026-11-26 — DONE (Colab CPU, 2 threads, 50 held-out docs, q4_k_m)
| System | GGUF | Peak RAM | Mean / p50 latency | Micro F1 (B) | Verdict vs RE-Verify |
|---|---|---|---|---|---|
| RE-Verify EXP-D1 (auto, f16 KV) | 397 MB | 1127 MB | 20.0 / 6.6 s | **0.414** | — |
| RE-Verify, q8_0 KV cache | 397 MB | 1001 MB | 29.1 / 12.7 s | 0.344 | slower (CI +4.8..+13.8 s) |
| Qwen3-0.6B untuned | 484 MB | 1379 MB | 20.6 / 21.6 s | 0.000 | F1: RE-Verify better; speed not demonstrated |
| Qwen3-1.7B untuned | 1282 MB | 2580 MB | 45.0 / 38.0 s | 0.054 | F1 better; RE-Verify faster |
| Qwen2.5-1.5B-Instruct untuned | 986 MB | 1918 MB | 37.5 / 34.4 s | 0.000 (0 verified predictions) | F1 better; RE-Verify faster |
- Qwen2.5-1.5B: every raw relation failed the verifier, so its pipeline-B rate is 0/0; the D-030 clarification applies.
- Qwen3-1.7B parsed only 48% of answers; Qwen2.5-1.5B hit the 512-token limit on 36% of documents.

## EXP-B1 result — 2026-11-26 — DONE (GPU fp16 baselines, full prompt, 768 tokens; same verifier)
Micro F1 (pipeline B). Every cell: paired-bootstrap Δ CI95 entirely above 0 → "RE-Verify BETTER (claim rule met)".
| Set | RE-Verify | Qwen3-0.6B | Qwen3-1.7B | Qwen2.5-1.5B-Instruct |
|---|---|---|---|---|
| redocred_dev (150) | 0.345 | 0.010 | 0.093 | 0.042 |
| challenge_dev_v1 | 0.792 | 0.274 | 0.490 | 0.314 |
| synthetic_dev (100) | 0.980 | 0.318 | 0.338 | 0.350 |
| redocred_dev_holdout (349, deployed auto) | 0.368 | 0.002 | 0.035 | 0.040 |
| **redocred_test (500, frozen)** | **0.334** | 0.000 | 0.043 | 0.053 |
| **challenge_v1 (76, frozen)** | **0.790** | 0.271 | 0.535 | 0.403 |
Closest gap: challenge_v1 vs Qwen3-1.7B, Δ +0.251 [+0.14, +0.36].

## EXP-B3 Untuned Qwen3-4B + tokens/s (D-032) — DONE 2026-11-26 (result below)
Same sets, prompt and rule as EXP-B1 (GPU, cell 9) and EXP-B2 (CPU, cell 10); finished runs are skipped. Reported
as measured, including "not demonstrated" or "Qwen better".

## EXP-B3 result — 2026-11-26 — DONE
GPU (fp16, full prompt, 768 tokens), micro F1 (B), RE-Verify vs untuned Qwen3-4B:
| Set | RE-Verify | Qwen3-4B | Δ CI95 | Verdict |
|---|---|---|---|---|
| redocred_dev (150) | 0.345 | 0.097 | +0.247 [+0.17, +0.32] | RE-Verify better |
| challenge_dev_v1 | 0.792 | 0.702 | +0.090 [-0.03, +0.23] | not demonstrated |
| synthetic_dev (100) | 0.980 | 0.742 | +0.237 [+0.18, +0.29] | RE-Verify better |
| redocred_dev_holdout (349) | 0.368 | 0.117 | +0.251 [+0.20, +0.30] | RE-Verify better |
| **redocred_test (500, frozen)** | **0.334** | 0.130 | +0.204 [+0.16, +0.24] | RE-Verify better |
| **challenge_v1 (76, frozen)** | **0.790** | 0.703 | +0.085 [-0.03, +0.21] | not demonstrated |

CPU (q4_k_m, 2 threads, 50 held-out docs): RE-Verify 397 MB / 1127 MB RAM / F1 0.414 vs Qwen3-4B 2497 MB / 4958 MB /
0.133 (claim rule met); mean latency 20.0 vs 19.5 s, not demonstrated (Qwen3-4B writes short answers: 50 tokens on
average, 56% parseable).
Tokens/s (read / write, fixed synthetic text): RE-Verify 172 / 21.1; q8_0 KV 135 / 16.1; Qwen3-0.6B 245 / 21.2;
Qwen3-1.7B 87 / 10.3; Qwen2.5-1.5B 96 / 11.9; Qwen3-4B 35 / 4.6. Writing speed is the same as the untuned 0.6B base
(same architecture); the reading-speed gap to it is one measurement on a shared Colab CPU, not a verdict.

## EXP-B4 BHIMM-4B vs untuned Qwen3-32B (D-034) — SUPERSEDED by EXP-B5 (D-035), never run
Pre-registered in `configs/bhimm4b.yaml` before any run on held-out or test data. Systems: BHIMM-4B
(`EXP-T1-qwen3-4b-qlora-r16`, fp16, short prompt, 512 tokens); untuned Qwen3-32B (NF4, full prompt, 768 tokens);
untuned Qwen3-4B (D-032 runs, reused). Sets: 349 held-out Re-DocRED dev docs, Re-DocRED test (500), challenge_v1 (76).
Claim rule unchanged. GGUF check: q4_k_m vs fp16 on challenge_dev_v1 (keep 98%). Tokens/s on 2 CPU threads.

## EXP-S1 Prompt-lookup speculative decoding — 2026-11-28 — REJECTED
Local laptop, 4-bit Qwen3-0.6B base GGUF, the `reverify.speed` text, 128 tokens, 3 runs each (tok/s written):
| Threads | Plain | Lookup (10) |
|---|---|---|
| 2 | 18.4 / 19.9 / 18.0 | 13.4 / 18.9 / 13.7 |
| 8 | 24.2 / 33.0 / 30.2 | 14.4 / 13.5 / 11.0 |
Output text differed from plain greedy decoding; needs `logits_all=True` (+~1.2 GB at n_ctx 2048). Not adopted (D-034).

## EXP-B5 BHIMM-4B: Qwen3-4B distilled from Qwen3-32B (D-035) — PLANNED 2026-11-28
Profile `configs/pipeline_bhimm4b.yaml`, state repo `<HF_USER>/bhimm-4b-state`. Runs: EXP-B4S (4B student baseline),
EXP-T2 (32B QLoRA teacher, A100), EXP-B4D1 / EXP-B4D2 (distilled 4B). Gates T, Q, distill gain, hallucination
(unsupported rate not higher than EXP-B4S). Comparison pre-registered in `configs/baselines_bhimm4b.yaml`.
Expected cost (estimate, not measured): teacher training 4-8 A100 hours; silver labels 15-30; top-k 3-6; students
3 x 2-4; CPU stages (export, final test, runtime) 10-20 h on a free CPU runtime.

## EXP-S2 Low-RAM settings — 2026-11-28 — local laptop, 4-bit Qwen3-0.6B base GGUF, 2 threads
| n_ctx | n_batch | KV cache | Peak RAM | 64 tokens |
|---|---|---|---|---|
| 4096 | 512 | f16 | 1182 MB | 3.7 s |
| 2048 | 512 | f16 | 960 MB | 3.7 s |
| 1024 | 512 | f16 | 845 MB | 3.3 s |
| 1024 | 128 | f16 | 815 MB | 3.4 s |
| 1024 | 128 | q8_0 | 756 MB | 4.8 s |
Adopted as the opt-in `--low-ram` preset (last row); accuracy to be measured on held-out data (D-035).

## EXP-SP0 Activation sparsity, accuracy cost (D-036) — PLANNED 2026-11-28
Selected model of each profile; levels 25/40/50%; thresholds from 64 redocred_train_clean docs; dev sets only.
Gate: mean selection F1 drop <= 0.01 and unsupported-rate rise <= 0.01. Ceiling (architecture): 1.59x / 1.82x at 50%.

## EXP-V11 BHIMM-0.6B v1.1, EXP-D1 recipe + 2,500 self-generated general answers (D-037) — 2026-12-15 — FAIL
- Step A data: GSM8K 1,112 kept (109 wrong, 377 unfinished, 2 looping); Alpaca 1,520 kept; 2,500 train / 132 dev;
  55.8% thinking answers in train.
- Check (transformers, T4; general items disjoint from step 1, n=200 each):

| | Qwen3-0.6B | EXP-D1 (v1.0) | EXP-V11 | rule | |
|---|---|---|---|---|---|
| GSM8K | 0.700 [0.633, 0.759] | 0.555 | 0.745 [0.680, 0.800] | >= base - 0.05 | PASS |
| ARC-Challenge | 0.505 [0.436, 0.574] | 0.455 | 0.520 [0.451, 0.588] | >= base - 0.05 | PASS |
| RE selection (Re-DocRED dev 150 + challenge dev) | – | 0.5686 | 0.519 | >= D1 - 0.01 | FAIL |

- RE dev detail (B micro F1): Re-DocRED 0.345 -> 0.296, challenge dev 0.792 -> 0.742, synthetic 0.980 -> 0.976.
- Verdict FAIL: not exported or published. Next: EXP-V12 (D-038).

## EXP-V12 BHIMM-0.6B v1.2, the same with 1,000 general answers (D-038) — PLANNED 2026-12-16
- `configs/train_bhimm_v12_mix.yaml`; check and pass rules as EXP-V11; base and EXP-D1 results reused.
