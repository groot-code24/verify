# PROJECT_STATE — RE-Verify

_Last updated: 2026-11-20 (single Colab notebook). Read this first after any restart._

## Current phase
**Ready to run on Google Colab.** Everything is driven by `notebooks/RE_Verify_Colab.ipynb` (D-021):
- 17 resumable stages; state in a private HF repo `HF_USER/re-verify-state`.
- Step by step: `docs/COLAB_RUNBOOK.md`.

## Verified on this machine
- 67 unit/regression tests: scorer, verifier, parser, hub sync (fake hub), stage machine, lock, KD loss, top-k alignment and OOM back-off, voting, hardware adaptation (D-027).
- Full 17-stage rehearsal with real models on CPU (EXP-008), including distillation.
- Space app runs end to end (gradio 5.9.1 + hub 1.4.1). llama-cpp-python 0.3.36: quantize (Qwen3-0.6B Q4_0 = 381.6 MB), load, generate, grammar.
- Data build: identical bytes on Python 3.10 and 3.11 and from the notebook's embedded code (3.13 not testable here).

## First Colab attempt (2026-11-20)
Stopped in setup, before any training (nothing was written to the state repo). Two bugs, both fixed and regression-tested:
- F-031: the llama-cpp-python 0.3.19 Linux wheels need musl → now 0.3.36 everywhere (D-025).
- F-032: the data hashes in the notebook were taken from CRLF files written on Windows → all writes use LF; hashes regenerated.
Colab now runs **Python 3.13** (torch/transformers/peft imported fine there).

## Second Colab attempt (2026-11-20 20:53)
Setup passed. Stage 1 `student_sft` failed after 0.5 min; the report kept only "command failed" (F-033, now fixed:
the report and `ws/results/logs/student_sft.log` keep the traceback).

## Third Colab attempt (2026-11-21 20:31)
student_sft failed in `get_peft_model`: Colab preinstalls torchao 0.10 (F-034). Fixed (uninstall + guard) and a preflight
now runs every GPU code path on a tiny model in cell 5 before the pipeline starts.

## Fourth Colab attempt (2026-11-22)
Preflight PASSED on the T4 (all 9 checks incl. 4-bit QLoRA and GGUF export). Cell 6 then hit `NameError: STATE_REPO`
after a Python-session restart (F-035, fixed). Private test scored on 76 items from now on (D-026).

## Results so far (Colab, 2026-11-24)
Stages 1-5 and 7 done. Student EXP-005 selection F1 0.5376; teacher EXP-T1 0.6603; Gate T PASS (+0.123).
Corpus 7,754 docs. silver_label failed once (exit -9 while loading the teacher, F-040, fixed) and resumes on a T4.
Remaining GPU work (estimates): silver labeling 9-13 h, top-k ~1 h, two distillation trainings ~1.5-2 h each,
distill_dev ~15 min. Then stages 14-17 on a CPU runtime (~4 h).
2026-11-24: owner reports a Google "Plus" plan (400 GB). If it includes Colab Pro, GPU stages may now run on L4/A100 + High-RAM as well (D-027): generation
batches scale with GPU memory; training precision is pinned to the baseline's. On an A100 the labeling estimate
is roughly 2-4 h (unmeasured).

## Multi-account resume (2026-11-23, F-039)
Same HF token in every account = same progress repo (username read from the token). Max loss per interruption:
~15 min training, ~6 min generation. Lock expires after 8 min. Stages 14-17 can run on a CPU runtime.

## Not verifiable here (first Colab run will show)
- GGUF conversion with llama.cpp's converter.
- T4 memory and speed for Qwen3-4B QLoRA, fp16 teacher inference, and fp16 numerics.
- Real Hugging Face uploads; Opus API; publishing.
- **Safety net:** gates fall back to the student baseline if the teacher or labeler underperform; OOM is handled by halving the batch.

## Gates (project)
| Gate | Status |
|---|---|
| 1 Feasibility | PASS (CPU); GPU at first Colab run |
| 2 Baseline | PASS (EXP-002) |
| 3 Pilot | PASS (EXP-003, EXP-008) |
| 4–7 | Pipeline stages 1–15 on Colab |
| 8 Frontier comparison | Stage 16 with `RUN_OPUS=True` + API key. **Untested until then.** |

## Dataset versions
`data-v1.1` (+ `silver_train` produced on Colab), ontology `0.1`. Private test set sha256 `86efe21d…` (uploaded once at stage 16).
Dev challenge: `benchmark/challenge_dev_v1.jsonl` (56 items, D-023).

## Git / GitHub
Remote `github.com/groot-code24/verify` is **public**; it has only the owner's commit `ac6eb7b`. That commit exposes 24
private test items (F-036), so they are excluded from scoring (D-026). Before every push: `python scripts/check_test_exposure.py`
and `python scripts/check_colab_notebook.py`. Changes since ac6eb7b are uncommitted; nothing has been pushed by me.

## Next action
**2026-11-27 (results + D-033):** Qwen3-4B (EXP-B3): RE-Verify better on 4/6 sets incl. the frozen Re-DocRED test
(0.334 vs 0.130); challenge sets not demonstrated (0.790 vs 0.703). 6x less RAM, 4.6x faster writing than Qwen3-4B.
All evidence for v1.0 is in. Public model name BHIMM (`<HF_USER>/BHIMM-0.6B`). Next: owner says "push" → GitHub
v1.0.0 → PUBLISH=True (private) → review gate → public.
**2026-11-27 (D-032):** cell 9 done: RE-Verify beat all three untuned 0.6B-1.7B Qwen models on every set (15/15
cells, incl. the frozen test). Added untuned Qwen3-4B (cells 9 and 10) and tokens/s measurement (`reverify/speed.py`).
Owner: L4 → cell 9, then CPU → cell 10 (only the new rows run) → send the report. Then launch (docs/LAUNCH_PLAN.md).
**2026-11-26 (results):** final test done (Re-DocRED 0.334, challenge_v1 0.790); runtime `auto` (held-out F1 0.368,
1.21 GB); CPU head-to-head won on F1 and RAM against all three untuned Qwen models (EXP-B2). Remaining before launch:
cell 9 (GPU baselines on the test sets), then docs/LAUNCH_PLAN.md (D-031). F-042 fixed.
**2026-11-26 (D-030):** Opus paused. Added the CPU head-to-head vs untuned Qwen (cell 10, `RUN_CPU_BENCH`), the opt-in
`--kv-cache q8_0` low-RAM setting, and the zero-prediction clarification of the claim rule. 71 tests pass (67 + 4 skipped in the embedded copy).
Order for the owner: CPU runtime → upload challenge_v1.jsonl → Run all (stages 16-17) → cell 10 → L4 → cell 9 → report.
0. Stages 1-15 done (EXP-D1 selected, q4_k_m 396.7 MB). Final test: Re-DocRED part done (F1 0.334); challenge part waits for the file. Then optional Qwen baselines (cell 9, D-028). Then stage 17 `runtime` (D-029, CPU ~2-2.5 h) and publish (18). Deployment: docs/DEPLOY.md (`re-verify` CLI/server, Engine). Next project: docs/HEALTHCARE_PLAN.md (draft).
1. **User:** follow `docs/COLAB_RUNBOOK.md` (§2a for the paid plan). Run all, then repeat in any account until stage 17 shows done/off.
2. **Me (when results exist):** read `ws/results/FINAL_REPORT.md`, analyse dev errors, fix anything the first T4 run reveals.
