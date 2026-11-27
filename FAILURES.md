# Failures and fixes

## F-001 peft 0.17.1 incompatible with transformers 5.9 (2026-11-20)
- **Symptom:** `ImportError: cannot import name 'HybridCache' from 'transformers'`.
- **Fix:** upgraded to peft 0.21.3 / trl 1.14.2. Pinned in requirements.txt.

## F-002 Text normalization merged distinct entities (2026-11-20)
- **Symptom:** two metric unit tests failed (symmetric TP = 0, duplicate TP = 0).
- **Root cause:** `verifier.norm()` removed the articles a/an/the anywhere in a string, so "Company A" and "Company B" both became "company", and the entity "A" became the empty string. This would have corrupted entity resolution in scoring and the verifier's entity-in-text check.
- **Fix:** only a leading "the" is stripped (`reverify/verifier.py`). Regression test `test_norm`. Data rebuilt.

## F-003 Train/dev duplicate in Re-DocRED (2026-11-20)
- **Symptom:** leakage report showed one exact train→dev document overlap.
- **Fix:** `build.py` removes dev docs whose 8-gram overlap with train is ≥50% (removed `redocred-dev-00469`). The test split had no train overlap. One dev→test near-duplicate remains; it is harmless because dev is never trained on, and it is documented.

## F-004 Base 0.5B model unusable without fine-tuning (2026-11-20, expected)
- Zero-shot under grammar: always `{"relations":[]}`. One-shot: long lists of invented relations, 37–62% truncated at the token cap, F1 0.0 on 8 docs.
- Not a bug. It is the reason SFT is required (Gate 2 → Gate 3).

## F-005 Grammar-constrained decoding ~4× slower on CPU (2026-11-20)
- 40.2 s/doc with GBNF vs 9.5 s/doc without (Qwen2.5-0.5B Q4_0, 8 docs). Production decoding drops the grammar (D-010).

---
# Code review 2026-11-20 (second pass): every item below was reproduced before it was fixed; regression tests in `tests/test_regressions.py` and `tests/test_hub_sync.py`

## F-006 Entity grounding used plain substring matching
- **Repro:** verifier kept `{"s": "Ma", ...}` for text "Marta owns Beta Corp.". The scorer's `ungrounded` metric had the same flaw.
- **Fix:** `verifier.contains()` does token-boundary matching on normalized text; used by verifier and scorer.

## F-007 Hedge filter treated the month "May" as a hedge
- **Repro:** "In May 2020, Acme acquired Beta." → dropped as `hedged_evidence` (regex was case-insensitive).
- **Fix:** "may" matches lower case only; other cues stay case-insensitive.

## F-008 One malformed model output crashed the scorer
- **Repro:** `{"s": null, ...}` → `AttributeError` inside `score_doc` (pipeline A scores raw output). `"ev": "0, 1"` became a set of characters.
- **Fix:** `format.parse_output` coerces every relation to `{s:str, r:str, o:str, ev:[int]}` or drops it.

## F-009 Strict name matching scored correct extractions as errors
- **Repro:** challenge items where the gold is a bare product name and the prediction adds a descriptor (e.g. "Pelican electric scooter" vs gold "Pelican") → FP + FN. This measures span conventions, not understanding.
- **Fix:** lenient *unique* matching (protocol v1.1, D-015). Exact match first. Otherwise a token-bounded containment that adds at most 3 tokens, accepted only if exactly one entity matches. Single-token fragments never match by containment. Strict-match F1 is still reported. All saved runs were re-scored (`scripts/rescore.py`): changes ≤ +0.002 F1, conclusions unchanged.

## F-010 GPU auto-config would have failed on the first Kaggle step
- **OOM:** `adapt()` picked micro-batch 16 × 1024 on a T4. Logits alone for a 152k vocabulary are ≈ 14.9 GB on a 14.7 GB GPU.
- **bf16:** `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True` and reports True on a T4 (no native bf16).
- **dtype:** fp16 weights + fp16 AMP risks overflow in Qwen activations.
- **Fix:**
  - Micro-batch now accounts for logits (T4/0.5B → 2 × 8 accumulation).
  - bf16 is decided by capability ≥ 8.0.
  - On fp16 GPUs the model is loaded in fp32 with fp16 autocast.
  - An OOM at runtime halves the micro-batch, then enables gradient checkpointing, then resumes from the newest verified checkpoint (`oom_events.json`).
  - The notebook pins one GPU (T4 x2 would have doubled the batch silently via DataParallel).

## F-011 Contradictory supervision from Re-DocRED acquisition documents
- **Repro:** 163 train docs state acquisitions/investments/partnerships. DocRED's schema cannot label them, so they become silent negatives for ACQUIRED, while 131 of 451 explicit OWNS/PARENT_ORG_OF triples come from acquisition sentences. Meanwhile the synthetic data teaches "X acquired Y" → ACQUIRED.
- **Fix (D-013):** `redocred_train_clean.jsonl` drops 173 cue docs (2,880 kept). The GPU configs use it (data-v1.1). The ontology states the policy (acquisition → ACQUIRED only). Dev/test are unchanged. Ablation EXP-007 planned.

## F-012 Kaggle checkpoint "sync" directory was not persistent
- `/kaggle/working/sync` lives on the same disk as the run and does not survive a crashed interactive session, so the recovery design protected nothing on Kaggle.
- **Fix:** checkpoints and adapters are uploaded to a private HF repo (`hub_repo`); `--resume auto` pulls the newest verified one.

## F-013 Runner efficiency stats could include documents outside the evaluated subset (resumed run files)
- **Fix:** `evaluate_outputs` restricts outputs to the evaluated documents.

## F-014 No best-checkpoint tracking
- **Fix:** `metric_for_best_model=eval_loss`; `best_adapter` is exported next to `final_adapter`.

## F-015 Export path would have failed or been slow on Linux
- `pip install gguf` (PyPI) can lag behind `convert_hf_to_gguf.py` on llama.cpp master. The notebook now installs `gguf-py` from the same checkout.
- llama-cpp-python 0.3.20 has **no Linux wheel** (checked the wheel index), so the notebook and Space would have compiled from source. They now pin 0.3.19, which has prebuilt CPU wheels. **Wrong — see F-031:** those wheels are linked against musl.
- Quantize binding verified locally: Qwen3-0.6B Q8_0 → Q4_0 = 381.6 MB, loads and generates.

## F-016 Ontology file lived outside the Python package
- `pip install` (the Hugging Face Space) would ship without it. Moved to `reverify/resources/`, declared as package data, and verified in a clean torch-free venv with a non-editable install.

## F-017 Publishing the repo would have published the private test set
- The synthetic generator read `challenge_v1.jsonl` to exclude its entity names, so the file was needed to rebuild data.
- **Fix:** it now uses sha256 hashes of the normalized names (`challenge_v1.entity_hashes.txt`, public). The file is git-ignored. The data build is byte-identical with or without it (verified), and its tests skip in public clones.

## F-018 A patch corrupted the hedge regex with literal backspace characters (introduced and caught during this review)
- A shell heredoc halved the doubled backslash before `b`, so Python read the string escape for a backspace (0x08) instead of the regex word boundary. Two existing tests failed immediately.
- **Fix:** rewritten without escape processing. A repo-wide scan finds no other control characters.

## F-019 Experiments sharing one checkpoint repo would resume from each other's checkpoints (introduced and caught during this review)
- **Fix:** hub paths are prefixed with the experiment id; covered by `test_experiments_sharing_a_repo_stay_isolated`.

## Not bugs (checked)
- Data build determinism: identical sha256 under different `PYTHONHASHSEED` values, and with or without the private challenge file.
- Prompt/template parity between training (`apply_chat_template`) and inference (`chatml()`) for Qwen2.5, Qwen3 (`enable_thinking=False` ↔ `--no-think`) and SmolLM2.
- llama.cpp quantization type constants (the hard-coded enum values were correct; now read from the library).

---
# Colab single-notebook build 2026-11-20 (third pass)

- **F-020 Optional stages became permanently skipped.** A run with PUBLISH/RUN_OPUS off marked them "skipped", so turning them on later did nothing. They are now "off" and re-checked on every run (`test_stage_machine_resume_gate_and_optional`).
- **F-021 Export / final test / publish assumed the selected adapter was local.** That breaks in a fresh session on another account. They now restore it from the state repo (`sel_adapter`).
- **F-022 The pipeline didn't ensure data existed.** It now downloads and builds the data if missing.
- **F-023 EDGAR 10-K text is first-person** ("we acquired X"), which produces pronoun arguments. The verifier now rejects bare pronouns and generic "the Company"; the corpus drops first-person EDGAR sentences.
- **F-024 Corpus filter too loose.** Non-business Wikipedia articles ("Aruba") and EDGAR boilerplate got through. Now: the first sentence must define a business subject, EDGAR boilerplate is filtered, and ≥ 2 business sentences are required. Checked on streamed samples.
- **F-025 Dev challenge set reused two synthetic-pool cities** (Perth, Tallinn). Replaced; overlap with challenge_v1 names and synthetic pools is now 0.
- **F-026 CPU rehearsal never exercised distillation.** The real Gate Q (correctly) failed with a toy teacher. Added `force_distill` to the rehearsal profile only; a second rehearsal then ran top-k, both KD trainings, distill_dev and select.
- **F-027 Windows backslash paths were written into shared state.** Paths are now POSIX.
- **F-028 requirements.txt pinned huggingface_hub 1.4.1 while tests ran on 1.33.0.** Re-pinned to the tested versions; the Space pins its own tested pair (gradio 5.9.1 + hub 1.4.1).
- **F-029 The notebook builder tried to embed a file deleted from disk but still in the git index.** It now embeds existing files only.
- **F-030 A stage-machine test depended on the working tree having built data.** Found by running the suite on the notebook's embedded copy; subprocesses are now stubbed in that test.

---
# First Colab run 2026-11-20 (Colab is now Python 3.13)

## F-031 llama-cpp-python 0.3.19 Linux wheels cannot load on Colab or Spaces
- **Symptom (Colab, install cell):** `RuntimeError: Failed to load shared library '.../llama_cpp/lib/libllama.so': libc.musl-x86_64.so.1: cannot open shared object file`.
- **Root cause:** every 0.3.19 `linux_x86_64` wheel on the CPU index (cp310 … cp313) is built against musl libc but tagged as a generic
  Linux wheel, so pip installs it on glibc systems. Confirmed by reading the ELF dependencies of the cp313 and cp310 wheels. The
  Space (Python 3.10) would have failed the same way. My F-015 check had only confirmed that the wheels *exist*, not that they load.
- **Fix (D-025):** pin 0.3.36 (glibc manylinux wheel, verified no musl dependency) with `--only-binary`; converter pinned to the
  matching llama.cpp commit. The install cell now stops with the error text if any library fails to import (before, a failed
  `!python -c` check printed a traceback and the notebook went on). Regression test `test_f031_one_llama_cpp_pin_everywhere`.

## F-032 Data hashes computed on Windows could never match Linux
- **Symptom (Colab, data cell):** `data hash MISMATCH in ['redocred_dev', 'redocred_test', 'redocred_train', 'redocred_train_clean', 'synthetic_dev', 'synthetic_train']`.
- **Root cause:** files were written in text mode, so Windows wrote CRLF line endings; the expected hashes embedded in the notebook were
  therefore hashes of CRLF files, and Linux (LF) could never match. The data *content* was always identical: the old files with CR
  stripped have exactly the new hashes.
- **Fix:** every text write in `reverify/` and `scripts/` (27 sites) uses `newline="
"` (and UTF-8), so all files, including shared
  state files, are byte-identical across operating systems. Data rebuilt; expected hashes regenerated. Verified: identical hashes from
  Python 3.10 and 3.11 (different `PYTHONHASHSEED`, without the private file), and from a clean copy of the notebook's embedded code.
  Python 3.13 itself could not be tested here (download of a 3.13 interpreter was blocked by the session's safety classifier);
  the data build uses only `random.Random(seed)`, json and sorting, whose outputs are stable across these versions.
  The data cell now prints expected vs. actual hashes per file on a mismatch. Regression test `test_f032_data_files_are_written_with_lf`.

## F-033 A failed stage did not keep its error output (second Colab run)
- **Symptom:** report row `student_sft | failed | {"error": "RuntimeError: command failed (1): ... --resume ...", "minutes": 0.5}`.
  The real traceback was only in the notebook output, never in the state repo or the report.
- **Root cause:** `pipeline.sh()` streamed the subprocess output to the screen without keeping it.
- **Fix:** `sh()` still streams live, but also appends to `results/logs/<stage>.log` (uploaded to the state repo every heartbeat
  and when the stage ends) and puts the last 30 output lines into the stage error. The report has a "Failed stages" section
  with that text. Regression test `test_sh_keeps_traceback_for_the_report`.
- **Open:** the cause of the student_sft failure itself is not known yet (it needs that traceback). It could not be reproduced
  here: this machine has 0.7 GB free RAM, too little to load Qwen3-0.6B for training (the CPU rehearsal used SmolLM2-135M).

## F-034 Colab's preinstalled torchao 0.10 breaks LoRA creation (third Colab run)
- **Symptom (student_sft, 0.8 min):** `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only
  versions above 0.16.0 are supported`, raised inside `get_peft_model` (peft's LoRA dispatcher probes torchao).
- **Root cause:** peft 0.21.3 raises when torchao is installed but older than 0.16; when it is absent the probe returns False.
  Colab (torch 2.14.1+cu130, Python 3.13) preinstalls torchao 0.10.0. The dev box has no torchao, so no local test saw it.
- **Fix:** the notebook uninstalls torchao (unused by this project); `pipeline run` refuses to start with torchao < 0.16 and
  prints the fix (`test_f034_old_torchao_is_refused_before_any_stage`).
- **Prevention — preflight (`reverify/preflight.py`, notebook cell 5):** runs the real modules on a tiny random Qwen3 with the
  real tokenizer before any stage: student LoRA training, 4-bit QLoRA teacher training (GPU), the dev-eval CLI, sampled
  generation, teacher top-k logits, KD training, GGUF export (pinned llama.cpp → q4_0 → llama.cpp generate) and corpus
  streaming. A broken package combination now fails in minutes instead of when its stage is reached. Verified locally on CPU
  (all steps except 4-bit and GGUF, which need a GPU / the llama.cpp checkout and run on Colab).

## F-035 Cell 6 failed with `NameError: name 'STATE_REPO' is not defined` (fourth Colab run)
- **Root cause:** the Python session was restarted after cell 5 (Colab offers "Restart session" after pip installs), which
  clears cell 1's variables and the secrets in `os.environ`; cell 6 was then run on its own.
- **Fix:** cell 1 saves its settings to `/content/re_verify_settings.json`; cells 6-8 call `reverify.colab.restore()`, which
  reloads settings, secrets and the working directory, or says "Run all" when the machine itself was reset.
  Test `test_colab_restore_after_session_restart`.

## F-036 Private test content in public files (found while preparing the GitHub push)
- **Found by** a new test that scans every publishable file: the Space demo examples were private test sentences
  (ch-001/023/042), ontology examples were ch-074 sentences, tests/docstrings used gold names of 20 more items, and
  untracked rehearsal outputs (not git-ignored) echoed private sentences verbatim. The first commit on the public repo
  already contains the first three kinds.
- **Fix:** examples rewritten with entities from no evaluation set; private names removed from tests/docs; rehearsal
  artifacts and any `__challenge_v1_` output git-ignored; 24 exposed items excluded from scoring (D-026). Guards:
  `test_f036_nothing_git_would_publish_contains_private_test_sentences`,
  `test_f036_examples_never_use_entities_from_evaluation_sets`, `test_d026_exposed_items_are_excluded_for_every_system`,
  `scripts/check_test_exposure.py`.
- **Lesson:** never use a held-out item as an example, a test case or a docstring, even paraphrased.

## F-037 GitHub CI would fail on every push
- `pip install -e ".[dev]"` did not install `huggingface_hub`, which `tests/test_hub_sync.py` imports. Added to the `dev`
  extra; verified in a clean Python 3.11 venv on exactly the files git would push: 41 passed, 5 skipped (no torch/private file).

## F-038 Publishing a Space without GITHUB_URL would produce a Space that cannot build
- Its requirements would read `git+https://github.com/@main`. The publish stage now skips the Space with a note when no
  GitHub URL is set; the notebook defaults GITHUB_URL to the owner's repo.

## F-039 Free-tier interruptions lost more work than necessary (review before the multi-account run)
- **Training** saved every 50 steps only; for the 4B teacher that can be 20-30 min. Now a checkpoint is also forced every
  15 min (`save_every_min`), uploaded, and a failed upload no longer stops training.
- **Dev evaluation** kept generations in memory until a whole set finished, and the pipeline uploaded results only after
  all sets: a session ending mid-evaluation redid everything. Generations are now appended per batch to
  `<run>.partial.jsonl`, uploaded by the heartbeat, and skipped on resume; finished sets are skipped.
- **Teacher labeling:** Gate Q's dev labeling was one unsaved block; corpus chunks were 300 docs (~25-50 min of a 4B
  teacher). Dev labeling now uses the same per-batch cache; chunks are 50 docs.
- **Account switching:** a dead session's lock blocked other accounts for up to 40 min. The heartbeat is now 3 min and the
  lock expires after 8 min. Partial files go up in one commit (`push_many`), about 30 commits/hour in total, because the
  Hub rate-limits commits (limits are counted per 5-minute window).
- **GPU quota:** stages 14-17 (selection, export, llama.cpp final test, publishing) ran on the T4 although they use only
  the CPU (~4 h). They can now run on a free CPU runtime; a GPU stage refuses to start without a GPU and leaves its
  status untouched.
- **Every account had to edit cell 1:** HF_USER is now read from the token (`whoami`), so each account only needs the
  `HF_TOKEN` secret.
- Tests: `test_generation_resumes_after_a_session_ends_midway`, `test_gpu_stage_waits_for_a_gpu_and_cpu_stages_run_without_one`,
  `test_hub_backend_push_many_is_one_commit`; time-based checkpoints verified with a real tiny training run.

## F-040 silver_label: teacher worker killed (exit -9) while loading; chunk resume would have skipped documents
- **Symptom (2026-11-23):** `command failed (-9): ... worker silver_label`, last lines: download of Qwen3-4B (57 s), then
  `Loading weights: 64% 256/398`. -9 = SIGKILL from the system, almost always the 12.7 GB CPU-RAM limit. The same
  load had worked in teacher_dev, so this is a near-limit peak, not a systematic failure.
- **Fixes:** (1) a command killed with -9 is retried once automatically (all commands resume from saved progress);
  (2) the model is downloaded in a separate short process before the loading process starts (`_prefetch`);
  (3) a -9 failure now records free RAM and the peak child memory, so a repeat shows its cause.
- **Bug found while fixing:** silver chunks were resumed by chunk *number*. Chunks written by the earlier session with
  300-doc chunks would have marked other documents as done under the new 50-doc chunks: docs 50-299 of every old
  chunk would never have been labeled. Resume is now by document id (`pending_chunks`), files are named by start offset
  and never overwritten, and chunk writes are atomic (a torn file would have broken every later run).
- Tests: `test_silver_resume_by_id_survives_a_chunk_size_change`, `test_killed_process_is_retried_once`,
  `test_save_jsonl_is_atomic`.

- **Follow-up (2026-11-24):** the teacher worker now runs with `MALLOC_ARENA_MAX=2` (fewer glibc arenas while the
  multi-threaded loader reads 8 GB of weights) and logs free RAM before and after loading. On Colab Pro the notebook and
  the pipeline recommend a High-RAM runtime (~50 GB) for the teacher stages, which removes the limit altogether.

## F-041 Answers cut off on long documents (21% of the Re-DocRED final test)
- **Symptom (2026-11-24, final test, plain runtime):** truncated_rate 0.212 at max_tokens 512, parse_ok 0.788; such
  documents lose every relation after the cut. Present on dev too (redocred_dev parse_ok 0.83).
- **Fix:** windowed `auto` runtime (D-029), decided on dev data only and measured on held-out documents; the final-test
  number is kept as the record of the tested configuration.
- **Found while testing the fix:** a cut-off document of ≤ 8 sentences was re-read whole (one window = the same
  prompt) and cut off again, doubling its time. Such documents are now split in halves.
- Tests: `tests/test_engine.py` (fake llama.cpp model), preflight runs `auto` on a real GGUF.

## F-042 Optional stages logged into setup.log (2026-11-26)
- **Symptom:** `[sync] upload of ws/results/logs/cpu_bench.log failed (ValueError)` after a successful `cpu_bench`.
- **Cause:** `python -m reverify.pipeline` runs the module as `__main__`; `reverify.baselines` imports
  `reverify.pipeline` and got a second module object whose `CURRENT["stage"]` was None, so `sh()` wrote to
  `setup.log` and `cpu_bench.log` never existed. Results were not affected (run files and raw outputs uploaded).
- **Fix:** the module registers itself as `reverify.pipeline` when run as `__main__`; the log upload skips a
  missing file. Regression test `test_pipeline_module_is_shared_when_run_as_main`.
