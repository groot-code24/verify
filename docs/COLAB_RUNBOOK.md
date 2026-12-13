# RE-Verify on free Google Colab — step-by-step runbook

One notebook, `notebooks/RE_Verify_Colab.ipynb`, runs the whole project. You only ever do: **open it → T4 → Run all**.
All progress is saved in one private Hugging Face repo, so you can continue in **any** of your Google accounts.

---
## 1. One-time setup (≈10 minutes)

**1.1 Hugging Face token (once in total)**
1. Sign in at https://huggingface.co → avatar → **Settings → Access Tokens → Create new token**.
2. Type **Write**, name `re-verify`. Copy it and keep it private.

**1.2 Each Google account you will use (once per account)**
1. Open the notebook. Either **File → Upload notebook** → `RE_Verify_Colab.ipynb`, or, once the code is pushed to GitHub,
   open https://colab.research.google.com/github/groot-code24/verify/blob/main/notebooks/RE_Verify_Colab.ipynb
   (same link in every account, always the latest version).
2. Click the **🔑 key icon** (left sidebar) → **Add new secret**:
   - Name `HF_TOKEN`, value = the token from 1.1 — the **same token in every account**. Switch **Notebook access ON**.
   - *(optional)* `ANTHROPIC_API_KEY`, only if you want the Claude Opus 5.5 comparison (costs API credits; see §5).
   - **Never type the token into a notebook cell**: notebooks get shared and pushed; secrets do not.
3. **Runtime → Change runtime type → T4 GPU → Save.**

**1.3 Cell 1 (settings)**
- Nothing to edit: `HF_USER = ""` reads your username from the token, so every account finds the same progress repo.
- Optional switches only (`RUN_OPUS`, `PUBLISH`).

---
## 2. Every session (any account)

1. **Runtime → Run all.**
2. **Keep the tab open.** Free Colab disconnects idle tabs. Scrolling or clicking now and then helps.
3. Watch cell 6. Each stage prints `[stage] <name> (k/18)` and ends with `done`, `skipped`, `off` or `did not complete`.
4. When the session ends (disconnect, the ~12 h limit, or "GPU limit reached"), you lose at most the work since the
   last save:
   - training: at most ~15 min (a checkpoint is uploaded every 50 steps **and** at least every 15 min)
   - dev evaluation and teacher labeling: at most ~6 min (finished documents are uploaded and skipped on resume)
   - CPU tests: at most ~6 min
   After the first session the student/teacher model download and the data build repeat (~5 min per session);
   everything else continues from the state repo.
5. **Continue:** open the notebook in the same or another account, then Run all. Cell 6 prints which stages are
   already done and resumes the rest.
6. **Save GPU quota:** when cell 6 prints `[tip] every remaining stage ... runs on the CPU`, stop and switch to
   *Runtime → Change runtime type → CPU*, then Run all. A GPU stage never starts on a CPU runtime.

**Only one account at a time.** A lock prevents two sessions from writing the same progress. If a session crashed,
the lock expires after 8 min. If you're sure nothing is running, set `FORCE_UNLOCK = True` for one run.

---
## 2a. Paid plans (Colab Pro / Pro+) and Google storage

**Check what you have:** open *Runtime → Change runtime type*. If **L4 GPU**, **A100 GPU** and a **High-RAM** switch can be
selected, the account has paid Colab compute units. If only T4 can be selected, Colab is still the free tier for that
account. A Google One / Google AI storage plan (e.g. 200 GB / 400 GB of Drive) adds Drive space but no GPU or RAM.

**With paid Colab (compute units):**
1. *Runtime → Change runtime type* → **L4 GPU** (good value) or **A100 GPU** (fastest), **High-RAM ON** → Save.
2. Run all. Cell 2 shows the GPU and RAM, cell 6 prints `[hw] ...` and `[worker] ... generation batch x2` (L4) or `x4` (A100).
   Teacher labeling and top-k use bigger batches; nothing else changes (DECISIONS.md D-027). High-RAM removes the
   exit -9 RAM kill when the 4B teacher loads (F-040).
3. Compute units are used while a GPU runtime is connected, **even when idle**. Colab shows the hourly rate in the
   *Resources* panel. When cell 6 prints the `[tip]` about CPU stages, switch to a **CPU** runtime (or use a free account)
   for stages 14-18. When the pipeline stops or finishes, *Runtime → Disconnect and delete runtime*.
4. Paid and free accounts can take turns: all progress is in the same state repo; one account at a time.
5. Keep the tab open: Colab Pro sessions can still disconnect when the tab is closed (background execution is a Pro+ feature).

**Google Drive space is not needed:** all progress is already saved in your private Hugging Face repo, which every
account can reach. Model downloads take about 1 minute per session, so a Drive cache would save little and would
need a Drive-authorisation click in every session.

---
## 3. The 18 stages: what happens and roughly how long

GPU times are **estimates for a T4** (an L4 is roughly 1.5-2x faster, an A100 roughly 3-5x; estimates). The report shows measured times.

| # | Stage | What | Est. time |
|---|---|---|---|
| 1 | student_sft | Train Qwen3-0.6B (LoRA) on gold data | 1–1.5 h |
| 2 | student_dev | Evaluate it on the 3 dev sets | 10 min |
| 3 | teacher_sft | Train Qwen3-4B (QLoRA, 4-bit) | 4–6 h (spans sessions) |
| 4 | teacher_dev | Evaluate the teacher | 20 min |
| 5 | gate_teacher | Teacher must beat the student by ≥ 3 F1 points, otherwise distillation is skipped | instant |
| 6 | opus_dev | *(optional)* Opus on dev data | 20–40 min |
| 7 | corpus | Stream ~6k Wikipedia + 2k EDGAR business docs (leakage-filtered) | 20–40 min |
| 8 | silver_label | Teacher labels them, 4 samples each (spans sessions; resumes per 50 docs) | 9–13 h |
| 9 | silver_gate | Labeling precision on gold dev data must be ≥ 0.80, otherwise distillation is skipped | 1 min |
| 10 | topk | Teacher top-32 probabilities for every training token | 40–70 min |
| 11 | distill_seq | Student on gold + silver | 2–3 h |
| 12 | distill_kd | Student on gold + silver + teacher probabilities | 2–3 h |
| 13 | distill_dev | Evaluate both distilled students | 20 min |
| 14 | select | Pre-registered rule: best mean dev F1; a distilled student must be ≥ 1 point better | instant |
| 15 | export | GGUF q4_0 / q4_k_m / q5_k_m / q8_0; smallest ≤ 400 MB keeping ≥ 98% accuracy; CPU-measured | 1–1.5 h |
| 16 | final_test | **One** frozen test on CPU (Re-DocRED test 500 + challenge 100); Opus too if enabled | 1.5–2.5 h |
| 17 | runtime | Choose the deployed runtime on dev data (plain vs. `auto` = sentence windows for long documents, D-029); measure both on 349 held-out Re-DocRED dev docs, incl. RAM | 2–2.5 h CPU |
| 18 | publish | *(optional)* Model repo + demo Space, with the chosen runtime | 5 min |

**Total ≈ 18–24 T4 GPU-hours plus ≈ 3–4 CPU-hours**, i.e. roughly 4–6 free sessions spread across your accounts.
A failed gate legitimately shortens the run: the student baseline then goes straight to export and the final test.

---
## 4. The final test needs the private test set (once)

When stage 16 first runs it prints `challenge_v1.jsonl is needed`. Then:
1. On your PC, find `D:\verify\benchmark\challenge_v1.jsonl` (keep a backup; it's not in the notebook on purpose).
2. In Colab: **Files** panel (folder icon) → **Upload** → select it. It lands in `/content`.
3. **Run all** again. The file is checked by sha256 (`86efe21d…`) and copied to your *private* state repo, so other
   accounts never need it again.

The Re-DocRED part of the final test runs anyway while it waits for the file.

---
## 4a. RE-Verify vs untuned Qwen 0.6B-4B (optional, after stage 17)
Two pre-registered comparisons (`configs/baselines_qwen.yaml`); results appear in the cell 7 report. Qwen3-4B was added
later (D-032): running a cell again only runs what is missing (the 4B rows and the tokens/s probe).
| Cell | Switch (cell 1) | Runtime | What | Time *(estimate)* |
|---|---|---|---|---|
| 10 | `RUN_CPU_BENCH = True` | **CPU** | Same CPU, same llama.cpp, q4_k_m, 2 threads, 50 held-out docs: speed, peak RAM, file size, F1 | 2–3 h |
| 9 | `RUN_BASELINES = True` | **GPU** (L4) | Accuracy, fp16 and generous settings: dev, held-out, then the frozen test sets | 2–3 h |

Order: finish stages 16–17 on a CPU runtime, then cell 10 in the same CPU session, then switch to an L4 for cell 9.
Each verdict follows the fixed claim rule; "not demonstrated" or "Qwen better" is reported as is.

---
## 4b. BHIMM-4B (Qwen3-4B student, Qwen3-32B teacher; D-035)
1. Cell 1: `BHIMM_SIZE = "4B"`. Progress goes to its own private repo `<HF_USER>/bhimm-4b-state`; BHIMM-0.6B's
   results are never touched. When switching sizes in one session: Runtime -> Disconnect and delete runtime first
   (the pipeline refuses a folder that holds the other model's run).
2. **GPU per stage** (the pipeline stops with a message if the GPU is too small; nothing is lost):
   | Stages | GPU |
   |---|---|
   | 1-2 4B student baseline, 13-15 distilled students | L4 or A100 |
   | 3 teacher training (Qwen3-32B QLoRA) | **A100** (>= 38 GB) |
   | 4 teacher dev, 8 silver labels, 10 top-k logits | L4 or A100 (A100 about twice as fast) |
   | 16-18 export, final test, runtime, publish | CPU runtime (High-RAM recommended for the 8 GB merge) |
3. Runtime -> Change runtime type -> A100 GPU + High-RAM, then Run all. Repeat in new sessions until stage 18; every
   stage resumes. Rough total (estimate): 30-60 GPU hours plus 10-20 CPU hours.
4. Optional after stage 17: `RUN_BASELINES = True` (cell 9, L4/A100) for untuned Qwen3-32B and Qwen3-4B;
   `RUN_CPU_BENCH = True` (cell 10, CPU) for speed, RAM and the `--low-ram` row.
5. Publish as in section 6 with `BHIMM_SIZE = "4B"`: files `BHIMM-4B-Q4_K_M.gguf` etc. in `<HF_USER>/BHIMM-4B`.

## 5. Optional: Claude Opus 5.5 comparison (off for now)
- Not part of the current phase: keep `RUN_OPUS = False`.
- Later: set `RUN_OPUS = True` and add the `ANTHROPIC_API_KEY` secret.
- **Cost estimates:** about $10–15 for dev, $25–35 for the final test. Check your own rates.
- Opus outputs are only *measured*; they are never used for training (DECISIONS.md D-020).
- The report states the verdict using the rule fixed before testing: paired-bootstrap 95% CI of the F1 difference
  entirely above 0, and an unsupported rate no worse than Opus's by more than 0.02. Without Opus runs, the report
  says "not run" and no claim is made.

---
## 6. Publishing (after you've read the final report)
1. In cell 1 set:
   - `PUBLISH = True`
   - optionally `GITHUB_URL` (a public repo; needed for the demo Space to install the code)
   - keep `PUBLISH_PRIVATE = True`
2. Run all. Only stage 18 runs.
3. On huggingface.co open the model repo and Space, read the generated model card, then
   **Settings → Change visibility → Public**. Keep the progress repo (`bhimm-0.6b-progress`, earlier `re-verify-state`) **private**.

---
## 7. Where to look
- **Cell 7** in the notebook shows the report: stages, dev table, gates, selected model, quantization table, final results.
- **Online:** your private progress repo (`<HF_USER>/bhimm-0.6b-progress`, earlier `re-verify-state`) → `ws/results/FINAL_REPORT.md`. Raw outputs and
  per-run scores are in the same folder.
- **Optional human check of silver labels:** `ws/data/extra/silver_audit.csv`. Open it in Google Sheets, mark
  y/n, and keep it with the results.

## 8. Troubleshooting
| Message | Meaning / fix |
|---|---|
| `command failed (-9)` | The system killed a process for lack of CPU RAM. It is retried once automatically; if it fails again, use a High-RAM runtime (paid plan) or simply Run all again: it resumes |
| `No GPU` | Runtime → Change runtime type → T4 GPU (or L4/A100 on a paid plan). If Colab says no GPU is available, the account's quota is used up: switch accounts |
| `Secret HF_TOKEN missing` | Add it in 🔑 Secrets with **Notebook access ON** (each account) |
| `Another session (...) is running` | Another account is running, or one crashed < 8 min ago. Wait, or set `FORCE_UNLOCK = True` if you're sure |
| `data hash MISMATCH` | Stop and send the cell output (it lists expected vs. got per file). Make sure you use the **latest notebook**: older copies had Windows-line-ending hashes (F-032) |
| `libc.musl-x86_64.so.1: cannot open shared object file` | You are running an old notebook that installed llama-cpp-python 0.3.19 (F-031). Upload the latest notebook and Run all; it installs 0.3.36 over it |
| `NameError: name 'STATE_REPO' is not defined` | Old notebook after a session restart. With the latest notebook cells 6-8 recover by themselves (F-035) |
| `torchao ... incompatible version` | Old notebook. Upload the latest one (it uninstalls torchao, F-034) |
| `preflight FAILED` (cell 5) | A Colab package update broke a code path. Nothing was trained; send the preflight summary and the error above it |
| `WARN` lines in the preflight summary | Training can go ahead; the warned part (GGUF export or corpus download) needs a fix before its stage. Send the WARN line |
| `... FAILED:` in cell 4 or 5 | The cell stops on purpose and shows the error text; send it to the maintainer |
| `[oom] ...` lines | Normal: the trainer lowers the batch size and continues by itself |
| `stage X did not complete` | Network/disconnect: Run all again; it resumes. Anything else: the report's **Failed stages** section and `ws/results/logs/<stage>.log` in the state repo show the real error; send that |
| `state belongs to profile ...` | You changed the profile; use a new `STATE_REPO` name for a different profile |
| pip "dependency conflict" warnings | Harmless if cell 4 finishes (it stops by itself when an import fails) |

## 9. Publishing the code on GitHub
1. Before every push run, on your computer: `python scripts/check_test_exposure.py` (must print "every exposed item is
   excluded") and `python -m pytest -q`. The private file `benchmark/challenge_v1.jsonl` is git-ignored: never force-add it.
2. Push the code before the publish stage (18): the demo Space installs the package from `GITHUB_URL`.
3. GitHub Actions runs the tests on every push (no GPU or private data needed).

