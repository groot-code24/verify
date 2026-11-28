# Activation sparsity plan: read only the active neurons (D-036)

**Idea (owner, 2026-11-28):** for each token most neurons are nearly inactive; if only the active ones are read from
RAM, generation gets faster. This is real research: Deja Vu (contextual sparsity), PowerInfer / PowerInfer-2 (hot and
cold neurons, CPU and phone), "LLM in a flash" (Apple; loads only needed neurons from storage), CATS and TEAL
(training-free), ProSparse / TurboSparse (ReLU-fication with extra training for ~90% FFN sparsity).

## What it can and cannot do (from the architecture, `python -m reverify.sparsity bound`)
Writing a token on a CPU means reading weights from RAM. The decoder layers can be skipped neuron by neuron; the
vocabulary projection (151,936 rows) cannot and is read in full for every token.

| Model | Decoder weights | Vocabulary projection | Ceiling at 25% / 40% / 50% / 70% / 90% skipped |
|---|---|---|---|
| BHIMM-0.6B (Qwen3-0.6B) | 440 M | 156 M (26%) | 1.23x / 1.42x / 1.59x / 2.07x / 2.99x |
| BHIMM-4B (Qwen3-4B) | 3,633 M | 389 M (10%) | 1.29x / 1.57x / 1.82x / 2.72x / 5.35x |

Ceilings ignore predictor and kernel overhead; real gains are lower. For BHIMM-4B to read as few weights per token as
BHIMM-0.6B, **94.3%** of every decoder weight read would have to be skipped. No published method reaches that across
attention and FFN layers. So: **each model can get faster; BHIMM-4B cannot reach BHIMM-0.6B's speed this way.**

A second limit is the file format: llama.cpp stores 4-bit weights in blocks of 32-256 values along each row. Skipping
single scattered inputs saves no reads; the weights must be stored so that a skipped neuron is a contiguous chunk
(column-major / neuron-major layout), as PowerInfer and TEAL's kernels do.

## Phases and gates (pre-registered; each phase starts only if the previous gate passes)
| Phase | Work | Where | Gate |
|---|---|---|---|
| **0. Accuracy cost** (built) | Zero small inputs of every decoder linear layer at 25/40/50% (thresholds calibrated on 64 training docs), evaluate on dev | Colab GPU (T4 for 0.6B, L4/A100 for 4B), ~1-3 h, estimate | A level passes if dev F1 (mean of selection sets) drops <= 0.01 and the Re-DocRED dev unsupported rate rises <= 0.01 |
| **1. CPU kernel prototype** | C/AVX2 sparse matrix-vector product on neuron-major int8/4-bit weights; measure time per layer vs llama.cpp's dense kernel, 2 threads | CPU, ~1-2 weeks of engineering | >= 1.3x faster per FFN layer at the Phase-0 level, outputs equal to the dense kernel within rounding |
| **2. Runtime** | Either a llama.cpp fork with a sparse FFN path and a converter to the neuron-major layout, or PowerInfer (a llama.cpp fork built for this; its models use ReLU, so Qwen3 support must be added) | CPU, ~3-6 weeks, estimate | End-to-end tok/s >= 1.3x on the 50 held-out docs, F1 within the Phase-0 gate |
| **3. More sparsity (optional)** | ReLU-fication + continued training (ProSparse / TurboSparse style) + a small predictor of active neurons | GPU, tens to hundreds of A100 hours, estimate | Dev F1 and unsupported rate as Phase 0; FFN sparsity >= 80% |
| **4. Release** | An opt-in "sparse" file next to the normal one; final measurement on held-out data only (the frozen test is not re-run for a runtime change) | CPU | Reported as measured; never the default unless it passes every gate |

## Step by step (what you run)
1. Say "push" (code to GitHub).
2. Colab, GPU runtime, cell 1: `BHIMM_SIZE = "0.6B"`, `RUN_SPARSITY = True`; cells 1-5, then cell 11.
   (For BHIMM-4B: after its stage 14, `BHIMM_SIZE = "4B"`, L4/A100.)
3. Read `results/sparsity/SUMMARY_<tag>.json` in the state repo: per level, dev F1, unsupported rate, `passes`.
4. If no level passes: stop here; activation sparsity costs this task too much accuracy without retraining
   (Phase 3 is the only way on).
5. If a level passes: I build Phase 1 (kernel prototype) and report the measured per-layer speed-up.
6. Phases 2-4 follow only on passed gates.

## Better speed levers for BHIMM-4B (see the research notes of 2026-11-28)
- Speculative decoding with BHIMM-0.6B as the draft (same tokenizer; output identical): cheap to try.
- A mixture-of-experts base with ~0.6B active parameters (e.g. SmallThinker-4BA0.6B): the only route to "4B-class
  model at 0.6B-class speed" on a CPU.
- Restricting the vocabulary projection to tokens that can appear in the answer (the input text plus JSON and
  relation names): removes most of the 26% / 10% that sparsity cannot touch; needs a custom output kernel.
