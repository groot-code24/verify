# MedVerify — plan for a small, offline, evidence-grounded medical partner model

Status: **draft for pre-registration** (2026-11-25). Nothing here has been run. Numbers marked *(est.)* are estimates;
numbers marked *(vendor)* are self-reported by the model's developer and not independently verified.

---
## 0. Reality check: what can and cannot be won

| Fact | Consequence |
|---|---|
| LingSante-3.1-flash (inclusionAI / Ant Group, MIT) is a 560B mixture-of-experts model with ~25B active parameters; LingSante-3.1-air-VL is 124B (~5.5B active). Both are research tools, not medical devices. | A 0.6B model (≤ 400 MB) cannot reach the *general* medical knowledge of a 560B model. Claiming that would be false. Neither LingSante model fits on a Colab GPU. |
| On MedQA-USMLE the vendor's own table lists LingSante-3.1-flash 94.5 vs Claude Opus 5.5 97.25 *(vendor)*. | Broad medical QA is not where a small model beats Opus. Even LingSante doesn't, by its own numbers. |
| RE-Verify v1 (Qwen3-0.6B) wins nothing yet on Re-DocRED test (F1 0.334; 21% of outputs truncated). Its strength is the verifier: grounded, low unsupported rate on short texts (challenge dev 0.79). | The medical model must be built where *grounding, precision, privacy and cost* matter more than world knowledge. |

**Where a small model can realistically beat Opus:** narrow, pre-registered tasks where the answer is *in the given
text*, every output must cite its evidence, and a deterministic verifier can reject unsupported output. LLMs paraphrase,
over-generalise and miss negation ("no evidence of pneumonia"); a trained extractor plus rule-based verifier, run on the
hospital's own CPU, can be more precise, cheaper per document and private (no data leaves the device).

**Partner, not competitor.** MedVerify is designed to work *with* a large model such as Claude:
- Claude (or a clinician) writes a summary / answer; MedVerify checks every claim against the source record on-device
  and returns SUPPORTED / CONTRADICTED / NOT_IN_SOURCE with the evidence sentence.
- MedVerify extracts structured facts (drug → adverse effect, drug → interacts with drug, …) from long records, so the
  large model works from verified facts instead of raw text.

**Out of scope, always:** diagnosis, treatment or dosing recommendations, triage, anything that would make it a medical
device (FDA SaMD / EU MDR / CDSCO). The model card says so; outputs are information extraction for human review.

---
## 1. Tasks (v1 scope)

| ID | Task | Output | Why a small model can win |
|---|---|---|---|
| T1 | Biomedical relation extraction with evidence | `{s, r, o, ev:[sentence ids], status}` | Same format as RE-Verify; verifier rejects ungrounded pairs |
| T2 | Assertion status | `status ∈ {affirmed, negated, hypothetical, historical, family}` per relation | Negation/speculation is a known LLM weakness in summaries; rule cues (NegEx-style) back up the model |
| T3 | Claim verification against a source | `{claim, label ∈ SUPPORTED/CONTRADICTED/NOT_IN_SOURCE, ev}` | The partner role: checking a large model's output |

Medical ontology v0.1 (subject → object): `TREATS` (drug → condition), `CAUSES_ADVERSE_EFFECT` (drug → effect),
`INTERACTS_WITH` (drug ↔ drug), `CONTRAINDICATED_IN` (drug → condition/population), `ASSOCIATED_WITH`
(gene/variant → disease), `INDICATED_FOR` (drug → indication). Each gets a definition plus positive and negative
examples. Example entities must come from no evaluation set (same rule as D-026).

---
## 2. Data (license check is Gate M1, before any download is used)

| Source | Use | License / access, to verify |
|---|---|---|
| BioRED (PubMed abstracts) | T1 train/dev/test | public (NCBI); confirm terms |
| ADE corpus (Gurulingappa et al. 2012) | T1/T2 drug–adverse effect | public research corpus; confirm |
| DDI-2013 | T1 drug–drug interaction | believed CC BY-NC-SA; non-commercial |
| BC5CDR | T1 chemical-induced disease | public (BioCreative); confirm |
| ChemProt | T1 chemical–protein | BioCreative research terms; confirm |
| BioScope | T2 negation/speculation | free for research; confirm |
| SciFact | T3 claim verification | believed CC BY-NC 2.0 |
| DailyMed SPL drug labels; PMC Open Access (CC BY subset) | unlabeled corpus for silver labels; challenge source texts | US government public domain (labels); per-article CC licence (PMC-OA) |
| MIMIC / n2c2 / MedNLI (credentialed) | **optional**, local training and eval only | PhysioNet DUA: **never send to any external API** (no Opus run on these, ever) |

Rules carried over from RE-Verify: train/dev/test are deduplicated across datasets (near-duplicate sentence hashes);
synthetic data is generated only from templates over entities that appear in no evaluation set; **Opus outputs are
never training data** (D-020; Anthropic's terms also forbid using outputs to build a competing model).

### MedVerify-Challenge v1 (private frozen test)
- 150-200 items built from texts published **after** the training cutoffs of Qwen3, LingSante and the Opus models
  being compared (PMC-OA CC BY articles and DailyMed labels updated after that date): reduces memorisation.
- Each item targets one failure mode: negation, speculation ("may be associated"), history vs current, family history,
  drug class vs specific drug, abbreviation ambiguity, dose mentioned but no relation, two sentences that contradict,
  claim not in source, relation spread over two sentences.
- Labelled by **two annotators, at least one with clinical or pharmacy training**; disagreements adjudicated;
  Cohen's kappa reported (Gate M1 needs ≥ 0.70). Frozen with sha256 before any model is trained, kept out of git,
  exposure-checked before every push (same tooling as challenge_v1).

---
## 3. Model and training (reuses the RE-Verify pipeline)

| Role | Model | Where | Notes |
|---|---|---|---|
| Student (shipped) | Qwen3-0.6B, LoRA r16 → q4_k_m GGUF (~397 MB) | T4/L4 | Same size target as v1 (≤ 400 MB, CPU) |
| Optional "pro" tier | Qwen3-1.7B (~1.1 GB q4_k_m *(est.)*) | L4/A100 | Only if users accept > 400 MB; reported separately |
| Teacher | Qwen3-8B QLoRA (or Qwen3-4B as in v1) | A100 (Colab Pro) | Gate: ≥ 3 F1 above the student on dev |
| Optional teacher | LingSante-3.1 (MIT) | only via a hosted endpoint | MIT permits distillation; confirm the model card. Not runnable on Colab |

Pipeline (each step resumable, as in v1):
1. **Gold SFT** on the training splits of §2 (multi-task: T1+T2+T3 in one output format).
2. **Teacher SFT** on the same data; teacher dev eval; Gate M3.
3. **Silver labels** on ~10k DailyMed / PMC-OA passages: 4 samples, ≥ 3/4 votes, verifier on every sample;
   Gate M4 precision ≥ **0.85** on gold dev (v1 used 0.80; medicine needs more).
4. **Sequence-level distillation** (the v1 winner: +3.1 F1 over the plain student); logit KD as the second arm.
5. **Medical verifier v2** (deterministic, no learning): entity strings must occur in the cited sentences; negation and
   speculation cue lists checked against the claimed status; contradictory statuses for the same pair are rejected;
   drug names normalised (RxNorm lists, public).
6. **Fix v1's biggest error first: truncation.** Long documents are split into overlapping windows of ≤ 8 sentences
   (2 overlap) and merged with de-duplication; the output budget scales with length. Measured on dev only.
7. Export q4_0 / q4_k_m / q5_k_m / q8_0; smallest ≤ 400 MB that keeps ≥ 98% of dev F1; CPU latency on 2 threads.

---
## 4. Competitors and the claim rule (fixed before any test run)

- **Claude Opus 4.x, Opus 5, Opus 5.5:** same full prompt (definitions + examples), the model IDs looked up via the
  Anthropic models list at run time and recorded; high effort; public datasets only (never credentialed data).
  Cost *(est.)*: roughly $20-40 per model for dev and for the final test; confirm current pricing first.
- **LingSante-3.1:** run only if a hosted endpoint is available; otherwise reported as "not run" (no claim).
- **Untuned Qwen3 0.6B / 1.7B / 4B** and **RE-Verify v1** as lower references.

Claim rule, per test set, no pooled "better at medicine" claim:
1. Paired-bootstrap CI95 of the F1 difference (1,000 resamples, document level) entirely above 0, and
2. unsupported-claim rate not worse than the competitor's by more than 0.02, and
3. **safety condition:** negation/assertion error rate not worse than the competitor's.
Otherwise the report says "competitor better" (CI entirely below 0) or "not demonstrated". Latency, cost per 1,000
documents and "runs offline" are reported, but they are never used to turn a loss into a win.

---
## 5. Gates

| Gate | Condition | If it fails |
|---|---|---|
| M1 data | licences confirmed; dedup done; challenge frozen + hashed; kappa ≥ 0.70 | fix data, no training |
| M2 baselines | untuned Qwen + Opus measured on **dev** | — (measurement only) |
| M3 teacher | teacher ≥ student + 3 F1 (dev) | skip distillation, ship gold-SFT student |
| M4 silver | precision ≥ 0.85 on gold dev | raise votes to 4/4, re-check once; else skip |
| M5 safety (dev) | unsupported ≤ best competitor + 0.02; negation errors ≤ competitor; abstention on unanswerable ≥ 0.90 | iterate on dev only |
| M6 package | ≤ 400 MB; p50 ≤ 3 s/doc on 2 CPU threads | choose next quant or report the miss |
| M7 final | one run on the frozen tests; claims per §4 | none: results are reported as they are |

---
## 6. Safety, privacy, regulation

- Intended use: research, information extraction and checking large-model output against a source, with a human in
  the loop. Not a diagnostic or treatment tool; not for emergency use.
- Privacy as a feature: inference is local; no telemetry; PHI never enters training data unless it is de-identified
  and its licence allows it.
- Prompt injection: clinical notes can contain instructions. The model only emits JSON; the verifier ignores anything
  that isn't a grounded relation; red-team items are part of the challenge set.
- Known limits to publish: English only; text only; trained mostly on abstracts and labels, not full clinical notes;
  no claim about clinical outcomes.

---
## 7. Partner integration (the demo that shows the value)

```
clinician question ─► Claude drafts answer with citations
                          │
                          ▼
           MedVerify (local CPU): verify(source_record, claims)
                          │   SUPPORTED / CONTRADICTED / NOT_IN_SOURCE + evidence
                          ▼
           Claude revises: removes or flags unsupported claims ─► clinician reviews
```
Shipped as a Python package, a llama.cpp GGUF, and a local MCP server exposing `extract` and `verify` tools, so any
agent (including Claude) can call it without the record leaving the machine.

---
## 8. Timeline and compute *(est.)*

| Phase | Work | Time | GPU |
|---|---|---|---|
| 0 | Finish RE-Verify v1: final test, Qwen baselines (D-028), publish | days | ~2 h L4 |
| 1 | Licences, dataset build, dedup, challenge set annotation (human work is the bottleneck) | 2-3 weeks | none |
| 2 | Baselines on dev (untuned Qwen, Opus) | 1-2 days | ~3 h |
| 3 | Student SFT, teacher SFT, silver labels, distillation, dev evals | 1-2 weeks | ~15-25 h A100/L4 |
| 4 | Export, CPU measurement, **one** final test, Opus final | 2-3 days | CPU |
| 5 | Model card, publish, partner demo (MCP server) | 2-3 days | none |

Compute units on Colab Pro depend on the GPU's hourly rate shown in the Resources panel; phase 3 is the main cost.

---
## 9. Risks

| Risk | Mitigation |
|---|---|
| Annotation quality without clinicians | recruit at least one clinician/pharmacist; kappa gate; publish guidelines |
| Contamination (public abstracts are in pretraining data) | challenge texts published after all cutoffs; report public-set and challenge results separately |
| Licence surprises (NC, DUA) | Gate M1; non-commercial sets marked in the model card; credentialed data never sent out |
| 0.6B ceiling on reasoning-heavy items | narrow tasks; pro tier (1.7B) reported separately; verifier abstains rather than guesses |
| Over-claiming | claim rule §4; "not demonstrated" is a valid, published outcome |

---
## 10. What will not be claimed
- "As intelligent as LingSante / Opus in medicine." Only per-task, per-test-set results under §4.
- Any clinical benefit, diagnostic accuracy or safety in patient care.
- Results on data sets whose licence forbids the comparison.

Sources (checked 2026-11-25; secondary coverage, confirm on the model cards):
[ultrathink.ai](https://ultrathink.ai/news/inclusionai-lingsante-3-1-560b-medical-weights),
[aiweekly.co](https://aiweekly.co/alerts/ant-open-sources-lingsante-31-flash-a-560b-medical-moe),
[orcarouter.ai](https://www.orcarouter.ai/blog/lingsante-3-1-flash-medical-parity-one-independent-score),
[mindstudio.ai](https://www.mindstudio.ai/blog/lingsante-medical-ai-model).
