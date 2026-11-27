# Deploying RE-Verify (CPU only, about 1.2 GB of RAM)

The BHIMM model ships as one GGUF file (`BHIMM-0.6B-Q4_K_M.gguf`, 396.7 MB) plus the small `reverify` Python package
(prompt, runtime, verifier). It runs fully offline after the first download: no GPU, no API calls.

## 1. Install
Python 3.10+ on Linux, macOS or Windows.
```bash
pip install "re-verify[infer] @ git+https://github.com/groot-code24/verify" \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary=llama-cpp-python
```
The model is published by the pipeline's `publish` stage to `<HF_USER>/BHIMM-0.6B` (private at first). For a
private repo, log in once with `hf auth login` (read token), or download the `.gguf` file and use `--model`.

## 2. Use
**Command line**
```bash
re-verify extract --repo <HF_USER>/BHIMM-0.6B --text "Atlassian acquired Trello in 2017."
re-verify extract --model BHIMM-0.6B-Q4_K_M.gguf --file report.txt        # or pipe text on stdin
```
**Local HTTP API** (binds to 127.0.0.1; put your own authentication in front before exposing it)
```bash
re-verify serve --model BHIMM-0.6B-Q4_K_M.gguf --port 8080
curl -s localhost:8080/extract -H "Content-Type: application/json" -d '{"text": "Atlassian acquired Trello in 2017."}'
curl -s localhost:8080/health
```
**Python**
```python
from reverify.engine import Engine
eng = Engine("BHIMM-0.6B-Q4_K_M.gguf")            # or Engine.from_hub("<HF_USER>/BHIMM-0.6B")
result = eng.extract("Atlassian acquired Trello in 2017.")
# {"relations": [{"subject", "relation", "object", "evidence", "evidence_sentence_ids", "status"}], "abstain", "meta"}
```
Each returned relation has passed the deterministic verifier: both entities occur in the cited evidence sentence(s).

## 3. Settings
| Option | Default | Meaning |
|---|---|---|
| `--mode` | `auto` | `auto`: a document that doesn't fit, or whose answer is cut off, is read in overlapping 8-sentence windows (D-029). `plain`: one prompt per document, the configuration of the frozen final test. Use the mode the model card reports (chosen by the `runtime` stage on dev data). |
| `--threads` | up to 4 | CPU threads. Published latencies use 2. |
| `--n-ctx` | 2048 (`auto`) / 4096 (`plain`) | Context size. Smaller context = smaller KV cache = less RAM. |
| `--hedge` | off | Also drop relations whose only evidence contains hedge/negation cues (pipeline B+). |
| `--kv-cache` | `f16` | `q8_0` saves about 0.13 GB but is **not recommended**: on 50 held-out documents it measured F1 0.344 vs 0.414 and was slower (mean 29.1 s vs 20.0 s), because more answers were cut off. |

**Memory (measured):** peak resident memory of the whole process (model, KV cache, Python) was 1.21 GB over 349
held-out documents and 1.13 GB over 50 (runtime `auto`, n_ctx 2048, 2 Colab CPU threads). Check your own machine
with `re-verify bench --model BHIMM-0.6B-Q4_K_M.gguf`.

**Against untuned Qwen 0.6B-2B on the same CPU:** the report's "CPU head-to-head" table (D-030) runs every model as
a q4_k_m GGUF on the same llama.cpp runtime and machine and lists file size, peak RAM, latency and F1 with
paired-bootstrap verdicts. Measured there: RE-Verify 397 MB file / 1.13 GB peak RAM / F1 0.414; untuned Qwen3-0.6B 484 MB / 1.38 GB / 0.000;
Qwen3-1.7B 1,282 MB / 2.58 GB / 0.054; Qwen2.5-1.5B-Instruct 986 MB / 1.92 GB / 0.000.

**Speed (measured, 2 Colab CPU threads):** median 6.5 s per held-out Re-DocRED dev document in `auto` mode (2.2 s
on the shorter test documents in `plain` mode); long documents with many relations take up to about 90 s. One request is processed at a time per server process; run several
processes for parallel load (each needs its own ~1 GB).

## 4. Demo Space
`PUBLISH = True` in the notebook creates a Gradio Space (free CPU) that runs this same `Engine` with the chosen runtime.

## 5. Limits (read before relying on results)
English only; one fixed ontology of relations; trained on Wikipedia-style and template text; not a fact checker.
Accuracy, unsupported rates and comparisons are on the model card, measured under the pre-registered protocol.
