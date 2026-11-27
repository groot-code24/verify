"""RE-Verify demo (Hugging Face Space, CPU).

Runs the deployed runtime itself (reverify.engine.Engine): the same prompt, decoding, sentence windows and
deterministic verifier as the published evaluation. Configuration via Space variables: MODEL_REPO, GGUF_FILE,
NO_THINK ("1" for Qwen3 bases), MODE (plain/auto), N_CTX, WINDOW, OVERLAP, HEDGE, N_THREADS.
"""
import os

import gradio as gr

from reverify.engine import Engine, peak_rss_mb
from reverify.format import split_sentences

MODEL_REPO = os.environ.get("MODEL_REPO", "{{MODEL_REPO}}")
GGUF_FILE = os.environ.get("GGUF_FILE", "{{GGUF_FILE}}")
ENGINE = Engine.from_hub(
    MODEL_REPO, GGUF_FILE, mode=os.environ.get("MODE", "{{MODE}}"), n_ctx=int(os.environ.get("N_CTX", "{{N_CTX}}")),
    window=int(os.environ.get("WINDOW", "{{WINDOW}}")), overlap=int(os.environ.get("OVERLAP", "{{OVERLAP}}")),
    no_think=os.environ.get("NO_THINK", "{{NO_THINK}}") == "1", threads=int(os.environ.get("N_THREADS", "2")),
    hedge_filter=os.environ.get("HEDGE", "{{HEDGE}}") == "1")
MAX_SENTS = 60

EXAMPLES = [
    # Never take examples from an evaluation set (F-036): checked against every benchmark and dev set.
    "Daniel Ek and Martin Lorentzon founded Spotify in 2006. Melanie Perkins is the chief executive officer of Canva. "
    "Atlassian acquired Trello in 2017.",
    "Siemens is reportedly considering an investment in a robotics startup. Analysts expect a decision in May.",
    "Sequoia Capital led a funding round in Stripe. Sequoia Capital does not own Stripe.",
]


def extract(text: str, hedge_filter: bool):
    sents = split_sentences(text)[:MAX_SENTS]
    out = ENGINE.extract(sents, hedge_filter=hedge_filter or None)
    m = out.pop("meta")
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents))
    info = (f"{m['sentences']} sentences | {m.get('latency_s', 0):.1f} s | {m.get('windows', 0)} window(s) | "
            f"{m.get('dropped_by_verifier', 0)} relation(s) dropped by the verifier | model load {ENGINE.load_s} s | "
            f"peak RAM {peak_rss_mb()} MB\n\nSentences as the model saw them:\n{numbered}")
    return out, info


with gr.Blocks(title="{{MODEL_NAME}}") as demo:
    gr.Markdown(
        "# {{MODEL_NAME}}\nEvidence-grounded relation extraction with a compact model on CPU. "
        "Only relations the text **explicitly** states are returned, each with its evidence sentence. "
        "Speculative, planned, negated or implied relations should be omitted. "
        f"Model: `{MODEL_REPO}/{GGUF_FILE}`, runtime `{ENGINE.mode}`. "
        "Research prototype — see the model card for measured accuracy and limits.")
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Text", lines=8, placeholder="Paste a paragraph (English).")
            hedge = gr.Checkbox(label="Also drop relations whose only evidence contains hedge/negation cues", value=False)
            btn = gr.Button("Extract", variant="primary")
            gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column():
            out_json = gr.JSON(label="Verified relations")
            with gr.Accordion("Details", open=False):
                out_info = gr.Textbox(label="Run info", lines=10)
    btn.click(extract, [inp, hedge], [out_json, out_info])

if __name__ == "__main__":
    demo.launch()
