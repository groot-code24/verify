"""Raw llama.cpp throughput of a GGUF file: prompt reading and answer writing, in tokens per second (D-032).

    python -m reverify.speed --model reverify-q4_k_m.gguf --threads 2

Latency per document (the CPU head-to-head) mixes two speeds: reading the prompt (prefill, many tokens per step) and
writing the answer (one token per step). This measures both separately with llama.cpp's own counters, on one fixed
synthetic text (no evaluation data), the same for every model: 1 warm-up + `repeats` runs, median reported.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

SPEED_TEXT = " ".join([
    "Daniel Ek and Martin Lorentzon founded Spotify in 2006.",
    "Melanie Perkins is the chief executive officer of Canva.",
    "Atlassian acquired Trello in 2017.",
    "Sequoia Capital led a funding round in Stripe.",
    "Ingvar Kamprad founded IKEA in 1943.",
    "Siemens is reportedly considering an investment in a robotics startup.",
] * 6)  # about 500 prompt tokens with the short system prompt


def measure(llm, prompt: str, max_tokens: int = 128, repeats: int = 3) -> dict:
    import llama_cpp
    rows = []
    for i in range(repeats + 1):
        llm.reset()  # no prefix cache: every run reads the whole prompt
        llama_cpp.llama_perf_context_reset(llm.ctx)
        llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0, top_k=1)
        d = llama_cpp.llama_perf_context(llm.ctx)
        if i and d.t_p_eval_ms > 0 and d.t_eval_ms > 0:  # run 0 is the warm-up
            rows.append({"prompt_tokens": d.n_p_eval, "prompt_tok_s": d.n_p_eval / (d.t_p_eval_ms / 1000),
                         "gen_tokens": d.n_eval, "gen_tok_s": d.n_eval / (d.t_eval_ms / 1000)})
    if not rows:
        return {}
    med = lambda k: round(statistics.median(r[k] for r in rows), 1)
    return {"prompt_tokens": rows[0]["prompt_tokens"], "gen_tokens": rows[0]["gen_tokens"], "repeats": len(rows),
            "prompt_tok_s": med("prompt_tok_s"), "gen_tok_s": med("gen_tok_s")}


def speed_prompt(no_think: bool) -> str:
    from reverify.engine import chatml
    from reverify.format import split_sentences, system_prompt, user_prompt
    return chatml(system_prompt(with_definitions=False), user_prompt(split_sentences(SPEED_TEXT)), no_think=no_think)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--kv-cache", choices=("f16", "q8_0"), default="f16")
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--out", default=None, help="write the result as JSON here")
    a = ap.parse_args(argv)
    from llama_cpp import Llama

    from reverify.engine import llama_kwargs
    llm = Llama(**llama_kwargs(a.model, a.n_ctx, a.threads, a.kv_cache, a.n_batch))
    res = {"model": Path(a.model).name, "threads": a.threads, "n_ctx": a.n_ctx, "kv_cache": a.kv_cache, "n_batch": a.n_batch,
           **measure(llm, speed_prompt(a.no_think), a.max_tokens, a.repeats)}
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
