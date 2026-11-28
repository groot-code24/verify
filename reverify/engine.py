"""Deployable RE-Verify runtime: text in, verified relations out, on a CPU, in about 1 GB of RAM.

    from reverify.engine import Engine
    eng = Engine.from_hub("USER/BHIMM-0.6B")          # or Engine("BHIMM-0.6B-Q4_K_M.gguf")
    eng.extract("Atlassian acquired Trello in 2017.")             # {"relations": [...], "abstain": False, "meta": {...}}

The same code serves the CLI (`re-verify`), the local HTTP server, the demo Space and the `auto` evaluation runs, so
what is measured is what is deployed.

Modes (DECISIONS.md D-029):
- `plain`: the configuration of the frozen final test: the whole document in one prompt, n_ctx 4096.
- `auto`:  the whole document when it fits; if it does not fit the context, or the answer is cut off at `max_tokens`
  (21% of Re-DocRED test documents in plain mode), the document is read in overlapping sentence windows and the
  relations are merged. Documents that fit and finish give exactly the plain-mode answer. Smaller context (2048) means
  a smaller KV cache, i.e. less RAM.
"""
from __future__ import annotations

import json
import os
import time

from reverify.format import parse_output, split_sentences, system_prompt, to_public_json, user_prompt
from reverify.verifier import norm, verify

DEFAULT_GGUF = "BHIMM-0.6B-Q4_K_M.gguf"  # published name of the tested q4_k_m file (D-033)
MODES = ("plain", "auto")
KV_CACHES = ("f16", "q8_0")  # q8_0: opt-in low-RAM KV cache (about half its size); changes outputs slightly (D-030)


# Opt-in low-RAM preset (D-035), measured 2026-11-28 on a 4-bit Qwen3-0.6B (2 threads): peak RAM 1182 MB at the
# defaults (n_ctx 4096, n_batch 512, f16 KV) vs 756 MB with this preset; 64 written tokens took 4.8 s vs 3.7 s. A
# 1024-token context reads longer documents in windows, which changes accuracy: measured separately, never the default.
LOW_RAM = {"mode": "auto", "n_ctx": 1024, "n_batch": 128, "kv_cache": "q8_0"}


def llama_kwargs(model_path, n_ctx: int, threads: int, kv_cache: str = "f16", n_batch: int = 512) -> dict:
    """Constructor arguments of llama_cpp.Llama, shared by the engine and the evaluation runner. The model file is
    memory-mapped (llama.cpp's default): its pages are read from disk on demand and shared between processes."""
    if kv_cache not in KV_CACHES:
        raise ValueError(f"kv_cache must be one of {KV_CACHES}")
    kw = dict(model_path=str(model_path), n_ctx=n_ctx, n_threads=threads, n_batch=n_batch, verbose=False, seed=0)
    if kv_cache == "q8_0":  # a quantized V cache needs flash attention in llama.cpp
        kw.update(flash_attn=True, type_k=8, type_v=8)  # 8 = GGML_TYPE_Q8_0
    return kw


def chatml(system: str, user: str, no_think: bool) -> str:
    p = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    return p + ("<think>\n\n</think>\n\n" if no_think else "")


def default_threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process (the whole runtime: model, KV cache, Python)."""
    try:
        import resource
        import sys
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024 / (1024 if sys.platform == "darwin" else 1), 1)  # macOS reports bytes
    except (ImportError, AttributeError):
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2**20, 1)  # Windows
        except Exception:  # noqa: BLE001
            return None


class Engine:
    def __init__(self, model_path: str | None = None, mode: str = "auto", threads: int | None = None,
                 n_ctx: int | None = None, window: int = 8, overlap: int = 2, max_tokens: int = 512,
                 no_think: bool = True, hedge_filter: bool = False, kv_cache: str = "f16", llm=None,
                 n_batch: int = 512):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if kv_cache not in KV_CACHES:
            raise ValueError(f"kv_cache must be one of {KV_CACHES}")
        if not 0 <= overlap < window:
            raise ValueError("need 0 <= overlap < window")
        self.mode, self.window, self.overlap, self.max_tokens = mode, window, overlap, max_tokens
        self.n_ctx = n_ctx or (4096 if mode == "plain" else 2048)
        self.no_think, self.hedge_filter, self.kv_cache = no_think, hedge_filter, kv_cache
        self.system = system_prompt(with_definitions=False)
        t0 = time.perf_counter()
        if llm is None:
            from llama_cpp import Llama
            llm = Llama(**llama_kwargs(model_path, self.n_ctx, threads or default_threads(), kv_cache, n_batch))
        self.llm = llm
        self.load_s = round(time.perf_counter() - t0, 2)

    @classmethod
    def from_hub(cls, repo: str, filename: str = DEFAULT_GGUF, **kw) -> "Engine":
        from huggingface_hub import hf_hub_download
        return cls(hf_hub_download(repo, filename), **kw)

    # ------------------------------------------------------------------ model calls
    def prompt(self, sents: list[str]) -> str:
        return chatml(self.system, user_prompt(sents), self.no_think)

    def n_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def fits(self, sents: list[str]) -> bool:
        return self.n_tokens(self.prompt(sents)) + self.max_tokens <= self.n_ctx

    def complete(self, sents: list[str]) -> dict:
        """One greedy completion; the same call as the evaluation runner (no grammar, short prompt)."""
        t0 = time.perf_counter()
        out = self.llm.create_completion(self.prompt(sents), max_tokens=self.max_tokens, temperature=0.0, top_k=1,
                                         stop=["<|im_end|>"])
        text = out["choices"][0]["text"]
        rels, ok = parse_output(text)
        return {"raw": text, "relations": rels, "parse_ok": ok, "latency_s": round(time.perf_counter() - t0, 3),
                "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
                "finish_reason": out["choices"][0]["finish_reason"]}

    # ------------------------------------------------------------------ windows
    def spans(self, sents: list[str], window: int | None = None) -> list[tuple[int, int]]:
        """Overlapping sentence windows that each fit the context (a window shrinks around very long sentences)."""
        window = window or self.window
        overlap = min(self.overlap, window - 1)
        spans, st, n = [], 0, len(sents)
        while st < n:
            size = min(window, n - st)
            while size > 1 and not self.fits(sents[st:st + size]):
                size -= 1
            spans.append((st, st + size))
            if st + size >= n:
                break
            st += max(1, size - overlap)
        return spans

    def windowed(self, sents: list[str], spent: dict | None = None) -> dict:
        # a cut-off document no longer than one window is split in halves: re-reading it whole would be cut off again
        window = self.window if len(sents) > self.window else max(1, (len(sents) + 1) // 2)
        merged, seen, raws = [], set(), []
        tot = {"latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
        for k in tot:
            tot[k] += (spent or {}).get(k, 0)
        ok_all, cut, skipped = True, False, 0
        for st, en in self.spans(sents, window):
            if not self.fits(sents[st:en]):  # one sentence longer than the context: cannot be read, say so
                skipped += 1
                continue
            o = self.complete(sents[st:en])
            raws.append(o["raw"])
            for k in tot:
                tot[k] += o[k]
            ok_all &= o["parse_ok"]
            cut |= o["finish_reason"] == "length"
            for r in o["relations"]:
                ev = [st + i for i in r.get("ev", []) if isinstance(i, int) and 0 <= i < en - st]
                key = (norm(r["s"]), r["r"], norm(r["o"]))
                if key in seen:
                    continue
                seen.add(key)
                merged.append({**r, "ev": ev})
        return {"raw": json.dumps({"relations": merged}, ensure_ascii=False), "relations": merged, "parse_ok": ok_all,
                "latency_s": round(tot["latency_s"], 3), "prompt_tokens": tot["prompt_tokens"],
                "completion_tokens": tot["completion_tokens"], "finish_reason": "length" if cut else "stop",
                "windows": len(raws), "skipped_sentences": skipped, "window_raw": raws}

    def run(self, sents: list[str]) -> dict:
        """Raw model result for a list of sentences (the evaluation format of reverify.inference.llamacpp_runner)."""
        if self.mode == "plain":
            return {**self.complete(sents), "windows": 1}
        spent = None
        if self.fits(sents):
            o = self.complete(sents)
            if o["finish_reason"] != "length":
                return {**o, "windows": 1}
            spent = o  # cut off: its time and tokens count, its partial answer is replaced by the windows
        return self.windowed(sents, spent)

    # ------------------------------------------------------------------ public API
    def extract(self, text: str | list[str], hedge_filter: bool | None = None) -> dict:
        sents = split_sentences(text) if isinstance(text, str) else [s for s in text if s.strip()]
        if not sents:
            return {"relations": [], "abstain": True, "meta": {"sentences": 0}}
        o = self.run(sents)
        rels, _ = parse_output(o["raw"])
        res = verify(rels, sents, hedge_filter=self.hedge_filter if hedge_filter is None else hedge_filter)
        out = to_public_json(res.kept, sents)
        out["meta"] = {"sentences": len(sents), "windows": o["windows"], "latency_s": o["latency_s"],
                       "output_tokens": o["completion_tokens"], "cut_off": o["finish_reason"] == "length",
                       "dropped_by_verifier": len(res.dropped), "mode": self.mode, "kv_cache": self.kv_cache}
        return out
