"""`re-verify`: run the model on a laptop or server CPU. No GPU, no internet after the first download.

    re-verify extract --repo USER/BHIMM-0.6B --text "Atlassian acquired Trello in 2017."
    re-verify extract --model BHIMM-0.6B-Q4_K_M.gguf --file report.txt          # or text on stdin
    re-verify serve   --repo USER/BHIMM-0.6B --port 8080            # POST {"text": "..."} to /extract
    re-verify bench   --model BHIMM-0.6B-Q4_K_M.gguf                            # RAM and speed on this machine

The server binds to 127.0.0.1 by default (local use). Expose it only behind your own authentication.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from reverify.engine import DEFAULT_GGUF, KV_CACHES, LOW_RAM, MODES, Engine, peak_rss_mb

MAX_BODY = 1_000_000  # bytes; longer texts should be split by the caller

BENCH_TEXT = ("Daniel Ek and Martin Lorentzon founded Spotify in 2006. Melanie Perkins is the chief executive officer "
              "of Canva. Atlassian acquired Trello in 2017. Siemens is reportedly considering an investment in a "
              "robotics startup. Sequoia Capital led a funding round in Stripe.")


def build_engine(a) -> Engine:
    kw = dict(mode=a.mode, threads=a.threads, n_ctx=a.n_ctx, window=a.window, overlap=a.overlap,
              no_think=not a.think, hedge_filter=a.hedge, kv_cache=a.kv_cache)
    if getattr(a, "low_ram", False):
        kw.update(LOW_RAM)
    if a.model:
        return Engine(a.model, **kw)
    if a.repo:
        return Engine.from_hub(a.repo, a.file_name, **kw)
    raise SystemExit("give --model PATH.gguf or --repo HF_USER/REPO")


def cmd_extract(a):
    eng = build_engine(a)
    if a.text is not None:
        text = a.text
    elif a.file:
        text = open(a.file, encoding="utf-8").read()
    else:
        text = sys.stdin.read()
    print(json.dumps(eng.extract(text), ensure_ascii=False, indent=None if a.compact else 2))


def make_handler(eng: Engine, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                return self._send(200, {"status": "ok", "mode": eng.mode, "peak_rss_mb": peak_rss_mb()})
            self._send(404, {"error": "use POST /extract or GET /health"})

        def do_POST(self):  # noqa: N802
            if self.path != "/extract":
                return self._send(404, {"error": "use POST /extract"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413 if n > MAX_BODY else 400, {"error": f"body must be 1..{MAX_BODY} bytes of JSON"})
            try:
                req = json.loads(self.rfile.read(n))
                text = req["text"] if isinstance(req, dict) else None
                if not isinstance(text, str):
                    raise ValueError
            except (ValueError, KeyError):
                return self._send(400, {"error": 'send JSON like {"text": "..."}'})
            with lock:  # one llama.cpp context: one request at a time
                out = eng.extract(text, hedge_filter=req.get("hedge_filter"))
            self._send(200, out)

        def log_message(self, fmt, *args):  # quiet: no request bodies in logs
            sys.stderr.write(f"[serve] {self.command} {self.path} {args[1] if len(args) > 1 else ''}\n")
    return Handler


def cmd_serve(a):
    eng = build_engine(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng, threading.Lock()))
    print(f"[serve] http://{a.host}:{a.port}  POST /extract  GET /health  (mode {eng.mode}, load {eng.load_s} s)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_bench(a):
    eng = build_engine(a)
    eng.extract(BENCH_TEXT)  # warm-up
    times = []
    for _ in range(a.repeat):
        t0 = time.perf_counter()
        out = eng.extract(BENCH_TEXT)
        times.append(time.perf_counter() - t0)
    times.sort()
    from reverify.speed import measure, speed_prompt
    tps = measure(eng.llm, speed_prompt(eng.no_think))  # tokens/s for reading the prompt and writing the answer
    print(json.dumps({"prompt_tok_s": tps.get("prompt_tok_s"), "gen_tok_s": tps.get("gen_tok_s"), "mode": eng.mode, "n_ctx": eng.n_ctx, "kv_cache": eng.kv_cache, "load_s": eng.load_s, "repeats": a.repeat,
                      "p50_s": round(times[len(times) // 2], 3), "max_s": round(times[-1], 3),
                      "peak_rss_mb": peak_rss_mb(), "relations": len(out["relations"])}, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="re-verify", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("extract", cmd_extract), ("serve", cmd_serve), ("bench", cmd_bench)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--model", help="local .gguf file")
        p.add_argument("--repo", help="Hugging Face model repo (downloaded once, then cached)")
        p.add_argument("--file-name", default=DEFAULT_GGUF, help=f"GGUF file in --repo (default {DEFAULT_GGUF})")
        p.add_argument("--mode", choices=MODES, default="auto")
        p.add_argument("--threads", type=int, default=None, help="CPU threads (default: up to 4)")
        p.add_argument("--n-ctx", type=int, default=None)
        p.add_argument("--window", type=int, default=8)
        p.add_argument("--overlap", type=int, default=2)
        p.add_argument("--hedge", action="store_true", help="drop relations whose only evidence has hedge/negation cues")
        p.add_argument("--kv-cache", choices=KV_CACHES, default="f16",
                       help="q8_0 = quantized KV cache: about 0.13 GB less RAM but measured lower accuracy and "
                            "slower (D-030); not recommended")
        p.add_argument("--think", action="store_true", help="for non-Qwen3 bases only (default: Qwen3 no-think format)")
        p.add_argument("--low-ram", action="store_true",
                       help="opt-in preset: 1024-token context read in windows, smaller batch, q8_0 KV cache (about a "
                            "third less RAM measured on a 0.6B model; slower; accuracy measured separately)")
        if name == "extract":
            p.add_argument("--text")
            p.add_argument("--file")
            p.add_argument("--compact", action="store_true")
        if name == "serve":
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8080)
        if name == "bench":
            p.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
