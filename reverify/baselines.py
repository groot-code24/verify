"""Untuned Qwen 0.6B-4B models vs RE-Verify, on the same data and with the same claim rule (DECISIONS.md D-028).

    python -m reverify.pipeline baselines --profile configs/pipeline_colab_t4.yaml --state-repo USER/re-verify-state
    python -m reverify.pipeline cpu_bench --profile configs/pipeline_colab_t4.yaml --state-repo USER/re-verify-state

`baselines` (GPU): accuracy of the untuned models, fp16, generous settings. `cpu_bench` (CPU, D-030): every model as a
q4_k_m GGUF on the same llama.cpp runtime and 2 threads: speed, peak RAM, file size, and F1 on 50 held-out documents.

Everything is fixed in configs/baselines_qwen.yaml before the first run. Runs resume (finished sets are skipped,
partial generations are uploaded by the heartbeat) and land in the same state repo; the report gets a section.
The frozen test sets are only used after RE-Verify's own final test is done, so they cannot influence it.
"""
from __future__ import annotations

from pathlib import Path

import json
import random

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SPEED = ROOT / "results" / "speed"  # not results/runs: these are not evaluation runs (rescore.py reads every run there)
CFG = ROOT / "configs" / "baselines_qwen.yaml"


def load_cfg(path: Path = CFG) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def ctx_cfg(ctx) -> dict:
    """The comparison of the active profile: configs/baselines_qwen.yaml (BHIMM-0.6B) unless the profile names another
    (BHIMM-4B: configs/baselines_bhimm4b.yaml, D-035)."""
    return load_cfg(ROOT / ctx.profile.get("baselines", "configs/baselines_qwen.yaml"))


def planned_sets(profile: dict, cfg: dict, final_done: bool) -> list[tuple[str, int]]:
    sets = list(profile["dev_sets"].items()) if cfg["dev"] else []
    if cfg.get("holdout") and profile.get("runtime"):
        sets += list(profile["runtime"]["holdout"].items())
    if cfg["test"] and final_done:
        sets += list(profile["final"]["sets"].items())
    return sets


def run(ctx) -> dict:
    from reverify import pipeline as P
    cfg = ctx_cfg(ctx)
    final_done = ctx.stage_status("final_test") == "done"
    if not final_done:
        print("[baselines] RE-Verify's final test is not done yet: only dev sets now; the test sets follow on a later "
              "run (they are never used before RE-Verify's own test run).", flush=True)
    sets = planned_sets(ctx.profile, cfg, final_done)
    if any(s == "challenge_v1" for s, _ in sets) and not P._challenge_file(ctx):
        print("[baselines] challenge_v1.jsonl not available: skipped for now (upload it to /content, see the runbook).")
        sets = [(s, l) for s, l in sets if s != "challenge_v1"]
    done = {}
    vram = P.gpu_mem_gb()
    for m in cfg["models"]:
        todo = [(s, l) for s, l in sets if not (RUNS / f"{P.run_id(m['tag'], s, l)}.json").exists()]
        done[m["tag"]] = len(sets) - len(todo)
        if not todo:
            continue
        if vram < m.get("min_vram_gb", 0):
            print(f"[baselines] {m['base']} needs a GPU with >= {m['min_vram_gb']} GB (this one: {vram:.0f} GB): skipped "
                  "for now. Run this cell again on an A100 (or L4) runtime.", flush=True)
            continue
        P._prefetch(m["base"])
        live = [ROOT / "results" / sub / f"{P.run_id(m['tag'], s, l)}{ext}" for s, l in todo
                for sub, ext in (("runs", ".json"), ("raw_outputs", ".jsonl"), ("raw_outputs", ".partial.jsonl"))]
        ctx.live_files.update(live)
        try:
            P.sh([P.PY, "-m", "reverify.eval.hf_eval", "--base", m["base"], "--tag", m["tag"],
                  "--sets", *P.sets_arg(dict(todo)), "--batch", m.get("batch", cfg["batch"]), "--max-new-tokens", cfg["max_new_tokens"],
                  "--prompt", cfg["prompt"], *(["--no-think"] if m["no_think"] else []),
                  *(["--quant4"] if m.get("quant4") else [])])
        finally:
            ctx.live_files.difference_update(live)
        for s, l in todo:
            ctx.push_ws(RUNS / f"{P.run_id(m['tag'], s, l)}.json")
            ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{P.run_id(m['tag'], s, l)}.jsonl")
        done[m["tag"]] = len(sets)
    return done


def _cell(ctx, name, lim, ours_rid, base_rid, tag) -> str:
    from reverify.report import _run, compare_runs
    r = _run(base_rid)
    if not r:
        return "–"
    f1 = r["B_verifier"]["micro_f1"]
    if not _run(ours_rid):
        return f"{f1:.3f}"
    c = compare_runs(name, lim, ours_rid, base_rid, other="Qwen")
    lo, hi = c["delta_ci95"]
    return f"{f1:.3f} · Δ {c['mean_delta']:+.3f} [{lo:+.2f}, {hi:+.2f}] → {c['verdict']}"


def with_challenge_file(ctx, groups: list) -> list:
    """Comparisons on challenge_v1 need its items on disk. A fresh runtime (e.g. the CPU session that publishes) has
    not downloaded them yet: fetch them from the PRIVATE state repo, or leave that column out (failed publish,
    2026-11-27)."""
    from reverify.pipeline import _challenge_file
    if not any(s == "challenge_v1" for _, sets, *_ in groups for s, _ in sets) or _challenge_file(ctx):
        return groups
    print("[report] challenge_v1.jsonl unavailable: challenge_v1 comparisons left out of this section.", flush=True)
    return [(g, [(s, l) for s, l in sets if s != "challenge_v1"], *rest) for g, sets, *rest in groups]


def report_section(ctx) -> list[str]:
    from reverify.pipeline import run_id
    from reverify.report import _run
    cfg, sel = ctx_cfg(ctx), ctx.status.get("selected")
    if not sel:
        return []
    groups = [("dev", list(ctx.profile["dev_sets"].items()), sel["tag"], "transformers fp16 GPU, same as the baselines"),
              ("final test", list(ctx.profile["final"]["sets"].items()), f"FINAL_{sel['tag']}",
               "RE-Verify as tested: q4_k_m GGUF, plain runtime, 2-thread CPU; baselines fp16 on a GPU")]
    rt = sel.get("runtime")
    if rt and ctx.profile.get("runtime"):
        groups.append(("held-out Re-DocRED dev", list(ctx.profile["runtime"]["holdout"].items()),
                       f"RT_{rt['mode']}_{sel['tag']}", f"RE-Verify as deployed: q4_k_m GGUF, {rt['mode']} runtime, 2-thread CPU"))
    groups = with_challenge_file(ctx, groups)
    cpu = cpu_section(ctx, cfg, sel)
    if not any(_run(run_id(m["tag"], s, l)) for m in cfg["models"] for _, sets, _, _ in groups for s, l in sets):
        return cpu
    L = ["", f"## {cfg.get('title', 'Untuned Qwen baselines, 0.6B-4B (pre-registered, D-028; 4B added by D-032)')}", "",
         "Micro F1, pipeline B (same verifier for every model). Baselines get the full prompt (definitions + one example) "
         f"and {cfg['max_new_tokens']} new tokens. Each cell: baseline F1 · paired-bootstrap Δ (RE-Verify − baseline) "
         "CI95 → verdict under the fixed claim rule.", ""]
    for gname, sets, ours_tag, note in groups:
        L += [f"**{gname}** ({note})", "", "| Model | " + " | ".join(f"{s} (n={l or 'all'})" for s, l in sets) + " |",
              "|---" * (len(sets) + 1) + "|"]
        ours = [_run(run_id(ours_tag, s, l)) for s, l in sets]
        L.append(f"| RE-Verify `{sel['tag']}` | " + " | ".join(f"{r['B_verifier']['micro_f1']:.3f}" if r else "–" for r in ours) + " |")
        for m in cfg["models"]:
            cells = [_cell(ctx, s, l, run_id(ours_tag, s, l), run_id(m["tag"], s, l), m["tag"]) for s, l in sets]
            L.append(f"| {m['base']} (untuned{', 4-bit NF4' if m.get('quant4') else ''}) | " + " | ".join(cells) + " |")
        L.append("")
    return L + cpu


# ====================================================================== CPU head-to-head (D-030)
def cpu_systems(sel: dict, cfg: dict, no_think: bool) -> list[dict]:
    """The pre-registered CPU runs (configs/baselines_qwen.yaml `cpu_bench`). Pure: no I/O."""
    from reverify.pipeline import run_id
    cb, rt = cfg["cpu_bench"], sel["runtime"]
    (s, lim), = cb["set"].items()
    common = ["--data", s, "--limit", lim or 0, "--threads", cb["threads"], "--max-tokens", cb["max_tokens"], "--no-grammar"]
    ours = common + ["--short-prompt", "--mode", rt["mode"], "--n-ctx", rt["n_ctx"], "--window", rt["window"],
                     "--overlap", rt["overlap"], *(["--no-think"] if no_think else [])]
    out = [{"tag": f"CPU_RV_{sel['tag']}", "label": f"RE-Verify `{sel['tag']}` (deployed: {rt['mode']}, f16 KV cache)",
            "gguf": sel["gguf"], "args": ours, "ours": True}]
    if cb.get("low_ram_row"):
        out.append({"tag": f"CPU_RVlowram_{sel['tag']}", "label": "RE-Verify, opt-in low-RAM (q8_0 KV cache)",
                    "gguf": sel["gguf"], "args": ours + ["--kv-cache", "q8_0"], "ours": True})
    if cb.get("low_ram_preset"):  # D-035: the full `--low-ram` preset of reverify.engine.LOW_RAM
        from reverify.engine import LOW_RAM
        lr = common + ["--short-prompt", "--mode", LOW_RAM["mode"], "--n-ctx", LOW_RAM["n_ctx"], "--n-batch",
                       LOW_RAM["n_batch"], "--kv-cache", LOW_RAM["kv_cache"], "--window", rt["window"], "--overlap",
                       rt["overlap"], *(["--no-think"] if no_think else [])]
        out.append({"tag": f"CPU_RVlowramP_{sel['tag']}", "label": "RE-Verify, opt-in `--low-ram` preset",
                    "gguf": sel["gguf"], "args": lr, "ours": True})
    for m in (m for m in cfg["models"] if m.get("cpu", True)):  # cpu: false = too large for a laptop-class CPU run
        out.append({"tag": f"CPU_{m['tag']}", "label": f"{m['base']} (untuned, full prompt)", "base": m["base"],
                    "gguf": f"exports/baselines/{m['tag']}/{m['tag']}-{cb['quant']}.gguf",
                    "args": common + ["--mode", "plain", "--n-ctx", cb["n_ctx_baselines"],
                                      *(["--no-think"] if m["no_think"] else [])], "ours": False})
    for x in out:
        x["rid"] = run_id(x["tag"], s, lim)
    return out


def baseline_gguf(ctx, sysd: dict, quant: str) -> Path:
    """Untuned base model -> GGUF -> quantized, at the same pinned llama.cpp commit as RE-Verify's own export.
    Rebuilt per session (a few minutes each) rather than stored in the state repo (~1 GB per file)."""
    from reverify import pipeline as P
    out = ROOT / sysd["gguf"]
    if out.exists():
        return out
    d = out.parent
    d.mkdir(parents=True, exist_ok=True)
    lc = P._llama_cpp(ctx)
    from huggingface_hub import snapshot_download
    src = snapshot_download(sysd["base"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])  # no ONNX etc.
    f16 = d / "f16.gguf"
    P.sh([P.PY, lc / "convert_hf_to_gguf.py", src, "--outfile", f16, "--outtype", "f16"])
    P.sh([P.PY, "-m", "reverify.export", "--quantize-only", f16, "--quants", quant, "--out", d])
    (d / f"f16-{quant}.gguf").replace(out)
    f16.unlink(missing_ok=True)
    return out


def run_cpu(ctx) -> dict:
    from reverify import pipeline as P
    cfg, sel = ctx_cfg(ctx), ctx.status.get("selected") or {}
    if not sel.get("runtime") or not sel.get("gguf"):
        print("[cpu_bench] needs the `runtime` stage (17) to be done first: it fixes the deployed configuration that "
              "is compared. Run the pipeline (cell 6) on a CPU runtime, then this cell.", flush=True)
        return {"waiting_for": "runtime"}
    done = {}
    for x in cpu_systems(sel, cfg, ctx.profile["no_think"]):
        run = ROOT / "results" / "runs" / f"{x['rid']}.json"
        if not run.exists():
            gguf = ROOT / x["gguf"] if x["ours"] else baseline_gguf(ctx, x, cfg["cpu_bench"]["quant"])
            raw = ROOT / "results" / "raw_outputs" / f"{x['rid']}.jsonl"
            ctx.live_files.add(raw)  # resumable per document
            try:
                print(f"[cpu_bench] {x['label']}", flush=True)
                P.sh([P.PY, "-m", "reverify.inference.llamacpp_runner", "--model", gguf, "--run-id", x["rid"], *x["args"]])
            finally:
                ctx.live_files.discard(raw)
            ctx.push_ws(run)
            ctx.push_ws(raw)
        sp = speed_file(x)
        if not sp.exists():  # D-032: reading and writing speed in tokens/s, same fixed text for every model
            gguf = ROOT / x["gguf"] if x["ours"] else baseline_gguf(ctx, x, cfg["cpu_bench"]["quant"])
            a = [str(v) for v in x["args"]]
            P.sh([P.PY, "-m", "reverify.speed", "--model", gguf, "--threads", cfg["cpu_bench"]["threads"],
                  "--n-ctx", a[a.index("--n-ctx") + 1], "--out", sp, *(["--no-think"] if "--no-think" in a else []),
                  *(["--kv-cache", "q8_0"] if "--kv-cache" in a else []),
                  *(["--n-batch", a[a.index("--n-batch") + 1]] if "--n-batch" in a else [])])
            ctx.push_ws(sp)
        done[x["tag"]] = True
    return done


def speed_file(sysd: dict) -> Path:
    return SPEED / f"SPEED_{sysd['tag']}.json"


def _latencies(name, lim, rid) -> list[float]:
    from reverify.inference.llamacpp_runner import load_eval_docs
    raw = ROOT / "results" / "raw_outputs" / f"{rid}.jsonl"
    lat = {}
    for line in raw.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        lat[o["doc_id"]] = o["latency_s"]
    return [lat[d["id"]] for d in load_eval_docs(name, lim or None)]


def latency_bootstrap(ours: list[float], other: list[float], n: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap over documents of the mean latency difference (other - ours); > 0 means RE-Verify is faster."""
    assert len(ours) == len(other) and ours
    rng = random.Random(seed)
    k = len(ours)
    deltas = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        deltas.append(sum(other[i] - ours[i] for i in idx) / k)
    deltas.sort()
    lo, hi = deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]
    v = "RE-Verify faster" if lo > 0 else ("baseline faster" if hi < 0 else "not demonstrated")
    return {"delta_ci95": (round(lo, 3), round(hi, 3)), "mean_delta": round(sum(deltas) / n, 3), "verdict": v}


def cpu_section(ctx, cfg: dict, sel: dict) -> list[str]:
    from reverify.report import _run, compare_runs
    if not sel.get("runtime") or "cpu_bench" not in cfg:
        return []
    systems = cpu_systems(sel, cfg, ctx.profile["no_think"])
    if not any(_run(x["rid"]) for x in systems):
        return []
    cb = cfg["cpu_bench"]
    (s, lim), = cb["set"].items()
    ref = systems[0]
    L = ["", "## CPU head-to-head: same runtime, same machine (pre-registered, D-030)", "",
         f"{lim} held-out Re-DocRED dev documents; every model a {cb['quant']} GGUF on llama.cpp, {cb['threads']} CPU "
         f"threads, at most {cb['max_tokens']} output tokens. Latency per document includes reading the prompt. "
         "Speed Δ: baseline − RE-Verify mean latency, paired bootstrap CI95 → verdict. F1 Δ: RE-Verify − baseline under "
         f"the claim rule above; on {lim} documents it is supporting evidence only.", "",
         "Read / write tok/s: llama.cpp's own counters on one fixed synthetic text (about 500 prompt tokens, at most "
         "128 written), the same for every model (D-032).", "",
         "| System | GGUF | n_ctx | Peak RAM | Read / write tok/s | Mean latency | p50 | Speed Δ (s) | Micro F1 | F1 Δ |",
         "|---" * 10 + "|"]
    lat_ref = _latencies(s, lim, ref["rid"]) if _run(ref["rid"]) else None
    for x in systems:
        r = _run(x["rid"])
        if not r:
            L.append(f"| {x['label']} |" + " – |" * 9)
            continue
        e, m = r["efficiency"], r["meta"]
        speed = f1d = "–"
        if lat_ref and x is not ref:
            lb = latency_bootstrap(lat_ref, _latencies(s, lim, x["rid"]))
            speed = f"{lb['mean_delta']:+.2f} [{lb['delta_ci95'][0]:+.2f}, {lb['delta_ci95'][1]:+.2f}] → {lb['verdict']}"
            if not x["ours"]:
                c = compare_runs(s, lim, ref["rid"], x["rid"], other="Qwen")
                f1d = f"{c['mean_delta']:+.3f} [{c['delta_ci95'][0]:+.2f}, {c['delta_ci95'][1]:+.2f}] → {c['verdict']}"
        sp = json.loads(speed_file(x).read_text()) if speed_file(x).exists() else {}
        tps = f"{sp['prompt_tok_s']:.0f} / {sp['gen_tok_s']:.1f}" if sp.get("gen_tok_s") else "–"
        L.append(f"| {x['label']} | {m['model_bytes'] / 1e6:.0f} MB | {m['n_ctx']} | {m.get('peak_rss_mb')} MB | {tps} | "
                 f"{e['mean_latency_s']} s | {e['p50_latency_s']} s | {speed} | {r['B_verifier']['micro_f1']:.3f} | "
                 f"{f1d} |")
    return L + [""]
