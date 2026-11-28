"""BHIMM-4B: the fine-tuned Qwen3-4B (the stage-3 teacher) evaluated, exported and released as its own model (D-034).

    python -m reverify.pipeline bhimm4b --profile configs/pipeline_colab_t4.yaml --state-repo USER/re-verify-state
    python -m reverify.pipeline bhimm4b ... --publish --model-repo USER/BHIMM-4B --github-url URL --private

On a GPU: accuracy runs (BHIMM-4B fp16 and the pre-registered competitors of configs/bhimm4b.yaml; a competitor that
does not fit the GPU is skipped with a message). On any runtime: the GGUF export, its CPU quality check and the tokens/s
probe; with --publish, the Hub upload. Every step resumes; finished runs are skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
CFG = ROOT / "configs" / "bhimm4b.yaml"
FILE_PREFIX = "BHIMM-4B"


def load_cfg(path: Path = CFG) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def teacher(ctx) -> tuple[str, Path, str]:
    tcfg = ctx.train_cfg("teacher_sft")
    return tcfg["experiment_id"], ctx.adapter(tcfg), ctx.profile["teacher_base"]


def groups(profile: dict, cfg: dict, ttag: str) -> list[tuple[str, list[tuple[str, int]], str]]:
    """(label, sets, BHIMM-4B run tag). Test runs are tagged FINAL_ so the model card's model-index picks them up."""
    out = []
    if cfg.get("holdout") and profile.get("runtime"):
        out.append(("held-out Re-DocRED dev", list(profile["runtime"]["holdout"].items()), f"BHIMM4B_{ttag}"))
    if cfg.get("test"):
        out.append(("final test", list(profile["final"]["sets"].items()), f"FINAL_BHIMM4B_{ttag}"))
    return out


def _hf_eval(ctx, base, tag, todo, extra):
    from reverify import pipeline as P
    if not todo:
        return
    P._prefetch(base)
    live = [ROOT / "results" / sub / f"{P.run_id(tag, s, l)}{ext}" for s, l in todo
            for sub, ext in (("runs", ".json"), ("raw_outputs", ".jsonl"), ("raw_outputs", ".partial.jsonl"))]
    ctx.live_files.update(live)
    try:
        P.sh([P.PY, "-m", "reverify.eval.hf_eval", "--base", base, "--tag", tag, "--sets", *P.sets_arg(dict(todo)), *extra])
    finally:
        ctx.live_files.difference_update(live)
    for s, l in todo:
        ctx.push_ws(RUNS / f"{P.run_id(tag, s, l)}.json")
        ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{P.run_id(tag, s, l)}.jsonl")


def run_gpu(ctx) -> dict:
    from reverify import pipeline as P
    cfg = load_cfg()
    ttag, adapter, base = teacher(ctx)
    if ctx.stage_status("final_test") != "done":
        print("[bhimm4b] BHIMM-0.6B's final test is not done yet; the test sets are used only after it.", flush=True)
        return {"waiting_for": "final_test"}
    gs = groups(ctx.profile, cfg, ttag)
    if any(s == "challenge_v1" for _, sets, _ in gs for s, _ in sets) and not P._challenge_file(ctx):
        print("[bhimm4b] challenge_v1.jsonl not available: skipped for now (upload it to /content, see the runbook).")
        gs = [(g, [(s, l) for s, l in sets if s != "challenge_v1"], t) for g, sets, t in gs]
    o, done = cfg["ours"], {}
    for _, sets, tag in gs:
        todo = [(s, l) for s, l in sets if not (RUNS / f"{P.run_id(tag, s, l)}.json").exists()]
        _hf_eval(ctx, base, tag, todo, ["--adapter", str(adapter), "--batch", o["batch"], "--max-new-tokens",
                                        o["max_new_tokens"], "--prompt", o["prompt"],
                                        *(["--no-think"] if ctx.profile["no_think"] else [])])
        done[tag] = len(sets)
    vram = P.gpu_mem_gb()
    sets = [x for _, ss, _ in gs for x in ss]
    for m in cfg["competitors"]:
        todo = [(s, l) for s, l in sets if not (RUNS / f"{P.run_id(m['tag'], s, l)}.json").exists()]
        if todo and vram < m.get("min_vram_gb", 0):
            print(f"[bhimm4b] {m['base']} needs a GPU with >= {m['min_vram_gb']} GB (this one: {vram:.0f} GB): skipped. "
                  "Use an L4 or A100 runtime for it.", flush=True)
            done[m["tag"]] = "skipped (GPU too small)"
            continue
        _hf_eval(ctx, m["base"], m["tag"], todo,
                 ["--batch", m.get("batch", 2), "--max-new-tokens", cfg["competitor_max_new_tokens"], "--prompt",
                  cfg["competitor_prompt"], *(["--quant4"] if m.get("quant4") else []),
                  *(["--no-think"] if m["no_think"] else [])])
        done[m["tag"]] = len(sets)
    return done


# ------------------------------------------------------------------ export, CPU check, tokens/s (any runtime)
def export_dir(ttag: str) -> Path:
    return ROOT / "exports" / f"BHIMM4B_{ttag}"


def primary_quant(rows: list[dict]) -> str:
    """Pre-registered (configs/bhimm4b.yaml): the first (smallest) quant that keeps the quality, else the last one."""
    return next((r["quant"] for r in rows if r["keeps"]), rows[-1]["quant"])


def run_export(ctx) -> dict:
    """q4_k_m and q8_0 GGUF of BHIMM-4B at the pinned llama.cpp commit, the CPU quality check (pre-registered rule),
    and the tokens/s probe of the primary file. Merging a 4B model in fp16 needs about 9 GB of CPU RAM."""
    from reverify import pipeline as P
    cfg, (ttag, adapter, base) = load_cfg(), teacher(ctx)
    ex, out = cfg["export"], export_dir(ttag)
    if not (out / "PACKAGE.json").exists():
        P.sh([P.PY, "-m", "reverify.export", "--base", base, "--adapter", str(adapter), "--out", str(out),
              "--quants", *ex["quants"], "--llama-cpp-dir", str(P._llama_cpp(ctx))])
    (out / "reverify-f16.gguf").unlink(missing_ok=True)  # 8 GB intermediate, not published
    pkg = json.loads((out / "PACKAGE.json").read_text())
    rows = []
    for q in ex["quants"]:
        gguf = out / f"reverify-{q}.gguf"
        scores, refs = [], []
        for s, lim in ex["check_sets"].items():
            rid = P.run_id(f"BHIMM4B_{ttag}_{q}", s, lim)
            if not (RUNS / f"{rid}.json").exists():
                ctx.live_files.add(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
                P.sh([P.PY, "-m", "reverify.inference.llamacpp_runner", "--model", gguf, "--data", s, "--run-id", rid,
                      "--short-prompt", "--no-grammar", "--threads", ex["threads"], "--limit", lim or 0,
                      *(["--no-think"] if ctx.profile["no_think"] else [])])
                ctx.push_ws(RUNS / f"{rid}.json")
            scores.append(P.b_f1(rid))
            refs.append(P.b_f1(P.run_id(ttag, s, ctx.profile["dev_sets"].get(s, lim))))
        ref = sum(refs) / len(refs) if all(r is not None for r in refs) else None
        f1 = sum(scores) / len(scores)
        rows.append({"quant": q, "mb": pkg[gguf.name]["mb"], "f1": round(f1, 4), "ref_f1": ref,
                     "keeps": ref is None or f1 >= ex["keep_frac"] * ref})
        if rows[-1]["keeps"]:
            break  # a larger file is not checked once a smaller one keeps the quality
    primary = primary_quant(rows)
    sp = ROOT / "results" / "speed" / f"SPEED_BHIMM4B_{ttag}.json"
    if not sp.exists():
        P.sh([P.PY, "-m", "reverify.speed", "--model", out / f"reverify-{primary}.gguf", "--threads", ex["threads"],
              "--out", sp, *(["--no-think"] if ctx.profile["no_think"] else [])])
        ctx.push_ws(sp)
    print(f"[bhimm4b] export {rows} -> primary {primary}", flush=True)
    return {"quants": rows, "primary": primary, "speed": json.loads(sp.read_text())}


# ------------------------------------------------------------------ report section and model-card comparison
def comparison_lines(ctx, heading: str = "##") -> list[str]:
    from reverify.pipeline import run_id
    from reverify.report import _run, compare_runs
    cfg = load_cfg()
    if "teacher_sft" not in ctx.profile.get("train", {}):
        return []
    ttag = ctx.train_cfg("teacher_sft")["experiment_id"]
    gs = groups(ctx.profile, cfg, ttag)
    if not any(_run(run_id(tag, s, l)) for _, sets, tag in gs for s, l in sets):
        return []
    others = [(m["tag"], m["base"], "untuned, 4-bit NF4, full prompt" if m.get("quant4") else "untuned, full prompt")
              for m in cfg["competitors"]]
    others += [(t, "Qwen/Qwen3-4B" if t == "BASE_qwen3-4b" else t, "untuned fp16, full prompt") for t in cfg.get("reuse", [])]
    L = ["", f"{heading} BHIMM-4B vs larger untuned Qwen models (pre-registered, D-034)", "",
         "Task-specific: evidence-grounded relation extraction only; not a measure of general intelligence, reasoning "
         "or math. Micro F1, pipeline B (same verifier for every model), transformers on a GPU. Each competitor cell: "
         "F1 · paired-bootstrap Δ (BHIMM-4B − competitor) CI95 → verdict under the fixed claim rule.", ""]
    for gname, sets, tag in gs:
        L += [f"**{gname}**", "", "| Model | " + " | ".join(f"{s} (n={l or 'all'})" for s, l in sets) + " |",
              "|---" * (len(sets) + 1) + "|"]
        ours = [_run(run_id(tag, s, l)) for s, l in sets]
        L.append("| **BHIMM-4B** (fine-tuned, fp16) | " +
                 " | ".join(f"{r['B_verifier']['micro_f1']:.3f}" if r else "–" for r in ours) + " |")
        for otag, obase, note in others:
            cells = []
            for (s, l), r in zip(sets, ours):
                o = _run(run_id(otag, s, l))
                if not o:
                    cells.append("–")
                elif not r:
                    cells.append(f"{o['B_verifier']['micro_f1']:.3f}")
                else:
                    c = compare_runs(s, l, run_id(tag, s, l), run_id(otag, s, l), other="Qwen")
                    lo, hi = c["delta_ci95"]
                    cells.append(f"{o['B_verifier']['micro_f1']:.3f} · Δ {c['mean_delta']:+.3f} [{lo:+.2f}, {hi:+.2f}] → "
                                 + c["verdict"].replace("RE-Verify", "BHIMM-4B"))
            L.append(f"| {obase} ({note}) | " + " | ".join(cells) + " |")
        L.append("")
    return L


# ------------------------------------------------------------------ publish
def publish(ctx, a, info: dict) -> None:
    from reverify import pipeline as P
    cfg, (ttag, adapter, base) = load_cfg(), teacher(ctx)
    out = export_dir(ttag)
    d = ROOT / "results" / "release_4b"
    d.mkdir(parents=True, exist_ok=True)
    md, js = d / "comparison.md", d / "release_info.json"
    md.write_text("\n".join(comparison_lines(ctx, "###")) + "\n", encoding="utf-8", newline="\n")
    ptag = f"BHIMM4B_{ttag}_{info['primary']}"
    peaks = [json.loads((RUNS / f"{P.run_id(ptag, s, l)}.json").read_text())["meta"].get("peak_rss_mb")
             for s, l in cfg["export"]["check_sets"].items()]
    js.write_text(json.dumps({"quants": info["quants"], "peak_rss_mb": max([p or 0 for p in peaks] or [0]) or None,
                              "distilled": False}, indent=1), encoding="utf-8", newline="\n")
    ggufs = [out / f"reverify-{info['primary']}.gguf"]
    ggufs += [out / f"reverify-{q}.gguf" for q in cfg["export"]["quants"]
              if q != info["primary"] and (out / f"reverify-{q}.gguf").exists()]
    runs = [p.stem for p in RUNS.glob(f"FINAL_BHIMM4B_{ttag}__*.json")] + [p.stem for p in RUNS.glob(f"BHIMM4B_{ttag}__*.json")]
    runs += [P.run_id(ttag, s, l) for s, l in ctx.profile["dev_sets"].items() if (RUNS / f"{P.run_id(ttag, s, l)}.json").exists()]
    attach = [p.stem for t in [m["tag"] for m in cfg["competitors"]] + cfg.get("reuse", []) for p in RUNS.glob(f"{t}__*.json")]
    attach += [p.stem for p in RUNS.glob(f"BHIMM4B_{ttag}_q*__*.json")]
    cmd = [P.PY, "scripts/publish_hf.py", "--model-repo", a.model_repo, "--gguf", *ggufs, "--file-prefix", FILE_PREFIX,
           "--merged-dir", out / "merged", "--extra-md", md, "--release-info", js, "--adapter", str(adapter),
           "--attach-runs", *sorted(set(attach) - set(runs)),
           "--attach-files", *sorted((ROOT / "results" / "speed").glob(f"SPEED_BHIMM4B_{ttag}.json")),
           "--base-model", base, "--runs", *runs, "--github-url", a.github_url or "https://github.com/",
           "--hardware", "a GPU (transformers fp16) for the accuracy runs; Colab CPU (2 threads) for the GGUF check",
           "--mode", "plain", "--n-ctx", 4096]
    if a.private:
        cmd += ["--private"]
    P.sh(cmd)


def run(ctx, a) -> dict:
    from reverify import pipeline as P
    res = {}
    if P._cuda():
        res["gpu"] = run_gpu(ctx)
    else:
        print("[bhimm4b] no GPU: accuracy runs skipped (finished runs are kept); export and CPU checks only.", flush=True)
    res["export"] = info = run_export(ctx)
    if a.publish:
        publish(ctx, a, info)
        res["published"] = a.model_repo
    return res
