"""Progress / final report (results/FINAL_REPORT.md), regenerated at the end of every pipeline run.

The competitive verdict applies the rule fixed in docs/benchmark_protocol.md BEFORE any test run:
RE-Verify is better on a test set only if the paired-bootstrap delta CI95 (micro F1, pipeline B for both)
lies entirely above 0 AND RE-Verify's unsupported rate is not worse than Opus's by more than 0.02.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"


def _run(rid):
    p = RUNS / f"{rid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _doc_scores(name, limit, rid):
    from reverify.eval.metrics import score
    from reverify.format import parse_output
    from reverify.inference.llamacpp_runner import load_eval_docs
    from reverify.verifier import verify
    raw = ROOT / "results" / "raw_outputs" / f"{rid}.jsonl"
    docs = load_eval_docs(name, limit or None)
    outs = {}
    for line in raw.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        outs[o["doc_id"]] = parse_output(o["raw"])[0]
    preds = {d["id"]: verify(outs.get(d["id"], []), d["sents"]).kept for d in docs}
    return score(docs, preds)


def verdict(delta_ci95, rv_unsup, other_unsup, other="Opus", other_pred=None) -> str:
    """The claim rule of docs/benchmark_protocol.md, for any competitor.

    A competitor that makes no predictions on a set has no unsupported rate (FP / predictions is 0/0, stored as 0), so
    condition 2 does not apply to it (D-030, fixed before any baseline run): it cannot be more precise than RE-Verify
    by making no claims. With one or more predictions the rule is unchanged."""
    precise_enough = other_pred == 0 or rv_unsup <= other_unsup + 0.02
    if delta_ci95[0] > 0 and precise_enough:
        return "RE-Verify BETTER (claim rule met)"
    return f"{other} better" if delta_ci95[1] < 0 else "not demonstrated (difference within noise)"


def compare_runs(name, limit, rv_id, other_id, other="Opus", n_boot=1000):
    from reverify.eval.metrics import paired_bootstrap
    a_agg, a_ds = _doc_scores(name, limit, rv_id)
    b_agg, b_ds = _doc_scores(name, limit, other_id)
    pb = paired_bootstrap(a_ds, b_ds, n=n_boot)
    return {"rv_f1": a_agg["micro_f1"], "other_f1": b_agg["micro_f1"], "rv_unsup": a_agg["unsupported_rate"],
            "other_unsup": b_agg["unsupported_rate"], "other_pred": b_agg["pred"], **pb,
            "verdict": verdict(pb["delta_ci95"], a_agg["unsupported_rate"], b_agg["unsupported_rate"], other,
                               b_agg["pred"])}


def compare(name, limit, rv_id, opus_id, n_boot=1000):
    c = compare_runs(name, limit, rv_id, opus_id, "Opus", n_boot)
    return {**c, "opus_f1": c["other_f1"], "opus_unsup": c["other_unsup"]}


def write_report(ctx) -> Path:
    from reverify.pipeline import STAGES, run_id
    p, st = ctx.profile, ctx.status
    L = [f"# RE-Verify — pipeline report ({p['profile']})", "",
         f"_Generated {time.strftime('%Y-%m-%d %H:%M')} · state: {ctx.be.label}_", "", "## Stages", "",
         "| # | Stage | Status | When | Notes |", "|---|---|---|---|---|"]
    for i, s in enumerate(STAGES, 1):
        e = st["stages"].get(s, {})
        L.append(f"| {i} | {s} | {e.get('status', 'pending')} | {e.get('time', '')} | "
                 f"{json.dumps(e.get('info', {}))[:180].replace('|', '/')} |")
    failed = [(s, st["stages"][s]["info"]) for s in STAGES
              if st["stages"].get(s, {}).get("status") == "failed" and "error" in st["stages"][s].get("info", {})]
    if failed:
        L += ["", "## Failed stages (last output lines)", ""]
        for s, info in failed:
            L += [f"**{s}** (full log: `ws/results/logs/{s}.log` in the state repo)", "", "```", str(info["error"]), "```", ""]
    L += ["", "## Development results (micro F1, pipeline B; dev data only)", ""]
    tags = []
    for key in ("student_sft", "teacher_sft", "distill_seq", "distill_kd"):
        tags.append((key, ctx.train_cfg(key)["experiment_id"]))
    tags.append(("opus (measured only)", "OPUS55"))
    sets = list(p["dev_sets"].items())
    L.append("| Model | " + " | ".join(f"{s} (n={l or 'all'})" for s, l in sets) + " | selection mean |")
    L.append("|---" * (len(sets) + 2) + "|")
    from reverify.pipeline import selection_score
    for key, tag in tags:
        cells = []
        for s, l in sets:
            r = _run(run_id(tag, s, l))
            cells.append(f"{r['B_verifier']['micro_f1']:.3f} [{r['B_verifier']['micro_f1_ci95'][0]:.2f}, "
                         f"{r['B_verifier']['micro_f1_ci95'][1]:.2f}]" if r else "–")
        if any(c != "–" for c in cells):
            sc = selection_score(ctx, tag)
            L.append(f"| {key} `{tag}` | " + " | ".join(cells) + f" | {sc if sc is not None else '–'} |")
    sel = st.get("selected")
    L += ["", "## Decisions", "", f"- Teacher gate: `{json.dumps(st['stages'].get('gate_teacher', {}).get('info', {}))}`",
          f"- Silver gate: `{json.dumps(st['stages'].get('silver_gate', {}).get('info', {}).get('tried', ''))}`",
          f"- Selected: `{json.dumps(sel) if sel else 'not yet'}`",
          f"- Export: `{json.dumps(st['stages'].get('export', {}).get('info', {}))}`"]
    L += ["", "## Final frozen test (run once)", ""]
    if sel and st["stages"].get("final_test", {}).get("status") == "done":
        for s, l in p["final"]["sets"].items():
            r = _run(run_id(f"FINAL_{sel['tag']}", s, l))
            if not r:
                continue
            b = r["B_verifier"]
            L.append(f"**{s}** (n={r['meta']['n_docs']}): RE-Verify B micro F1 **{b['micro_f1']:.3f}** "
                     f"[{b['micro_f1_ci95'][0]:.3f}, {b['micro_f1_ci95'][1]:.3f}], unsupported rate {b['unsupported_rate']:.3f}, "
                     f"evidence F1 {b['evidence_f1']}, abstention acc. {b['abstention_accuracy']}, "
                     f"mean CPU latency {r['efficiency']['mean_latency_s']} s/doc.")
            oid = run_id("OPUS55_FINAL", s, l)
            if _run(oid):
                c = compare(s, l, run_id(f"FINAL_{sel['tag']}", s, l), oid)
                L.append(f"- vs Claude Opus 5.5: Opus F1 {c['opus_f1']:.3f} (unsupported {c['opus_unsup']:.3f}); "
                         f"delta {c['mean_delta']:+.3f}, CI95 {c['delta_ci95']} → **{c['verdict']}**")
            else:
                L.append("- Claude Opus 5.5: not part of this phase (RUN_OPUS off); no comparison with it is claimed.")
            L.append("")
    else:
        L.append("_Not run yet._")
    rt_info = st["stages"].get("runtime", {}).get("info", {})
    if rt_info.get("choice"):
        L += ["", "## Deployed runtime (D-029)", "",
              f"Chosen on dev data only: **{rt_info['choice']}** "
              f"(dev selection F1 plain {rt_info['dev']['plain']['score']} vs auto {rt_info['dev']['auto']['score']}). "
              "Held-out Re-DocRED dev documents (never used for any decision), q4_k_m GGUF, 2 CPU threads:", "",
              "| Runtime | Micro F1 | Unsupported | Cut off | p50 latency | Peak RAM |", "|---|---|---|---|---|---|"]
        for mode, sets in rt_info["holdout"].items():
            for s_, r in sets.items():
                L.append(f"| {mode} ({s_}) | {r['f1']:.3f} | {r['unsup']:.3f} | {r['trunc']:.1%} | {r['p50_s']} s | "
                         f"{r['peak_rss_mb']} MB |")
    try:  # optional: untuned Qwen baselines (reverify.baselines, D-028)
        from reverify.baselines import report_section
        L += report_section(ctx)
    except Exception as e:  # noqa: BLE001 - the report must never fail because of an optional section
        L += ["", f"_Baselines section unavailable: {type(e).__name__}: {e}_"]
    try:  # optional: BHIMM-4B vs larger untuned Qwen models (reverify.bhimm4b, D-034)
        from reverify.bhimm4b import comparison_lines
        L += comparison_lines(ctx)
    except Exception as e:  # noqa: BLE001
        L += ["", f"_BHIMM-4B section unavailable: {type(e).__name__}: {e}_"]
    out = ROOT / "results" / "FINAL_REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return out
