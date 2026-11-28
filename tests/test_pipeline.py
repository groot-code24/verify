"""Stage machine, voting, KD loss and top-k alignment (CPU, no network except a cached tokenizer)."""
import json
import types

import pytest

from reverify import pipeline
from reverify.distill.silver import apply_votes, vote

SENTS = ["Acme acquired Beta.", "Gamma may buy Delta."]


def _out(*rels):
    return json.dumps({"relations": [{"s": s, "r": r, "o": o, "ev": [0]} for s, r, o in rels]})


# ---------------------------------------------------------------- voting
def test_vote_keeps_majority_drops_uncertain_doc():
    a = ("Acme", "ACQUIRED", "Beta")
    kept, _ = vote([_out(a), _out(a), _out(a), _out()], SENTS, min_votes=3)
    assert [(r["s"], r["r"], r["o"]) for r in kept] == [a]
    kept, info = vote([_out(a), _out(a), _out(), _out()], SENTS, min_votes=3)  # 2/4 = uncertain -> drop doc
    assert kept is None and info["uncertain"] == 1
    kept, _ = vote([_out(a), _out(), _out(), _out()], SENTS, min_votes=3)      # 1/4 = noise -> abstain example
    assert kept == []


def test_vote_ignores_unverifiable_relations():
    bad = ("Zeta", "ACQUIRED", "Beta")  # Zeta is not in the text
    kept, _ = vote([_out(bad)] * 4, SENTS, min_votes=3)
    assert kept == []


def test_apply_votes_counts():
    docs = [{"id": "a", "sents": SENTS}, {"id": "b", "sents": SENTS}]
    raw = {"a": {"samples": [_out(("Acme", "ACQUIRED", "Beta"))] * 4},
           "b": {"samples": [_out(("Acme", "ACQUIRED", "Beta"))] * 2 + [_out()] * 2}}
    silver, st = apply_votes(docs, raw, 3)
    assert len(silver) == 1 and st["dropped_uncertain"] == 1 and silver[0]["relations"][0]["relation"] == "ACQUIRED"


# ---------------------------------------------------------------- KD loss
def test_kd_loss_zero_when_student_matches_teacher_and_alignment_checked():
    torch = pytest.importorskip("torch")
    from reverify.train.sft import kd_loss_terms
    V, k = 10, 3
    logits = torch.full((1, 4, V), -1e4)
    labels = torch.tensor([[-100, -100, 5, 7]])
    teach = torch.tensor([[2.0, 1.0, 0.0], [3.0, 0.5, 0.1]])
    ids = torch.tensor([[5, 1, 2], [7, 3, 4]])
    for row, pos in enumerate((1, 2)):           # logits[t] predicts labels[t+1]
        logits[0, pos, ids[row]] = teach[row]
    kl, n = kd_loss_terms(logits, labels, ids, teach, temperature=2.0)
    assert n == 2 and abs(kl.item()) < 1e-4
    with pytest.raises(ValueError):
        kd_loss_terms(logits, labels, ids[:1], teach[:1], 2.0)


def test_topk_rows_align_with_student_targets():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    except Exception:
        pytest.skip("tokenizer not available offline")
    from reverify.distill.topk import compute
    from reverify.train.sft import build_example
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2)
    model = transformers.LlamaForCausalLM(cfg).eval()
    docs = [{"id": "d1", "sents": SENTS, "entities": [], "relations": []},
            {"id": "d2", "sents": SENTS[:1], "entities": [{"id": "e0", "names": ["Acme"], "mentions": []},
                                                          {"id": "e1", "names": ["Beta"], "mentions": []}],
             "relations": [{"subject_id": "e0", "relation": "ACQUIRED", "object_id": "e1", "evidence": [0],
                            "evidence_source": "gold", "status": "explicit"}]}]
    table = compute(model, tok, docs, seq_len=512, k=4, batch=2)
    for d in docs:
        e = build_example(tok, d, 512)
        n_target = sum(1 for x in e["labels"][1:] if x != -100)
        assert table[d["id"]]["ids"].shape == (n_target, 4)


# ---------------------------------------------------------------- stage machine
def _ctx(tmp_path, monkeypatch, funcs, **args):
    monkeypatch.setattr(pipeline, "STAGE_FUNCS", funcs)
    monkeypatch.setattr(pipeline.Ctx, "pull_ws", lambda self: None)
    import reverify.report as report
    monkeypatch.setattr(report, "write_report", lambda ctx: tmp_path / "r.md")
    (tmp_path / "r.md").write_text("x")
    monkeypatch.setattr(pipeline.Ctx, "push_ws", lambda self, p: None)
    monkeypatch.setattr(pipeline, "sh", lambda cmd, env=None: None)  # no data download/build in unit tests
    a = types.SimpleNamespace(run_opus=False, publish=False, retry_failed=False, state_repo=None,
                              state_dir=str(tmp_path / "state"), **args)
    return pipeline.Ctx("configs/pipeline_cpu_smoke.yaml", pipeline.LocalBackend(tmp_path / "state"), a)


def test_stage_machine_resume_gate_and_optional(tmp_path, monkeypatch):
    calls, attempts = [], {"teacher_sft": 0}

    def f(name, result=(True, {})):
        def g(ctx):
            calls.append(name)
            if name == "gate_teacher":
                ctx.status["flags"]["distill"] = False
            if name == "teacher_sft":
                attempts["teacher_sft"] += 1
                if attempts["teacher_sft"] == 1:
                    return False, {"error": "simulated disconnect"}
            return result
        return g

    funcs = {s: f(s) for s in pipeline.STAGES}
    funcs["opus_dev"] = f("opus_dev", (None, {"reason": "off"}))
    funcs["publish"] = f("publish", (None, {"reason": "off"}))
    funcs["final_test"] = f("final_test", (True, {}))
    ctx = _ctx(tmp_path, monkeypatch, funcs)
    pipeline.run(ctx)
    assert calls == ["student_sft", "student_dev", "teacher_sft"]          # stops at the failed required stage
    calls.clear()
    ctx2 = _ctx(tmp_path, monkeypatch, funcs)                               # a new session / another account
    pipeline.run(ctx2)
    assert calls[:3] == ["teacher_sft", "teacher_dev", "gate_teacher"]      # resumes, does not redo finished stages
    st = ctx2.status["stages"]
    assert all(st[s]["status"] == "skipped" for s in pipeline.DISTILL_STAGES)  # gate failed -> no distillation
    assert st["opus_dev"]["status"] == "off" and st["publish"]["status"] == "off"
    calls.clear()
    pipeline.run(_ctx(tmp_path, monkeypatch, funcs))
    assert calls == ["opus_dev", "publish"]                                 # "off" stages are re-checked each run


def test_lock_blocks_second_runner(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch, {})
    ctx.acquire()
    other = _ctx(tmp_path, monkeypatch, {})
    with pytest.raises(SystemExit, match="Another session"):
        other.acquire()
    other.acquire(force=True)  # FORCE_UNLOCK
    ctx.release()
    other.release()


def test_sh_keeps_traceback_for_the_report(tmp_path, monkeypatch):
    """F-033: a failed stage must record the subprocess's last output lines, not only 'command failed'."""
    import sys
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setitem(pipeline.CURRENT, "stage", "student_sft")
    code = ("import sys; print('step 1' + chr(13) + 'step 2'); "
            "sys.stderr.write('Traceback...' + chr(10) + 'ValueError: boom' + chr(10)); sys.exit(3)")
    with pytest.raises(RuntimeError) as e:
        pipeline.sh([sys.executable, "-c", code])
    msg = str(e.value)
    tail = msg.split("--- last output lines ---\n", 1)[1]
    assert "command failed (3)" in msg and "ValueError: boom" in tail and "step 2" in tail and "step 1" not in tail
    log = (tmp_path / "results" / "logs" / "student_sft.log").read_bytes()
    assert b"ValueError: boom" in log
    pipeline.sh([sys.executable, "-c", "print('fine')"])  # success: no exception, output appended
    assert b"fine" in (tmp_path / "results" / "logs" / "student_sft.log").read_bytes()


def test_colab_restore_after_session_restart(tmp_path, monkeypatch):
    """F-035: Colab's 'Restart session' wiped cell 1's variables, so cell 6 failed with NameError: STATE_REPO."""
    import os

    from reverify import colab
    g = {k: f"v-{k}" for k in colab.KEYS}
    g["RUN_OPUS"] = False
    colab.save(g, tmp_path / "s.json")
    (tmp_path / "work" / "reverify").mkdir(parents=True)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.chdir(tmp_path)
    fresh = {}                                             # what a restarted kernel has
    assert colab.restore(fresh, tmp_path / "s.json", tmp_path / "work") == ["settings"]
    assert fresh["STATE_REPO"] == "v-STATE_REPO" and os.getcwd() == str(tmp_path / "work")
    with pytest.raises(SystemExit, match="Run all"):
        colab.restore({}, tmp_path / "missing.json", tmp_path / "work")


def test_generation_resumes_after_a_session_ends_midway(tmp_path, monkeypatch):
    """F-039: an interrupted evaluation / labeling run must not start over."""
    from reverify.eval import hf_eval
    docs = [{"id": f"d{i}", "sents": ["x" * (i + 1)]} for i in range(5)]
    calls = []

    def fake_generate(model, tok, prompts, max_new_tokens, sample, num_return):
        calls.append(len(prompts))
        if sum(calls) > 2:
            raise KeyboardInterrupt  # the session dies after 2 docs
        return [[{"text": "{}", "completion_tokens": 1, "finish_reason": "stop"}] for _ in prompts]

    monkeypatch.setattr(hf_eval, "generate", fake_generate)
    monkeypatch.setattr(hf_eval, "build_prompt", lambda sents, no_think, prompt="short": "p")
    cache = tmp_path / "run.partial.jsonl"
    with pytest.raises(KeyboardInterrupt):
        hf_eval.run_generation(None, None, docs, True, batch=1, cache=cache)
    assert len(hf_eval.load_cache(cache)) == 2
    calls.clear()
    monkeypatch.setattr(hf_eval, "generate", lambda m, t, p, n, s, r: (calls.append(len(p)) or
                        [[{"text": "{}", "completion_tokens": 1, "finish_reason": "stop"}] for _ in p]))
    out = hf_eval.run_generation(None, None, docs, True, batch=1, cache=cache)
    assert sorted(out) == [d["id"] for d in docs] and sum(calls) == 3   # only the 3 missing docs were generated


def test_gpu_stage_waits_for_a_gpu_and_cpu_stages_run_without_one(tmp_path, monkeypatch):
    """F-039: on a CPU runtime a GPU stage must not start (status unchanged); CPU-only stages may run there."""
    calls = []
    funcs = {s: (lambda name: (lambda ctx: (calls.append(name) or (True, {}))))(s) for s in pipeline.STAGES}
    ctx = _ctx(tmp_path, monkeypatch, funcs)
    ctx.profile["gpu_required"] = True
    monkeypatch.setattr(pipeline, "_cuda", lambda: False)
    pipeline.run(ctx)
    assert calls == [] and ctx.stage_status("student_sft") is None          # waits for a T4, nothing marked
    for s in pipeline.STAGES[:pipeline.STAGES.index("select")]:
        ctx.status["stages"][s] = {"status": "done"}
    pipeline.run(ctx)
    assert calls[0] == "select" and "export" in calls and ctx.stage_status("final_test") == "done"


def test_silver_resume_by_id_survives_a_chunk_size_change():
    """F-040: chunk files written with 300-doc chunks must not mark the wrong docs as done under 50-doc chunks."""
    corpus = [{"id": f"w{i}"} for i in range(10)]
    old_chunk_files = [[f"w{i}" for i in range(0, 6)]]        # an older run labeled docs 0-5 (chunk size 6)
    done = {x for f in old_chunk_files for x in f}
    got = list(pipeline.pending_chunks(corpus, done, 2))       # new chunk size 2
    assert [(i, [d["id"] for d in t]) for i, t in got] == [(6, ["w6", "w7"]), (8, ["w8", "w9"])]
    assert list(pipeline.pending_chunks(corpus, {d["id"] for d in corpus}, 2)) == []


def test_killed_process_is_retried_once(monkeypatch):
    """F-040: exit -9 (system kill, usually CPU RAM) gets one automatic retry; other failures do not."""
    calls = []

    def once(cmd, env=None):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("command failed (-9): x ...")
    monkeypatch.setattr(pipeline, "_sh_once", once)
    monkeypatch.setattr(pipeline.time, "sleep", lambda s: None)
    pipeline.sh(["x"])
    assert len(calls) == 2
    monkeypatch.setattr(pipeline, "_sh_once", lambda cmd, env=None: (_ for _ in ()).throw(RuntimeError("command failed (1): x")))
    with pytest.raises(RuntimeError, match=r"failed .1.:"):
        pipeline.sh(["x"])


def test_save_jsonl_is_atomic(tmp_path):
    from reverify.distill.silver import load_jsonl, save_jsonl
    p = tmp_path / "chunk_s000000_0.jsonl"
    save_jsonl([{"id": "a"}], p)
    assert load_jsonl(p) == [{"id": "a"}] and not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------- hardware adaptation (D-027)
def test_generation_batch_scales_with_gpu_memory_only():
    # total_memory as torch reports it (GiB): T4, L4, A100-40GB, A100-80GB, no GPU
    assert [pipeline.gen_scale(g) for g in (14.7, 22.0, 39.4, 79.2, 0.0)] == [1, 2, 4, 4, 1]


def test_distill_runs_use_the_baseline_precision_on_every_gpu():
    import yaml

    from reverify.hardware import adapt
    t4 = {"cuda": True, "gpu_mem_gb": 14.7, "bf16": False}
    base = adapt(t4, 0.6)  # what EXP-005 (student baseline) used on the T4
    for f in ("configs/train_student_distill_seq.yaml", "configs/train_student_distill_kd.yaml"):
        ov = yaml.safe_load(open(f, encoding="utf-8"))["overrides"]
        assert (ov["precision"], ov["load_dtype"]) == (base["precision"], base["load_dtype"]), f


def test_topk_out_of_memory_halves_the_batch_with_identical_rows():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    except Exception:
        pytest.skip("tokenizer not available offline")
    from reverify.distill.topk import compute
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).eval()
    docs = [{"id": f"d{i}", "sents": SENTS[: 1 + i % 2], "entities": [], "relations": []} for i in range(5)]
    ref = compute(model, tok, docs, seq_len=512, k=4, batch=1)

    class Flaky(torch.nn.Module):  # out of memory whenever more than one document is in the batch
        def __init__(self, m):
            super().__init__()
            self.m, self.device = m, m.device

        def forward(self, input_ids, attention_mask):
            if input_ids.shape[0] > 1:
                raise torch.cuda.OutOfMemoryError("fake")
            return self.m(input_ids=input_ids, attention_mask=attention_mask)

    got = compute(Flaky(model), tok, docs, seq_len=512, k=4, batch=4)
    assert set(got) == set(ref)
    for k in ref:
        assert torch.equal(got[k]["ids"], ref[k]["ids"])


# ---------------------------------------------------------------- untuned Qwen baselines (D-028)
def test_baselines_are_preregistered_and_never_touch_the_test_before_the_final_test():
    from reverify.baselines import load_cfg, planned_sets
    cfg = load_cfg()
    assert [m["base"] for m in cfg["models"]] == ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct",
                                                  "Qwen/Qwen3-4B"]  # D-032 appended 4B; the D-028 rows unchanged
    assert all("batch" not in m for m in cfg["models"][:3])
    assert cfg["prompt"] == "full" and cfg["max_new_tokens"] >= 512
    prof = {"dev_sets": {"redocred_dev": 150}, "final": {"sets": {"redocred_test": 0, "challenge_v1": 0}},
            "runtime": {"holdout": {"redocred_dev_holdout": 0}}}
    assert planned_sets(prof, cfg, final_done=False) == [("redocred_dev", 150), ("redocred_dev_holdout", 0)]
    assert [s for s, _ in planned_sets(prof, cfg, final_done=True)] == ["redocred_dev", "redocred_dev_holdout",
                                                                         "redocred_test", "challenge_v1"]


def test_claim_rule_verdict_for_any_competitor():
    from reverify.report import verdict
    assert verdict([0.05, 0.20], 0.30, 0.50, "Qwen").startswith("RE-Verify BETTER")
    assert verdict([0.05, 0.20], 0.60, 0.50, "Qwen").startswith("not demonstrated")  # more unsupported claims
    assert verdict([-0.20, -0.01], 0.30, 0.50, "Qwen") == "Qwen better"
    assert verdict([-0.05, 0.10], 0.30, 0.50, "Qwen").startswith("not demonstrated")


def test_full_prompt_for_untuned_models_contains_definitions():
    from reverify.eval.hf_eval import build_prompt
    short, full = build_prompt(SENTS, True, "short"), build_prompt(SENTS, True, "full")
    assert "Allowed relations" in full and "Allowed relations" not in short
    assert short.endswith("<think>\n\n</think>\n\n") and full.endswith("<think>\n\n</think>\n\n")


def test_claim_rule_competitor_without_predictions_has_no_unsupported_rate():
    from reverify.report import verdict
    # 0/0 predictions is stored as unsupported 0.0; it must not block a win (D-030) ...
    assert verdict([0.20, 0.40], 0.60, 0.0, "Qwen", other_pred=0).startswith("RE-Verify BETTER")
    # ... but a competitor with predictions keeps the precision condition unchanged
    assert verdict([0.20, 0.40], 0.60, 0.0, "Qwen", other_pred=3).startswith("not demonstrated")
    assert verdict([-0.01, 0.40], 0.10, 0.0, "Qwen", other_pred=0).startswith("not demonstrated")


# ---------------------------------------------------------------- CPU head-to-head (D-030)
def test_cpu_bench_is_preregistered_same_runtime_and_never_a_test_set():
    from reverify.baselines import cpu_systems, load_cfg
    cfg = load_cfg()
    cb = cfg["cpu_bench"]
    assert cb["set"] == {"redocred_dev_holdout": 50} and cb["quant"] == "q4_k_m" and cb["threads"] == 2
    sel = {"tag": "EXP-X", "gguf": "exports/EXP-X/reverify-q4_k_m.gguf",
           "runtime": {"mode": "auto", "n_ctx": 2048, "window": 8, "overlap": 2}}
    systems = cpu_systems(sel, cfg, no_think=True)
    assert [x["ours"] for x in systems] == [True, True, False, False, False, False]
    for x in systems:
        a = [str(v) for v in x["args"]]
        assert a[a.index("--data") + 1] == "redocred_dev_holdout" and a[a.index("--limit") + 1] == "50"
        assert a[a.index("--threads") + 1] == "2" and a[a.index("--max-tokens") + 1] == "512" and "--no-grammar" in a
        assert ("--short-prompt" in a) == x["ours"]           # baselines get the full prompt
        assert "redocred_test" not in a and "challenge_v1" not in a
    ours, low = systems[0]["args"], systems[1]["args"]
    assert ours[ours.index("--mode") + 1] == "auto" and "--kv-cache" not in ours   # deployed, tested f16 cache
    assert low[low.index("--kv-cache") + 1] == "q8_0"
    qwen25 = next(x for x in systems if "Qwen2.5" in x["label"])
    assert "--no-think" not in qwen25["args"] and qwen25["gguf"].endswith("-q4_k_m.gguf")
    assert len({x["rid"] for x in systems}) == len(systems)


def test_speed_probe_reports_reading_and_writing_separately(monkeypatch):
    import types

    from reverify import speed
    calls = {"n": 0}

    class FakeLlm:
        ctx = object()

        def reset(self):
            pass

        def create_completion(self, prompt, **kw):
            calls["n"] += 1
            assert kw["temperature"] == 0.0

    perf = types.SimpleNamespace(n_p_eval=500, t_p_eval_ms=1000.0, n_eval=100, t_eval_ms=4000.0)
    fake = types.SimpleNamespace(llama_perf_context_reset=lambda ctx: None, llama_perf_context=lambda ctx: perf)
    monkeypatch.setitem(__import__("sys").modules, "llama_cpp", fake)
    r = speed.measure(FakeLlm(), speed.speed_prompt(True), repeats=3)
    assert calls["n"] == 4  # one warm-up, not counted
    assert r == {"prompt_tokens": 500, "gen_tokens": 100, "repeats": 3, "prompt_tok_s": 500.0, "gen_tok_s": 25.0}
    assert "Spotify" in speed.SPEED_TEXT  # fixed synthetic text, not evaluation data


def test_latency_bootstrap_verdicts():
    from reverify.baselines import latency_bootstrap
    fast, slow = [1.0, 2.0, 1.5, 1.2] * 10, [3.0, 5.0, 4.0, 2.5] * 10
    assert latency_bootstrap(fast, slow)["verdict"] == "RE-Verify faster"
    assert latency_bootstrap(slow, fast)["verdict"] == "baseline faster"
    same = latency_bootstrap(fast, [x + (0.3 if i % 2 else -0.3) for i, x in enumerate(fast)])
    assert same["verdict"] == "not demonstrated"


# ---------------------------------------------------------------- release (D-031)
def _fake_run(data, n, f1):
    arch = {"precision": 0.4, "recall": 0.3, "micro_f1": f1, "micro_f1_ci95": [f1 - 0.04, f1 + 0.04], "macro_f1": 0.3,
            "unsupported_rate": 0.6, "evidence_f1": 0.86, "abstention_accuracy": 0.9}
    return {"meta": {"data": data, "n_docs": n, "mode": None}, "A_raw": arch, "B_verifier": arch,
            "B+_verifier_hedge": arch, "efficiency": {"mean_latency_s": 7.6}}


def test_model_card_has_valid_model_index_files_and_qwen_section(tmp_path, monkeypatch):
    import argparse
    import importlib.util
    from pathlib import Path

    import yaml
    spec = importlib.util.spec_from_file_location("publish_hf", Path(__file__).resolve().parents[1] / "scripts" / "publish_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runs = tmp_path / "results" / "runs"
    runs.mkdir(parents=True)
    (runs / "FINAL_X__redocred_test_all.json").write_text(json.dumps(_fake_run("redocred_test", 500, 0.334)))
    (runs / "X__redocred_dev_150.json").write_text(json.dumps(_fake_run("redocred_dev", 150, 0.345)))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    info = tmp_path / "info.json"
    info.write_text(json.dumps({"quants": [{"quant": "q4_k_m", "f1": 0.8858}, {"quant": "q8_0", "f1": 0.8759}],
                                "peak_rss_mb": 1205.6, "distilled": True,
                                "silver": {"silver": {"docs": 5078}, "tried": [{"precision": 0.9012}]}}))
    qwen = tmp_path / "q.md"
    qwen.write_text("### Untuned Qwen 0.6B-2B baselines\n| x | RE-Verify BETTER (claim rule met) |\n")
    a = argparse.Namespace(model_repo="u/BHIMM-0.6B", base_model="Qwen/Qwen3-0.6B", github_url="https://github.com/u/r",
                           runs=["FINAL_X__redocred_test_all", "X__redocred_dev_150"], competitor_runs=[],
                           primary_gguf="BHIMM-0.6B-Q4_K_M.gguf", mode="auto", n_ctx=2048, window=8, overlap=2, hedge="0",
                           hardware="cpu", merged_dir="m", extra_md=str(qwen), release_info=str(info),
                           file_prefix="BHIMM-0.6B", adapter=None)
    assert mod.published_name("exports/E/reverify-q4_k_m.gguf") == "BHIMM-0.6B-Q4_K_M.gguf"   # D-033: renamed only
    from reverify.engine import DEFAULT_GGUF
    assert DEFAULT_GGUF == mod.published_name("reverify-q4_k_m.gguf")  # Engine.from_hub finds the tested file
    card = mod.model_card(a, {"BHIMM-0.6B-Q4_K_M.gguf": 396.7, "BHIMM-0.6B-Q8_0.gguf": 639.4})
    meta = yaml.safe_load(card.split("---")[1])
    res = meta["model-index"][0]["results"]
    assert len(res) == 1 and res[0]["metrics"][0]["value"] == 0.334        # only the frozen test, as measured
    assert res[0]["dataset"]["type"] == "tonytan48/Re-DocRED" and meta["library_name"] == "transformers"
    assert "**recommended**" in card and "0.886" in card and "*.safetensors" in card
    assert "about 1.2 GB peak RAM, measured" in card and "RE-Verify BETTER" in card and "5078" in card
    assert "@software{reverify_2026" in card and "{{" not in card
    assert "# BHIMM" + chr(10) in card and "BHIMM: evidence-grounded" in card and "RE-Verify pipeline" in card


def test_bhimm4b_card_uses_its_own_file_names_and_no_distillation_claim(tmp_path, monkeypatch):
    """D-034: the 4B release is renamed only, the CLI example names its file, and no superlative is claimed."""
    import argparse
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("publish_hf", Path(__file__).resolve().parents[1] / "scripts" / "publish_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    info = tmp_path / "info.json"
    info.write_text(json.dumps({"quants": [{"quant": "q4_k_m", "f1": 0.81}], "peak_rss_mb": 3100.0, "distilled": False}))
    a = argparse.Namespace(model_repo="u/BHIMM-4B", base_model="Qwen/Qwen3-4B", github_url="https://github.com/u/r",
                           runs=[], competitor_runs=[], primary_gguf="BHIMM-4B-Q4_K_M.gguf", mode="plain", n_ctx=4096,
                           window=8, overlap=2, hedge="0", hardware="gpu", merged_dir=None, extra_md=None,
                           release_info=str(info), file_prefix="BHIMM-4B", adapter=None)
    assert mod.published_name("exports/E/reverify-q4_k_m.gguf", "BHIMM-4B") == "BHIMM-4B-Q4_K_M.gguf"
    card = mod.model_card(a, {"BHIMM-4B-Q4_K_M.gguf": 2497.0})
    assert "--file-name BHIMM-4B-Q4_K_M.gguf" in card and "0.810" in card and "**recommended**" in card
    assert "teacher" not in card.split("## Uses")[0] and "built in India" in card
    low = card.lower()
    assert "smallest" not in low and "fastest" not in low and "{{" not in card


def test_bhimm4b_profile_is_a_separate_run_with_a_32b_teacher_in_4bit():
    """D-035: Qwen3-4B student, Qwen3-32B teacher (QLoRA-trained, 4-bit inference), own experiment ids and files."""
    import yaml
    from pathlib import Path

    from reverify.pipeline import teacher_quant4
    root = Path(__file__).resolve().parents[1]
    load = lambda f: yaml.safe_load(open(root / f, encoding="utf-8"))
    p4, p06 = load("configs/pipeline_bhimm4b.yaml"), load("configs/pipeline_colab_t4.yaml")
    assert p4["profile"] != p06["profile"] and teacher_quant4(p4) and not teacher_quant4(p06)
    assert p4["student_base"] == "Qwen/Qwen3-4B" and p4["teacher_base"] == "Qwen/Qwen3-32B"
    t = {k: load(v) for k, v in p4["train"].items()}
    assert t["teacher_sft"]["base_model"] == p4["teacher_base"] and t["teacher_sft"]["overrides"]["quant_4bit"]
    assert all(t[k]["base_model"] == p4["student_base"] for k in ("student_sft", "distill_seq", "distill_kd"))
    ids06 = {load(v)["experiment_id"] for v in p06["train"].values()}
    assert not ids06 & {c["experiment_id"] for c in t.values()}                      # never the 0.6B runs
    assert t["distill_kd"]["kd"]["topk_path"] != load(p06["train"]["distill_kd"])["kd"]["topk_path"]
    assert p4["gpu_min_gb"]["teacher_sft"] >= 38 and p4["gates"]["max_unsup_increase"] == 0.0
    assert p4["dev_sets"] == p06["dev_sets"] and p4["final"]["sets"] == p06["final"]["sets"]  # same yardstick
    assert p4["publish"]["file_prefix"] == "BHIMM-4B" and p4["export"]["max_mb"] >= 2500
    b = load(p4["baselines"])
    q32 = next(m for m in b["models"] if m["base"] == "Qwen/Qwen3-32B")
    assert q32["quant4"] and q32["min_vram_gb"] >= 22 and q32["cpu"] is False and b["prompt"] == "full"


def test_gpu_minimum_per_stage_and_one_profile_per_folder(tmp_path):
    import pytest

    from reverify.pipeline import check_workdir, gpu_too_small
    prof = {"gpu_min_gb": {"teacher_sft": 38}}
    assert gpu_too_small(prof, "teacher_sft", 22.5) == 38 and gpu_too_small(prof, "teacher_sft", 39.6) is None
    assert gpu_too_small(prof, "student_sft", 15) is None and gpu_too_small({}, "teacher_sft", 15) is None
    check_workdir("bhimm4b", tmp_path)
    check_workdir("bhimm4b", tmp_path)                       # same profile: fine
    with pytest.raises(SystemExit):
        check_workdir("colab_t4", tmp_path)                  # the other model's files are in this folder


def test_selection_never_picks_a_model_that_hallucinates_more():
    from reverify.pipeline import select_choice
    cands = {"student_sft": 0.60, "distill_seq": 0.65, "distill_kd": 0.66}
    assert select_choice(cands, {}, 0.01) == "distill_kd"                                   # 0.6B rule unchanged
    unsup = {"student_sft": 0.20, "distill_seq": 0.19, "distill_kd": 0.25}
    assert select_choice(cands, unsup, 0.01, 0.0) == "distill_seq"                          # kd hallucinates more
    assert select_choice(cands, {"student_sft": 0.1, "distill_seq": 0.3, "distill_kd": 0.3}, 0.01, 0.0) == "student_sft"
    assert select_choice({"student_sft": 0.6, "distill_seq": 0.605}, {}, 0.01) == "student_sft"  # below min gain


def test_low_ram_preset_is_opt_in_and_measured_as_its_own_row():
    from reverify import cli
    from reverify.baselines import cpu_systems, load_cfg
    from reverify.engine import LOW_RAM, llama_kwargs
    assert llama_kwargs("m.gguf", 4096, 2)["n_batch"] == 512                              # defaults unchanged
    kw = llama_kwargs("m.gguf", LOW_RAM["n_ctx"], 2, LOW_RAM["kv_cache"], LOW_RAM["n_batch"])
    assert kw["n_ctx"] == 1024 and kw["n_batch"] == 128 and kw["type_k"] == 8 and LOW_RAM["mode"] == "auto"
    seen = {}

    class FakeEngine:
        def __init__(self, path, **k):
            seen.update(k)
    import argparse
    a = argparse.Namespace(mode="auto", threads=2, n_ctx=None, window=8, overlap=2, think=False, hedge=False,
                           kv_cache="f16", low_ram=True, model="m.gguf", repo=None)
    orig = cli.Engine
    cli.Engine = FakeEngine
    try:
        cli.build_engine(a)
    finally:
        cli.Engine = orig
    assert seen["n_ctx"] == 1024 and seen["n_batch"] == 128 and seen["kv_cache"] == "q8_0"
    from pathlib import Path
    cfg = load_cfg(Path(__file__).resolve().parents[1] / "configs" / "baselines_bhimm4b.yaml")
    sel = {"tag": "EXP-B4", "gguf": "exports/EXP-B4/reverify-q4_k_m.gguf",
           "runtime": {"mode": "auto", "n_ctx": 2048, "window": 8, "overlap": 2}}
    systems = cpu_systems(sel, cfg, no_think=True)
    assert not any("32B" in x["label"] for x in systems)                                   # cpu: false
    lr = next(x for x in systems if "low-ram" in x["label"])
    a = [str(v) for v in lr["args"]]
    assert a[a.index("--n-ctx") + 1] == "1024" and a[a.index("--n-batch") + 1] == "128" and systems[0]["ours"]
    assert "--n-batch" not in [str(v) for v in systems[0]["args"]]                          # deployed row unchanged


def test_sparsity_ceiling_from_the_architecture():
    """D-036: skipping inactive neurons cannot give BHIMM-4B the speed of BHIMM-0.6B (the vocabulary projection is
    always read; matching needs ~94% of every decoder weight skipped)."""
    from reverify.sparsity import gate, speed_ceiling, sparsity_to_match, weight_reads
    c06 = dict(hidden_size=1024, intermediate_size=3072, num_hidden_layers=28, num_attention_heads=16,
               num_key_value_heads=8, head_dim=128, vocab_size=151936)          # Qwen3-0.6B
    c4 = dict(hidden_size=2560, intermediate_size=9728, num_hidden_layers=36, num_attention_heads=32,
              num_key_value_heads=8, head_dim=128, vocab_size=151936)          # Qwen3-4B
    assert round(speed_ceiling(c06, 0.5), 2) == 1.59 and round(speed_ceiling(c4, 0.5), 2) == 1.82
    w = weight_reads(c06)
    assert 0.94 < sparsity_to_match(c4, w["decoder"] + w["lm_head"]) < 0.95
    assert speed_ceiling(c4, 0.0) == 1.0
    assert gate({"score": 0.60, "unsup": 0.20}, {"score": 0.595, "unsup": 0.205})
    assert not gate({"score": 0.60, "unsup": 0.20}, {"score": 0.585, "unsup": 0.20})      # > 1 F1 point lost
    assert not gate({"score": 0.60, "unsup": 0.20}, {"score": 0.60, "unsup": 0.22})       # hallucinates more


def test_sparsifier_zeroes_the_target_fraction_on_a_tiny_model():
    import pytest
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from reverify import sparsity
    cfg = transformers.Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, vocab_size=100)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).eval()

    class Tok:
        def __call__(self, text, **k):
            return transformers.BatchEncoding({"input_ids": torch.randint(0, 100, (1, 40))})
    docs = [{"sents": ["A founded B."]}] * 4
    thr = sparsity.calibrate(model, Tok(), docs, (0.5,), no_think=True)
    assert len(thr) == 2 * 7 and all("0.5" in v for v in thr.values())   # q,k,v,o,gate,up,down per layer
    sp = sparsity.Sparsifier(model, thr, 0.5)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 100, (1, 40)))
    achieved = sp.remove()
    assert 0.3 < achieved < 0.7
    assert not any(m._forward_pre_hooks for _, m in sparsity.decoder_linears(model))    # hooks removed


def test_failed_publish_is_retried_and_report_survives_a_missing_challenge_file(monkeypatch):
    """2026-11-27: publish failed on a fresh CPU runtime (challenge_v1.jsonl not downloaded) and was never retried."""
    import argparse

    from reverify import baselines, pipeline
    from reverify.pipeline import retry_optional
    assert retry_optional("publish", argparse.Namespace(publish=True, retry_failed=False))
    assert not retry_optional("publish", argparse.Namespace(publish=False, retry_failed=False))
    assert not retry_optional("opus_dev", argparse.Namespace(publish=True, retry_failed=False))   # costs credits
    assert retry_optional("opus_dev", argparse.Namespace(publish=False, retry_failed=True))
    monkeypatch.setattr(pipeline, "_challenge_file", lambda ctx: False)
    groups = [("final test", [("redocred_test", 0), ("challenge_v1", 0)], "FINAL_X", "note")]
    assert baselines.with_challenge_file(None, groups) == [("final test", [("redocred_test", 0)], "FINAL_X", "note")]
    monkeypatch.setattr(pipeline, "_challenge_file", lambda ctx: True)
    assert baselines.with_challenge_file(None, groups) == groups


def test_pipeline_module_is_shared_when_run_as_main():
    """F-042: `python -m reverify.pipeline` and `import reverify.pipeline` must be one module (one CURRENT stage)."""
    import subprocess
    import sys
    from pathlib import Path
    code = ("import runpy, sys\nsys.argv = ['pipeline', '--help']\n"
            "try:\n    runpy.run_module('reverify.pipeline', run_name='__main__', alter_sys=True)\n"
            "except SystemExit:\n    pass\nimport reverify.pipeline as p\nprint(p.__name__)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.stdout.strip().splitlines()[-1] == "__main__", out.stderr[-500:]
