"""RE-Verify end-to-end pipeline: a resumable stage machine for free Colab T4 sessions across several accounts.

    python -m reverify.pipeline run --profile configs/pipeline_colab_t4.yaml --state-repo USER/re-verify-state
    python -m reverify.pipeline run --profile configs/pipeline_cpu_smoke.yaml --state-dir checkpoints/smoke_state
    python -m reverify.pipeline status --state-repo USER/re-verify-state

All state lives in one PRIVATE Hugging Face repo (or a local dir for the CPU rehearsal):
  state/STATUS.json   stage status + decisions        state/LOCK.json   single-runner lock with heartbeat
  ws/<path>           mirrored workspace files (results, silver data, top-k shards, chosen GGUF)
  <EXP>/checkpoint-N  training checkpoints (reverify.train.sft)   <EXP>/best_adapter, <EXP>/final_adapter
  private/challenge_v1.jsonl   the frozen test set, uploaded once by the user (never public)
Any account can run `run` again: finished stages are skipped, interrupted ones resume from their last saved unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # `python -m reverify.pipeline` runs this file as __main__; modules that `import reverify.pipeline` (baselines)
    # must get this same module object, or they see their own CURRENT and write logs to setup.log (F-042).
    sys.modules.setdefault("reverify.pipeline", sys.modules[__name__])
PY = sys.executable
CHALLENGE_SHA = "86efe21d72f123b08c6ecd6dca98484e9c4261a5d2c5657471c4ee44b773cfe5"
STAGES = ["student_sft", "student_dev", "teacher_sft", "teacher_dev", "gate_teacher", "opus_dev", "corpus",
          "silver_label", "silver_gate", "topk", "distill_seq", "distill_kd", "distill_dev", "select", "export",
          "final_test", "runtime", "publish"]
DISTILL_STAGES = ["corpus", "silver_label", "silver_gate", "topk", "distill_seq", "distill_kd", "distill_dev"]
OPTIONAL = {"opus_dev", "publish"}
# A Colab session that runs out of GPU quota dies without releasing the lock. A 3-minute heartbeat lets the next
# account take over after 8 minutes instead of 40 (F-039); partial results go up every 6 minutes in ONE commit.
# About 30 commits/hour in total (lock + partial results + checkpoints), well below Hub rate limits.
LOCK_STALE_S = 8 * 60
HEARTBEAT_S = 3 * 60
LIVE_PUSH_S = 6 * 60


# ============================================================== storage backends
class LocalBackend:
    def __init__(self, d):
        self.d = Path(d).resolve()
        self.d.mkdir(parents=True, exist_ok=True)
        self.label = f"local:{self.d}"

    def read(self, rel):
        p = self.d / rel
        return p.read_bytes() if p.exists() else None

    def write(self, rel, data: bytes):
        p = self.d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def push(self, local: Path, rel: str):
        dst = self.d / rel
        if local.is_dir():
            shutil.copytree(local, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(local, dst)

    def push_many(self, pairs: list[tuple[Path, str]]):
        for p, rel in pairs:
            if p.is_file():
                self.push(p, rel)

    def pull(self, prefix: str, dest: Path) -> bool:
        src = self.d / prefix
        if not src.exists():
            return False
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dest)
        return True

    def train_sync(self, cfg: dict) -> dict:
        return {**cfg, "sync_dir": str(self.d / cfg["experiment_id"]), "hub_repo": None}


class HubBackend:
    def __init__(self, repo: str):
        from huggingface_hub import HfApi
        self.repo, self.api = repo, HfApi()
        self.api.create_repo(repo, private=True, exist_ok=True)
        self.label = f"hf.co/{repo} (private)"

    def read(self, rel):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        try:
            return Path(hf_hub_download(self.repo, rel, force_download=True)).read_bytes()
        except EntryNotFoundError:
            return None

    def write(self, rel, data: bytes):
        self.api.upload_file(path_or_fileobj=data, path_in_repo=rel, repo_id=self.repo, commit_message=f"update {rel}")

    def push(self, local: Path, rel: str):
        for attempt in range(3):
            try:
                if local.is_dir():
                    self.api.upload_folder(folder_path=str(local), path_in_repo=rel, repo_id=self.repo,
                                           commit_message=f"sync {rel}")
                else:
                    self.api.upload_file(path_or_fileobj=str(local), path_in_repo=rel, repo_id=self.repo,
                                         commit_message=f"sync {rel}")
                return
            except Exception as e:  # transient network / rate limit
                print(f"[sync] upload of {rel} failed ({type(e).__name__}), retry {attempt + 1}/3", flush=True)
                time.sleep(20 * (attempt + 1))
        raise RuntimeError(f"could not upload {rel}")

    def push_many(self, pairs: list[tuple[Path, str]]):
        """Several files in ONE commit (the heartbeat's partial results), keeping the commit rate low (F-039)."""
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(p)) for p, rel in pairs if p.is_file()]
        if ops:
            self.api.create_commit(repo_id=self.repo, operations=ops, commit_message=f"sync {len(ops)} live files")

    def pull(self, prefix: str, dest: Path) -> bool:
        from huggingface_hub import snapshot_download
        tmp = ROOT / "_hub_pull"
        files = [f for f in self.api.list_repo_files(self.repo) if f == prefix or f.startswith(prefix.rstrip("/") + "/")]
        if not files:
            return False
        snapshot_download(self.repo, allow_patterns=files, local_dir=str(tmp))
        src = tmp / prefix
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dest)
        return True

    def train_sync(self, cfg: dict) -> dict:
        return {**cfg, "sync_dir": None, "hub_repo": self.repo}


# ============================================================== context
class Ctx:
    def __init__(self, profile_path: str, backend, args):
        self.profile = yaml.safe_load(open(ROOT / profile_path, encoding="utf-8"))
        self.profile_path = profile_path
        self.be, self.args = backend, args
        self.owner = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        raw = self.be.read("state/STATUS.json")
        self.status = json.loads(raw) if raw else {"stages": {}, "flags": {}, "profile": self.profile["profile"]}
        if self.status.get("profile") != self.profile["profile"]:
            raise SystemExit(f"state belongs to profile {self.status.get('profile')!r}, not {self.profile['profile']!r}")
        self.live_files: set[Path] = set()
        self._stop = threading.Event()

    # ---- status
    def save(self):
        self.be.write("state/STATUS.json", json.dumps(self.status, indent=1).encode())

    def mark(self, stage, status, info=None):
        self.status["stages"][stage] = {"status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "info": info or {}}
        self.save()

    def stage_status(self, stage):
        return self.status["stages"].get(stage, {}).get("status")

    # ---- lock + heartbeat
    def acquire(self, force=False):
        raw = self.be.read("state/LOCK.json")
        lock = json.loads(raw) if raw else {}
        age = time.time() - lock.get("heartbeat", 0)
        if lock.get("owner") and age < LOCK_STALE_S and not force:
            raise SystemExit(
                f"Another session ({lock['owner']}) is running this project (heartbeat {age / 60:.0f} min ago). "
                f"Run only one account at a time. If that session is dead, wait {(LOCK_STALE_S - age) / 60:.0f} min "
                f"or set FORCE_UNLOCK = True.")
        self._beat()
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _beat(self):
        self.be.write("state/LOCK.json", json.dumps({"owner": self.owner, "heartbeat": time.time()}).encode())

    def _heartbeat(self):
        last_push = time.time()
        while not self._stop.wait(HEARTBEAT_S):
            try:
                self._beat()
                if time.time() - last_push >= LIVE_PUSH_S:  # partial results: often enough to lose little, rarely
                    last_push = time.time()                 # enough to stay well inside Hugging Face commit limits
                    self.push_ws_many([p for p in list(self.live_files) if p.is_file()])
            except Exception as e:
                print(f"[heartbeat] {type(e).__name__}: {e}", flush=True)

    def release(self):
        self._stop.set()
        try:
            self.be.write("state/LOCK.json", json.dumps({"owner": None, "heartbeat": 0}).encode())
        except Exception:
            pass

    # ---- workspace mirroring
    def push_ws(self, local: Path):
        self.be.push(local, self._ws_rel(local))

    def push_ws_many(self, paths: list[Path]):
        if paths:
            self.be.push_many([(p, self._ws_rel(p)) for p in paths])

    @staticmethod
    def _ws_rel(local: Path) -> str:
        return "ws/" + local.resolve().relative_to(ROOT).as_posix()

    def pull_ws(self):
        print(f"[state] restoring workspace from {self.be.label}", flush=True)
        self.be.pull("ws", ROOT)

    # ---- helpers
    def train_cfg(self, key) -> dict:
        return yaml.safe_load(open(ROOT / self.profile["train"][key], encoding="utf-8"))

    def adapter(self, exp: dict) -> Path:
        out = ROOT / exp["output_dir"]
        for name in ("best_adapter", "final_adapter"):
            if (out / name / "adapter_config.json").exists():
                return out / name
        for name in ("best_adapter", "final_adapter"):
            if self.be.pull(f"{exp['experiment_id']}/{name}", out / name) and (out / name / "adapter_config.json").exists():
                return out / name
        raise SystemExit(f"adapter for {exp['experiment_id']} not found locally or in {self.be.label}")


LOG_DIR = Path("results") / "logs"
CURRENT = {"stage": None}  # set by run(); names the log file of the running stage


def stage_log() -> Path:
    return ROOT / LOG_DIR / f"{CURRENT['stage'] or 'setup'}.log"


def output_tail(raw: bytes, n: int = 30) -> str:
    """Last n lines of a command's output; progress-bar redraws (\\r) collapse to their final state."""
    lines = [ln.rstrip("\r").split("\r")[-1].rstrip() for ln in raw.decode("utf-8", "replace").split("\n")]
    return "\n".join([ln for ln in lines if ln.strip()][-n:])


def mem_info() -> str:
    """Free CPU RAM now and the peak RAM of finished child processes (Linux); '' elsewhere."""
    try:
        m = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in open("/proc/meminfo"))}
        import resource
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20  # KiB -> GiB
        return f"RAM available {m['MemAvailable'] / 2**20:.1f} of {m['MemTotal'] / 2**20:.1f} GiB; peak child RSS {peak:.1f} GiB"
    except (OSError, ImportError, KeyError, ValueError):
        return ""


def ram_total_gb() -> float:
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemTotal:"):
                return int(ln.split()[1]) / 2**20
    except OSError:
        pass
    return 0.0


def gpu_mem_gb() -> float:
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0
    except ImportError:
        return 0.0


def gen_scale(vram_gb: float) -> int:
    """Generation batch multiplier for teacher sampling and top-k by GPU memory: T4 (~15 GB) x1, L4 (~22 GB) x2,
    A100 (40/80 GB) x4. Only speed changes: same documents, prompts, sampling settings and fp16 weights (D-027)."""
    return 4 if vram_gb >= 35 else 2 if vram_gb >= 20 else 1


def hw_line() -> str:
    try:
        import torch
        g = f"GPU {torch.cuda.get_device_name(0)} ({gpu_mem_gb():.0f} GB)" if torch.cuda.is_available() else "no GPU"
    except ImportError:
        g = "no GPU (torch not installed)"
    return f"{g}; {mem_info()}"


def sh(cmd: list[str], env=None):
    """Run a command (see _sh_once). A process killed by the system (SIGKILL, exit -9: almost always the CPU-RAM
    limit) is retried once: every command here resumes from its saved progress, and the retry finds the model
    files already downloaded (F-040)."""
    try:
        return _sh_once(cmd, env)
    except RuntimeError as e:
        if not str(e).startswith("command failed (-9)"):
            raise
        import gc
        gc.collect()
        print(f"[retry] the process was killed by the system (exit -9, usually out of CPU RAM; {mem_info()}). "
              "Retrying once ...", flush=True)
        time.sleep(15)
        return _sh_once(cmd, env)


def _sh_once(cmd: list[str], env=None):
    """Run a command, stream its output live, append it to the stage log, and on failure raise an error that
    carries the last output lines (the traceback), so the report and the state repo show the real cause (F-033)."""
    line = "$ " + " ".join(str(c) for c in cmd)
    print(line, flush=True)
    log = stage_log()
    log.parent.mkdir(parents=True, exist_ok=True)
    out = getattr(sys.stdout, "buffer", None)
    tail = b""
    with open(log, "ab") as lf, subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env={**os.environ, **(env or {})},
                                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
        lf.write((line + "\n").encode())
        for chunk in iter(lambda: p.stdout.read1(65536), b""):
            if out is not None:
                out.write(chunk)
                out.flush()
            else:
                sys.stdout.write(chunk.decode("utf-8", "replace"))
            lf.write(chunk)
            lf.flush()
            tail = (tail + chunk)[-65536:]
        rc = p.wait()
    if rc != 0:
        hint = f"\n--- killed by the system (usually out of CPU RAM): {mem_info()}" if rc == -9 else ""
        raise RuntimeError(f"command failed ({rc}): {' '.join(str(c) for c in cmd[:6])} ...\n"
                           f"--- last output lines ---\n{output_tail(tail)}{hint}")


def sets_arg(sets: dict) -> list[str]:
    return [f"{k}:{v}" for k, v in sets.items()]


def run_id(tag: str, name: str, limit) -> str:
    return f"{tag}__{name}_{limit or 'all'}"


def b_f1(run: str, key="B_verifier"):
    p = ROOT / "results" / "runs" / f"{run}.json"
    return json.loads(p.read_text())[key]["micro_f1"] if p.exists() else None


def selection_score(ctx, tag, key="B_verifier"):
    vals = [b_f1(run_id(tag, s, ctx.profile["dev_sets"][s]), key) for s in ctx.profile["selection_sets"]]
    return None if any(v is None for v in vals) else round(sum(vals) / len(vals), 4)


# ============================================================== stages
def _train(ctx, key):
    cfg = ctx.be.train_sync(ctx.train_cfg(key))
    path = ROOT / "configs" / f"_active_{key}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8", newline="\n")
    sh([PY, "-m", "reverify.train.sft", "--config", str(path.relative_to(ROOT).as_posix()), "--resume", "auto"])
    ad = ctx.adapter(cfg)
    return True, {"experiment": cfg["experiment_id"], "adapter": str(ad.relative_to(ROOT).as_posix())}


def _dev_eval(ctx, key, base, batch_key="batch", quant4=False):
    _prefetch(base)
    cfg = ctx.train_cfg(key)
    ad = ctx.adapter(cfg)
    tag = cfg["experiment_id"]
    cmd = [PY, "-m", "reverify.eval.hf_eval", "--base", base, "--adapter", str(ad), "--tag", tag,
           "--sets", *sets_arg(ctx.profile["dev_sets"]), "--batch", ctx.profile["eval"][batch_key],
           "--max-new-tokens", ctx.profile["eval"]["max_new_tokens"]]
    # finished sets and the partial generations of the running set are uploaded by the heartbeat, so a session that
    # ends mid-evaluation resumes where it stopped (hf_eval skips finished sets and finished docs, F-039)
    live = [ROOT / "results" / sub / f"{run_id(tag, s, lim)}{ext}" for s, lim in ctx.profile["dev_sets"].items()
            for sub, ext in (("runs", ".json"), ("raw_outputs", ".jsonl"), ("raw_outputs", ".partial.jsonl"))]
    ctx.live_files.update(live)
    try:
        sh(cmd + (["--no-think"] if ctx.profile["no_think"] else []) + (["--quant4"] if quant4 else []))
    finally:
        ctx.live_files.difference_update(live)
    for s, lim in ctx.profile["dev_sets"].items():
        ctx.push_ws(ROOT / "results" / "runs" / f"{run_id(tag, s, lim)}.json")
        ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{run_id(tag, s, lim)}.jsonl")
    return True, {"tag": tag, "selection_B_f1": selection_score(ctx, tag), "selection_B+_f1": selection_score(ctx, tag, "B+_verifier_hedge")}


def teacher_quant4(profile: dict) -> bool:
    """A teacher too large for 16-bit inference (BHIMM-4B profile: Qwen3-32B = 64 GB in fp16) is loaded in 4-bit NF4
    for its dev runs, silver labels and top-k logits, as it was trained (QLoRA). Default off: the 0.6B run unchanged."""
    return bool(profile.get("teacher_quant4", False))


def gpu_too_small(profile: dict, stage: str, vram_gb: float) -> float | None:
    """Minimum GPU memory (GB) of a stage from the profile's `gpu_min_gb`, if this GPU is smaller; else None."""
    need = (profile.get("gpu_min_gb") or {}).get(stage)
    return need if need and vram_gb < need else None


def st_student_sft(ctx):
    return _train(ctx, "student_sft")


def st_student_dev(ctx):
    return _dev_eval(ctx, "student_sft", ctx.profile["student_base"])


def st_teacher_sft(ctx):
    return _train(ctx, "teacher_sft")


def st_teacher_dev(ctx):
    return _dev_eval(ctx, "teacher_sft", ctx.profile["teacher_base"], "teacher_batch", teacher_quant4(ctx.profile))


def st_gate_teacher(ctx):
    s = selection_score(ctx, ctx.train_cfg("student_sft")["experiment_id"])
    t = selection_score(ctx, ctx.train_cfg("teacher_sft")["experiment_id"])
    margin = ctx.profile["gates"]["teacher_margin"]
    passed = t is not None and s is not None and t >= s + margin
    ctx.status["flags"]["distill"] = passed
    info = {"student": s, "teacher": t, "required_margin": margin, "passed": passed}
    o = selection_score(ctx, "OPUS55")
    if o is not None:
        info["opus_dev"] = o
        info["teacher_vs_opus"] = round(t - o, 4) if t is not None else None
    print(f"[gate T] student={s} teacher={t} margin={margin} -> {'PASS' if passed else 'FAIL: distillation skipped'}")
    return True, info


def st_opus_dev(ctx):
    if not ctx.args.run_opus:
        return None, {"reason": "RUN_OPUS is off"}
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None, {"reason": "no ANTHROPIC_API_KEY secret"}
    for s, lim in ctx.profile["dev_sets"].items():
        rid = run_id("OPUS55", s, lim)
        ctx.live_files.add(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
        sh([PY, "-m", "reverify.eval.opus_competitor", "--data", s, "--run-id", rid, "--effort",
            ctx.profile["opus"]["effort"], *(["--limit", lim] if lim else [])])
        ctx.push_ws(ROOT / "results" / "runs" / f"{rid}.json")
        ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
    return True, {"selection_B_f1": selection_score(ctx, "OPUS55")}


def st_corpus(ctx):
    c = ctx.profile["corpus"]
    out = ROOT / "data" / "processed" / "corpus_unlabeled.jsonl"
    if not out.exists():
        sh([PY, "-m", "reverify.distill.corpus", "--wiki", c["wiki"], "--edgar", c["edgar"], "--max-sents", c["max_sents"],
            "--out", str(out.relative_to(ROOT).as_posix())])
        ctx.push_ws(out)
    n = sum(1 for _ in open(out, encoding="utf-8"))
    return True, {"docs": n}


def _worker(ctx, name):
    _prefetch(ctx.profile["teacher_base"])  # both workers load the teacher
    be = ["--state-repo", ctx.args.state_repo] if ctx.args.state_repo else ["--state-dir", ctx.args.state_dir]
    # fewer glibc malloc arenas: lower RSS while the multi-threaded loader reads the 8 GB teacher (F-040)
    sh([PY, "-m", "reverify.pipeline", "worker", name, "--profile", ctx.profile_path, *be], env={"MALLOC_ARENA_MAX": "2"})


def st_silver_label(ctx):
    partial = ROOT / "data" / "extra" / "silver_raw" / "dev.partial.jsonl"
    ctx.live_files.add(partial)  # Gate Q labeling of the gold dev docs is resumable too
    try:
        _worker(ctx, "silver_label")
    finally:
        ctx.live_files.discard(partial)
    n = len(list((ROOT / "data" / "extra" / "silver_raw").glob("chunk_*.jsonl")))
    return True, {"chunks": n}


def st_silver_gate(ctx):
    from reverify.distill.silver import apply_votes, load_jsonl, proxy_precision, save_jsonl
    from reverify.inference.llamacpp_runner import load_eval_docs
    sv, g = ctx.profile["silver"], ctx.profile["gates"]
    raw = {}
    for f in sorted((ROOT / "data" / "extra" / "silver_raw").glob("chunk_*.jsonl")):
        for r in load_jsonl(f):
            raw[r["id"]] = r
    dev_raw = {r["id"]: r for r in load_jsonl(ROOT / "data" / "extra" / "silver_raw" / "dev.jsonl")}
    gold = [d for s in ctx.profile["selection_sets"] for d in load_eval_docs(s, ctx.profile["dev_sets"][s])]
    tried = []
    for mv in sorted({sv["min_votes"], sv["samples"]}):
        p = proxy_precision(gold, dev_raw, mv)
        tried.append({"min_votes": mv, **p})
        if p["precision"] >= g["labeler_precision"] and p["pred"] > 0:
            break
    best = tried[-1]
    passed = best["precision"] >= g["labeler_precision"] and best["pred"] > 0
    if g.get("force_distill"):  # CPU rehearsal profile only: exercise the distillation code even with a toy teacher
        print("[gate Q] force_distill=true (rehearsal profile): continuing regardless of the gate")
        passed = True
    ctx.status["flags"]["distill"] = passed
    corpus = load_jsonl(ROOT / "data" / "processed" / "corpus_unlabeled.jsonl")
    silver, st = apply_votes(corpus, raw, best["min_votes"])
    out = ROOT / "data" / "processed" / "silver_train.jsonl"
    save_jsonl(silver if passed else [], out)
    ctx.push_ws(out)
    audit = ROOT / "data" / "extra" / "silver_audit.csv"  # optional human check (docs/COLAB_RUNBOOK.md)
    rng = random.Random(13)
    with open(audit, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "source", "text", "subject", "relation", "object", "evidence", "correct(y/n)"])
        for d in rng.sample(silver, min(sv["audit_docs"], len(silver))):
            ents = {e["id"]: e["names"][0] for e in d["entities"]}
            text = " ".join(f"[{i}] {s}" for i, s in enumerate(d["sents"]))
            for r in d["relations"] or [None]:
                w.writerow([d["id"], d.get("source"), text, *( [ents[r["subject_id"]], r["relation"], ents[r["object_id"]],
                            r["evidence"]] if r else ["", "(no relation)", "", ""]), ""])
    ctx.push_ws(audit)
    print(f"[gate Q] labeler precision on gold dev docs: {tried} -> {'PASS' if passed else 'FAIL: distillation skipped'}")
    return True, {"tried": tried, "passed": passed, "silver": st}


def st_topk(ctx):
    _worker(ctx, "topk")
    return True, {"shards": len(list((ROOT / "data" / "extra" / "topk").glob("shard_*.pt")))}


def st_distill_seq(ctx):
    return _train(ctx, "distill_seq")


def st_distill_kd(ctx):
    return _train(ctx, "distill_kd")


def st_distill_dev(ctx):
    info = {}
    for key in ("distill_seq", "distill_kd"):
        _, i = _dev_eval(ctx, key, ctx.profile["student_base"])
        info[key] = i
    return True, info


def st_select(ctx):
    base = ctx.train_cfg("student_sft")["experiment_id"]
    gain = ctx.profile["gates"]["distill_min_gain"]
    cands = {"student_sft": selection_score(ctx, base)}
    if ctx.status["flags"].get("distill"):
        for key in ("distill_seq", "distill_kd"):
            cands[key] = selection_score(ctx, ctx.train_cfg(key)["experiment_id"])
    unsup = {k: unsup_rate(ctx.train_cfg(k)["experiment_id"]) for k in cands}
    choice = select_choice(cands, unsup, gain, ctx.profile["gates"].get("max_unsup_increase"))
    cfg = ctx.train_cfg(choice)
    tag = cfg["experiment_id"]
    pipe = "B+" if (selection_score(ctx, tag, "B+_verifier_hedge") or 0) > (selection_score(ctx, tag) or 0) else "B"
    ctx.status["selected"] = {"key": choice, "tag": tag, "base": cfg["base_model"], "pipeline": pipe,
                              "adapter": str(ctx.adapter(cfg).relative_to(ROOT).as_posix())}
    print(f"[select] candidates={cands} -> {choice} ({tag}), pipeline {pipe}")
    return True, {"candidates": cands, "unsupported_redocred_dev": unsup, "choice": choice, "pipeline": pipe}


def unsup_rate(tag: str, key: str = "B_verifier") -> float | None:
    """Unsupported rate (predictions without support in the gold annotation) on the Re-DocRED dev subset."""
    runs = sorted((ROOT / "results" / "runs").glob(f"{tag}__redocred_dev_*.json"))
    return json.loads(runs[0].read_text())[key]["unsupported_rate"] if runs else None


def select_choice(cands: dict, unsup: dict, gain: float, max_unsup_increase: float | None = None) -> str:
    """The baseline student unless a distilled one is >= `gain` better on dev F1 and, when the profile sets
    `max_unsup_increase` (BHIMM-4B, D-035), does not hallucinate more: its unsupported rate on Re-DocRED dev may exceed
    the baseline's by at most that much."""
    choice = "student_sft"
    for key, v in cands.items():
        if key == "student_sft" or v is None or v < cands["student_sft"] + gain or v <= cands[choice]:
            continue
        if max_unsup_increase is not None and (unsup.get(key) is None or unsup.get("student_sft") is None or
                                               unsup[key] > unsup["student_sft"] + max_unsup_increase):
            continue
        choice = key
    return choice


def sel_adapter(ctx) -> str:
    """Selected adapter, restored from the state repo if this session has never seen it."""
    return str(ctx.adapter(ctx.train_cfg(ctx.status["selected"]["key"])))


def _git_head(d: Path) -> str:
    r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _llama_cpp(ctx) -> Path:
    """llama.cpp checkout for convert_hf_to_gguf.py, at the commit matching the installed runtime (F-031)."""
    from reverify.export import LLAMA_CPP_COMMIT
    d = ROOT / "tools" / "llama.cpp"
    if not (d / ".git").exists() or _git_head(d) != LLAMA_CPP_COMMIT:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        sh(["git", "init", "-q", str(d)])
        sh(["git", "-C", str(d), "fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", LLAMA_CPP_COMMIT])
        sh(["git", "-C", str(d), "checkout", "-q", "FETCH_HEAD"])
    sh([PY, "-m", "pip", "install", "-q", str(d / "gguf-py")])
    return d


def st_export(ctx):
    ex, sel = ctx.profile["export"], ctx.status["selected"]
    if not ex["enabled"]:
        return None, {"reason": "export disabled in this profile"}
    key = "B+_verifier_hedge" if sel["pipeline"] == "B+" else "B_verifier"
    out = ROOT / "exports" / sel["tag"]
    if not (out / "PACKAGE.json").exists():
        lc = _llama_cpp(ctx)
        sh([PY, "-m", "reverify.export", "--base", sel["base"], "--adapter", sel_adapter(ctx), "--out", str(out),
            "--quants", *ex["quants"], "--llama-cpp-dir", str(lc)])
    pkg = json.loads((out / "PACKAGE.json").read_text())
    rows = []
    for q in ex["quants"]:
        gguf = out / f"reverify-{q}.gguf"
        scores, refs = [], []
        for s, lim in ex["eval_sets"].items():
            rid = run_id(f"{sel['tag']}_{q}", s, lim)
            if not (ROOT / "results" / "runs" / f"{rid}.json").exists():
                ctx.live_files.add(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
                sh([PY, "-m", "reverify.inference.llamacpp_runner", "--model", gguf, "--data", s, "--run-id", rid,
                    "--short-prompt", "--no-grammar", "--threads", ctx.profile["final"]["threads"],
                    *(["--limit", lim] if lim else ["--limit", 0]), *(["--no-think"] if ctx.profile["no_think"] else [])])
                ctx.push_ws(ROOT / "results" / "runs" / f"{rid}.json")
            scores.append(b_f1(rid, key))
            refs.append(b_f1(run_id(sel["tag"], s, ctx.profile["dev_sets"].get(s, lim)), key))
        f1, ref = sum(scores) / len(scores), (sum(refs) / len(refs) if all(r is not None for r in refs) else None)
        rows.append({"quant": q, "mb": pkg[gguf.name]["mb"], "f1": round(f1, 4), "ref_f1": ref,
                     "keeps": ref is None or f1 >= ex["keep_frac"] * ref})
    ok = [r for r in rows if r["keeps"] and r["mb"] <= ex["max_mb"]]
    chosen = min(ok, key=lambda r: r["mb"]) if ok else max(rows, key=lambda r: r["f1"])
    sel["gguf"] = str((out / f"reverify-{chosen['quant']}.gguf").relative_to(ROOT).as_posix())
    sel["size_target_met"] = bool(ok)
    ctx.push_ws(out / "PACKAGE.json")
    ctx.push_ws(ROOT / sel["gguf"])
    print(f"[export] {rows} -> {chosen['quant']} ({chosen['mb']} MB){'' if ok else ' (size/quality target NOT met)'}")
    return True, {"quants": rows, "chosen": chosen["quant"], "size_target_met": bool(ok)}


def _challenge_file(ctx) -> bool:
    dst = ROOT / "benchmark" / "challenge_v1.jsonl"
    cands = [dst, Path("/content/challenge_v1.jsonl"), ROOT / "challenge_v1.jsonl"]
    for c in cands:
        if c.exists() and hashlib.sha256(c.read_bytes()).hexdigest() == CHALLENGE_SHA:
            if c != dst:
                shutil.copy(c, dst)
            ctx.be.push(dst, "private/challenge_v1.jsonl")
            return True
        if c.exists():
            print(f"[final] {c} has the wrong sha256 - ignored (expected {CHALLENGE_SHA[:12]}...)")
    return ctx.be.pull("private/challenge_v1.jsonl", dst) and hashlib.sha256(dst.read_bytes()).hexdigest() == CHALLENGE_SHA


def st_final_test(ctx):
    sel, fin = ctx.status["selected"], ctx.profile["final"]
    sys_tag = f"FINAL_{sel['tag']}"
    missing = []
    for s, lim in fin["sets"].items():
        if s == "challenge_v1" and not _challenge_file(ctx):
            missing.append(s)
            continue
        rid = run_id(sys_tag, s, lim)
        if not (ROOT / "results" / "runs" / f"{rid}.json").exists():
            ctx.live_files.add(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
            if fin["runtime"] == "gguf":
                sh([PY, "-m", "reverify.inference.llamacpp_runner", "--model", ROOT / sel["gguf"], "--data", s, "--run-id", rid,
                    "--short-prompt", "--no-grammar", "--threads", fin["threads"], "--limit", lim or 0,
                    *(["--no-think"] if ctx.profile["no_think"] else [])])
            else:
                sh([PY, "-m", "reverify.eval.hf_eval", "--base", sel["base"], "--adapter", sel_adapter(ctx), "--tag", sys_tag,
                    "--sets", f"{s}:{lim}", "--batch", ctx.profile["eval"]["batch"], "--max-new-tokens",
                    ctx.profile["eval"]["max_new_tokens"], *(["--no-think"] if ctx.profile["no_think"] else [])])
            ctx.push_ws(ROOT / "results" / "runs" / f"{rid}.json")
            ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{rid}.jsonl")
        if ctx.args.run_opus and os.environ.get("ANTHROPIC_API_KEY"):
            oid = run_id("OPUS55_FINAL", s, lim)
            if not (ROOT / "results" / "runs" / f"{oid}.json").exists():
                ctx.live_files.add(ROOT / "results" / "raw_outputs" / f"{oid}.jsonl")
                sh([PY, "-m", "reverify.eval.opus_competitor", "--data", s, "--run-id", oid, "--effort",
                    ctx.profile["opus"]["effort"], *(["--limit", lim] if lim else [])])
                ctx.push_ws(ROOT / "results" / "runs" / f"{oid}.json")
                ctx.push_ws(ROOT / "results" / "raw_outputs" / f"{oid}.jsonl")
    if missing:
        print("[final] challenge_v1.jsonl is needed: upload it once to the Colab Files panel (/content) and Run all again. "
              "It is checked by sha256 and stored only in your PRIVATE state repo.")
        return False, {"waiting_for": missing}
    return True, {"system": sys_tag}


RT_SETS = ("dev_sets", "holdout")


def runtime_rule(plain: dict, auto: dict) -> str:
    """Pre-registered (D-029), dev data only: the windowed runtime replaces the tested configuration if its mean
    selection F1 is not lower and its unsupported rate on Re-DocRED dev is not worse by more than 0.02."""
    return "auto" if auto["score"] >= plain["score"] and auto["unsup"] <= plain["unsup"] + 0.02 else "plain"


def _rt_run(ctx, mode, s, lim):
    sel, rt = ctx.status["selected"], ctx.profile["runtime"]
    rid = run_id(f"RT_{mode}_{sel['tag']}", s, lim)
    if not (ROOT / "results" / "runs" / f"{rid}.json").exists():
        raw = ROOT / "results" / "raw_outputs" / f"{rid}.jsonl"
        ctx.live_files.add(raw)  # resumable per document
        sh([PY, "-m", "reverify.inference.llamacpp_runner", "--model", ROOT / sel["gguf"], "--data", s, "--run-id", rid,
            "--short-prompt", "--no-grammar", "--threads", ctx.profile["final"]["threads"], "--limit", lim or 0,
            "--mode", mode, "--n-ctx", rt["n_ctx"] if mode == "auto" else 4096, "--window", rt["window"],
            "--overlap", rt["overlap"], *(["--no-think"] if ctx.profile["no_think"] else [])])
        ctx.push_ws(ROOT / "results" / "runs" / f"{rid}.json")
        ctx.push_ws(raw)
        ctx.live_files.discard(raw)
    return rid


def _rt_summary(rid, key):
    r = json.loads((ROOT / "results" / "runs" / f"{rid}.json").read_text())
    return {"f1": r[key]["micro_f1"], "unsup": r[key]["unsupported_rate"], "trunc": r["efficiency"]["truncated_rate"],
            "p50_s": r["efficiency"]["p50_latency_s"], "peak_rss_mb": r["meta"].get("peak_rss_mb")}


def st_runtime(ctx):
    """Choose the deployed runtime on dev data, then measure both modes on held-out Re-DocRED dev documents (D-029)."""
    rt, sel = ctx.profile.get("runtime"), ctx.status["selected"]
    if not rt:
        return None, {"reason": "no runtime section in this profile"}
    key = "B+_verifier_hedge" if sel["pipeline"] == "B+" else "B_verifier"
    dev = {}
    for mode in ("plain", "auto"):
        runs = {s: _rt_summary(_rt_run(ctx, mode, s, lim), key) for s, lim in rt["dev_sets"].items()}
        sel_sets = [s for s in ctx.profile["selection_sets"] if s in runs]
        dev[mode] = {"score": round(sum(runs[s]["f1"] for s in sel_sets) / len(sel_sets), 4),
                     "unsup": runs["redocred_dev"]["unsup"], "sets": runs}
    choice = runtime_rule(dev["plain"], dev["auto"])
    held = {mode: {s: _rt_summary(_rt_run(ctx, mode, s, lim), key) for s, lim in rt["holdout"].items()}
            for mode in ("plain", "auto")}
    sel["runtime"] = {"mode": choice, "n_ctx": rt["n_ctx"] if choice == "auto" else 4096, "window": rt["window"],
                      "overlap": rt["overlap"], "threads": ctx.profile["final"]["threads"]}
    print(f"[runtime] dev plain={dev['plain']['score']} auto={dev['auto']['score']} -> {choice}; held-out {held}", flush=True)
    return True, {"choice": choice, "dev": {m: {k: v for k, v in d.items() if k != "sets"} for m, d in dev.items()},
                  "dev_sets": {m: d["sets"] for m, d in dev.items()}, "holdout": held}


def _release_files(ctx, sel) -> dict:
    """Release extras (D-031): merged fp16 weights for transformers and the other GGUF sizes that passed the export
    quality rule, rebuilt from the selected adapter by the same export procedure. The tested q4_k_m file is reused."""
    rows = ctx.status["stages"].get("export", {}).get("info", {}).get("quants", [])
    chosen = Path(sel["gguf"]).name
    extra = [r["quant"] for r in rows if r.get("keeps") and f"reverify-{r['quant']}.gguf" != chosen]
    rel = ROOT / "exports" / f"{sel['tag']}_release"
    if not (rel / "PACKAGE.json").exists():
        sh([PY, "-m", "reverify.export", "--base", sel["base"], "--adapter", sel_adapter(ctx), "--out", rel,
            "--quants", *(extra or ["q8_0"]), "--llama-cpp-dir", _llama_cpp(ctx)])
    (rel / "reverify-f16.gguf").unlink(missing_ok=True)  # 1.2 GB intermediate, not published
    return {"merged": rel / "merged", "ggufs": [rel / f"reverify-{q}.gguf" for q in extra], "rows": rows}


def _release_notes(ctx, sel) -> tuple[Path, Path]:
    """Model-card inputs written from the state repo: the untuned-Qwen comparison (as in the report) and facts."""
    from reverify import baselines
    d = ROOT / "results" / "release"
    d.mkdir(parents=True, exist_ok=True)
    md = d / "qwen_comparison.md"
    lines = [ln.replace("## ", "### ", 1) if ln.startswith("## ") else ln for ln in baselines.report_section(ctx)]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    rt = ctx.status["stages"].get("runtime", {}).get("info", {})
    held = (rt.get("holdout") or {}).get((sel.get("runtime") or {}).get("mode", "plain"), {})
    info = {"quants": ctx.status["stages"].get("export", {}).get("info", {}).get("quants", []),
            "peak_rss_mb": max([v.get("peak_rss_mb") or 0 for v in held.values()] or [0]) or None,
            "distilled": sel["key"].startswith("distill"), "teacher": ctx.profile["teacher_base"],
            "silver": ctx.status["stages"].get("silver_gate", {}).get("info", {})}
    js = d / "release_info.json"
    js.write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    return md, js


def st_publish(ctx):
    a = ctx.args
    if not a.publish:
        return None, {"reason": "PUBLISH is off"}
    sel = ctx.status["selected"]
    if not sel.get("gguf"):
        return False, {"reason": "no exported GGUF"}
    extras = _release_files(ctx, sel)
    qwen_md, info_js = _release_notes(ctx, sel)
    attach = [p.stem for p in (ROOT / "results" / "runs").glob("*.json")
              if p.stem.startswith(("CPU_", "BASE_")) or p.stem.startswith("RT_") and sel["tag"] in p.stem]
    runs = [p.stem for p in (ROOT / "results" / "runs").glob(f"FINAL_{sel['tag']}__*.json")]
    runs += [run_id(sel["tag"], s, l) for s, l in ctx.profile["dev_sets"].items()]
    rt = sel.get("runtime") or {"mode": "plain", "n_ctx": 4096, "window": 8, "overlap": 2}
    runs += [p.stem for p in (ROOT / "results" / "runs").glob(f"RT_*_{sel['tag']}__redocred_dev_holdout_*.json")]
    comp = [p.stem for p in (ROOT / "results" / "runs").glob("OPUS55_FINAL__*.json")]
    cmd = [PY, "scripts/publish_hf.py", "--model-repo", a.model_repo, "--gguf", ROOT / sel["gguf"], *extras["ggufs"],
           "--merged-dir", extras["merged"], "--extra-md", qwen_md, "--release-info", info_js,
           "--attach-runs", *sorted(set(attach) - set(runs)), "--adapter", sel_adapter(ctx),
           "--attach-files", *sorted((ROOT / "results" / "speed").glob("SPEED_*.json")),  # tokens/s (D-032)
           "--file-prefix", (ctx.profile.get("publish") or {}).get("file_prefix", "BHIMM-0.6B"),
           "--base-model", sel["base"], "--runs", *runs, "--github-url", a.github_url or "https://github.com/",
           "--hardware", "Colab CPU (2 threads) for llama.cpp runs; GPU for the transformers dev runs",
           "--mode", rt["mode"], "--n-ctx", rt["n_ctx"], "--window", rt["window"], "--overlap", rt["overlap"],
           "--hedge", "1" if sel["pipeline"] == "B+" else "0"]
    if comp:
        cmd += ["--competitor-runs", *comp]
    space_note = None
    if a.space_repo and a.github_url:
        cmd += ["--space-repo", a.space_repo]
    elif a.space_repo:  # the Space installs the code from GitHub; without a URL its build would fail
        space_note = "demo Space skipped: set GITHUB_URL (a public repo with this code) to publish it"
        print("[publish] " + space_note, flush=True)
    if a.private:
        cmd += ["--private"]
    sh(cmd)
    return True, {"model_repo": a.model_repo, "space_repo": a.space_repo if space_note is None else None, "note": space_note}


STAGE_FUNCS = {n: globals()[f"st_{n}"] for n in STAGES}


# ============================================================== workers (heavy GPU jobs in their own process)
def pending_chunks(corpus: list[dict], done: set, chunk: int):
    """(start offset, docs not yet labeled) per chunk of the corpus; fully labeled chunks are skipped (F-040)."""
    for i in range(0, len(corpus), chunk):
        todo = [x for x in corpus[i:i + chunk] if x["id"] not in done]
        if todo:
            yield i, todo


def _prefetch(model_id: str):
    """Download model files in a short-lived process, so the process that loads the model onto the GPU does not also
    hold download buffers (the 4B teacher was killed for CPU RAM while loading right after downloading, F-040)."""
    sh([PY, "-c", f"from huggingface_hub import snapshot_download; snapshot_download({model_id!r})"])


def worker(name, ctx):
    from reverify.eval.hf_eval import load_model
    from reverify.inference.llamacpp_runner import load_eval_docs
    tcfg = ctx.train_cfg("teacher_sft")
    scale = gen_scale(gpu_mem_gb())
    print(f"[worker] {name}: {hw_line()}; generation batch x{scale}", flush=True)
    model, tok = load_model(ctx.profile["teacher_base"], str(ctx.adapter(tcfg)), quant4=teacher_quant4(ctx.profile))
    print(f"[worker] teacher loaded; {mem_info()}", flush=True)
    no_think = ctx.profile["no_think"]
    if name == "silver_label":
        from reverify.distill.silver import label_docs, load_jsonl, save_jsonl
        sv = ctx.profile["silver"]
        kw = dict(samples=sv["samples"], temperature=sv["temperature"], top_p=sv["top_p"],
                  batch_docs=sv["batch_docs"] * scale, max_new_tokens=ctx.profile["eval"]["max_new_tokens"])
        d = ROOT / "data" / "extra" / "silver_raw"
        d.mkdir(parents=True, exist_ok=True)
        dev = d / "dev.jsonl"
        if not dev.exists():  # same procedure on gold dev docs -> Gate Q
            gold = [x for s in ctx.profile["selection_sets"] for x in load_eval_docs(s, ctx.profile["dev_sets"][s])]
            partial = d / "dev.partial.jsonl"
            raw = label_docs(model, tok, gold, no_think, cache=partial, **kw)
            save_jsonl([{"id": k, **v} for k, v in raw.items()], dev)
            ctx.push_ws(dev)
            partial.unlink(missing_ok=True)
        corpus = load_jsonl(ROOT / "data" / "processed" / "corpus_unlabeled.jsonl")
        # Resume by document id, not by chunk number: chunk files written with another chunk size (300 before F-039,
        # now 50) would otherwise mark the wrong documents as done (F-040). silver_gate merges all chunk files by id.
        done = {r["id"] for f in d.glob("chunk_*.jsonl") for r in load_jsonl(f)}
        print(f"[silver] {len(done & {x['id'] for x in corpus})}/{len(corpus)} corpus docs already labeled", flush=True)
        for i, todo in pending_chunks(corpus, done, sv["chunk"]):
            k = 0
            while (f := d / f"chunk_s{i:06d}_{k}.jsonl").exists():
                k += 1
            raw = label_docs(model, tok, todo, no_think, **kw)
            save_jsonl([{"id": k_, **v} for k_, v in raw.items()], f)
            done.update(raw)
            ctx.push_ws(f)
            print(f"[silver] {f.name} done ({len(done & {x['id'] for x in corpus})}/{len(corpus)} docs)", flush=True)
    elif name == "topk":
        from reverify.distill import topk
        from reverify.train.sft import load_mix
        kcfg = ctx.train_cfg("distill_kd")
        docs = load_mix(kcfg, "train")
        tk = ctx.profile["topk"]
        d = ROOT / kcfg["kd"]["topk_path"]
        d.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(docs), tk["shard"]):
            f = d / f"shard_{i // tk['shard']:04d}.pt"
            if f.exists():
                continue
            topk.save(topk.compute(model, tok, docs[i:i + tk["shard"]], kcfg["seq_len"], tk["k"], tk["batch"] * scale), f)
            ctx.push_ws(f)
            print(f"[topk] {f.name} done ({min(i + tk['shard'], len(docs))}/{len(docs)} docs)", flush=True)


# ============================================================== driver
# Stages that need the GPU. All others (gates, corpus download, selection, GGUF export, the llama.cpp final test,
# Opus, publishing) run on a free CPU runtime, which saves GPU quota (F-039).
GPU_STAGES = {"student_sft", "student_dev", "teacher_sft", "teacher_dev", "silver_label", "topk", "distill_seq",
              "distill_kd", "distill_dev"}
TEACHER_STAGES = ("teacher_dev", "silver_label", "topk")  # load the 4B teacher in 16-bit (CPU-RAM peak, F-040)


def retry_optional(stage: str, args) -> bool:
    """A failed optional stage is retried with --retry-failed, and `publish` whenever PUBLISH is on: it only uploads,
    resumes, and costs nothing (a failed publish was otherwise never retried, 2026-11-27). Opus is never retried
    implicitly: it spends API credits."""
    return bool(getattr(args, "retry_failed", False) or (stage == "publish" and getattr(args, "publish", False)))


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _gpu_work_left(ctx, stage) -> bool:
    later = STAGES[STAGES.index(stage):]
    return any(s in GPU_STAGES and ctx.stage_status(s) not in ("done", "skipped")
               and not (s in DISTILL_STAGES and ctx.status["flags"].get("distill") is False) for s in later)


def run(ctx, only=None, stop_after=None):
    from reverify.report import write_report
    if not (ROOT / "data" / "processed" / "redocred_dev.jsonl").exists():
        sh([PY, "-m", "reverify.data.download"])
        sh([PY, "-m", "reverify.data.build"])
    ctx.pull_ws()
    print(f"[hw] {hw_line()}", flush=True)
    if _cuda() and 0 < ram_total_gb() < 20 and any(ctx.stage_status(s) not in ("done", "skipped") for s in TEACHER_STAGES):
        print("[tip] loading the 4B teacher comes close to this runtime's CPU-RAM limit. With Colab Pro/Pro+ choose "
              "Runtime -> Change runtime type -> High-RAM; on the free tier nothing to do (a RAM kill is retried once).",
              flush=True)
    try:
        for stage in STAGES:
            if only and stage not in only:
                continue
            st = ctx.stage_status(stage)
            if st in ("done", "skipped") or (st == "failed" and stage in OPTIONAL and not retry_optional(stage, ctx.args)):
                continue
            if stage in DISTILL_STAGES and ctx.status["flags"].get("distill") is False:
                ctx.mark(stage, "skipped", {"reason": "a distillation gate failed"})
                continue
            if ctx.profile.get("gpu_required") and stage in GPU_STAGES and not _cuda():
                print(f"[stage] {stage} needs a GPU: Runtime -> Change runtime type -> T4 GPU (or L4/A100 with Colab "
                      "Pro), then Run all. "
                      "(Nothing was lost; it starts here next time.)", flush=True)
                break
            if _cuda() and (need := gpu_too_small(ctx.profile, stage, gpu_mem_gb())):
                print(f"[stage] {stage} needs a GPU with at least {need} GB (this one: {gpu_mem_gb():.0f} GB). Runtime -> "
                      "Change runtime type -> A100 GPU (or L4 where the profile allows it), then Run all. "
                      "(Nothing was lost; it starts here next time.)", flush=True)
                break
            if ctx.profile.get("gpu_required") and _cuda() and stage not in GPU_STAGES and not _gpu_work_left(ctx, stage):
                print(f"[tip] every remaining stage ({stage} onward) runs on the CPU. To save GPU quota you can stop here and "
                      "continue on a free CPU runtime (Runtime -> Change runtime type -> CPU, then Run all).", flush=True)
            print(f"\n{'=' * 70}\n[stage] {stage}  ({STAGES.index(stage) + 1}/{len(STAGES)})  {time.strftime('%H:%M:%S')}\n{'=' * 70}",
                  flush=True)
            t0 = time.time()
            CURRENT["stage"] = stage
            log = stage_log()
            ctx.live_files.add(log)  # the heartbeat uploads the growing log every few minutes
            try:
                ok, info = STAGE_FUNCS[stage](ctx)
            except Exception as e:
                ok, info = False, {"error": f"{type(e).__name__}: {e}"}
            finally:
                CURRENT["stage"] = None
                ctx.live_files.discard(log)
            if log.exists():
                try:
                    ctx.push_ws(log)
                except Exception as e:
                    print(f"[log] upload failed: {type(e).__name__}: {e}", flush=True)
            info = {**(info or {}), "minutes": round((time.time() - t0) / 60, 1)}
            if ok is None:
                # an optional stage that is merely switched off stays "off" and is re-checked on the next run
                ctx.mark(stage, "off" if stage in OPTIONAL else "skipped", info)
            elif ok:
                ctx.mark(stage, "done", info)
            else:
                ctx.mark(stage, "failed", info)
                if stage not in OPTIONAL:
                    print(f"[stage] {stage} did not complete: {info}. Run all again to retry/resume.", flush=True)
                    break
            print(f"[stage] {stage}: {ctx.stage_status(stage)} {info}", flush=True)
            if stop_after == stage:
                break
    finally:
        try:
            rep = write_report(ctx)
            ctx.push_ws(rep)
        except Exception as e:
            print(f"[report] {type(e).__name__}: {e}")
        ctx.release()
    return ctx.status


def run_baselines(ctx, a, name="baselines"):
    """Optional work after the 18 stages: `baselines` (GPU accuracy, D-028), `cpu_bench` (CPU speed/RAM, D-030) or
    `sparsity` (activation-sparsity accuracy cost on dev, GPU, D-036)."""
    from reverify import baselines, sparsity
    from reverify.report import write_report
    if name in ("baselines", "sparsity") and not _cuda():
        raise SystemExit(f"[{name}] needs a GPU: Runtime -> Change runtime type -> T4/L4/A100 GPU, then run the cell again.")
    if name == "cpu_bench" and _cuda():
        print("[cpu_bench] tip: this comparison uses only the CPU. Every system runs in this same session, so it is "
              "fair on any runtime, but a CPU runtime saves your GPU compute units.", flush=True)
    if not (ROOT / "data" / "processed" / "redocred_dev.jsonl").exists():
        sh([PY, "-m", "reverify.data.download"])
        sh([PY, "-m", "reverify.data.build"])
    ctx.acquire(a.force_unlock)
    try:
        ctx.pull_ws()
        print(f"[hw] {hw_line()}", flush=True)
        CURRENT["stage"] = name
        ctx.live_files.add(stage_log())
        res = (baselines.run(ctx) if name == "baselines" else baselines.run_cpu(ctx) if name == "cpu_bench"
               else sparsity.run(ctx))
        print(f"[{name}] finished: {res}", flush=True)
    finally:
        CURRENT["stage"] = None
        log = ROOT / LOG_DIR / f"{name}.log"  # absent when nothing ran (e.g. cpu_bench waiting for stage 17)
        for push in (lambda: ctx.push_ws(write_report(ctx)), lambda: log.exists() and ctx.push_ws(log)):
            try:
                push()
            except Exception as e:  # noqa: BLE001 - a missing log or a failed upload must not hide the result
                print(f"[upload] {type(e).__name__}: {e}")
        ctx.release()


def check_environment():
    """Known-bad package combinations, caught before any stage starts (F-034)."""
    from importlib import metadata
    try:
        v = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        return
    major_minor = tuple(int(x) for x in v.split(".")[:2] if x.isdigit())
    if major_minor < (0, 16):
        raise SystemExit(f"torchao {v} is installed; peft refuses to create LoRA layers with torchao < 0.16 "
                         f"(F-034). This project does not use torchao: run  pip uninstall -y torchao  and start again.")


def check_workdir(profile_name: str, root: Path = ROOT) -> None:
    """One working folder serves one profile (D-035): BHIMM-0.6B and BHIMM-4B use the same file names for silver labels,
    top-k shards and runs, so files left by one must never be picked up by the other."""
    marker = root / "results" / ".profile"
    if marker.exists() and marker.read_text().strip() != profile_name:
        raise SystemExit(f"this folder already holds the {marker.read_text().strip()!r} run; {profile_name!r} needs a fresh "
                         "one. In Colab: Runtime -> Disconnect and delete runtime, then Run all (your state repo keeps "
                         "every result).")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(profile_name, encoding="utf-8")


def make_backend(a):
    if bool(a.state_repo) == bool(a.state_dir):
        raise SystemExit("give exactly one of --state-repo or --state-dir")
    return HubBackend(a.state_repo) if a.state_repo else LocalBackend(ROOT / a.state_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "worker", "baselines", "cpu_bench", "sparsity"])
    ap.add_argument("worker_name", nargs="?")
    ap.add_argument("--profile", default="configs/pipeline_colab_t4.yaml")
    ap.add_argument("--state-repo")
    ap.add_argument("--state-dir")
    ap.add_argument("--run-opus", action="store_true")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--model-repo")
    ap.add_argument("--space-repo")
    ap.add_argument("--github-url")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--force-unlock", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--stop-after")
    a = ap.parse_args()
    if a.publish and not a.model_repo:
        raise SystemExit("--publish needs --model-repo")
    if a.cmd in ("run", "baselines", "cpu_bench", "sparsity"):
        check_environment()
    ctx = Ctx(a.profile, make_backend(a), a)
    if a.cmd != "status":
        check_workdir(ctx.profile["profile"])
    if a.cmd == "status":
        for s in STAGES:
            e = ctx.status["stages"].get(s, {})
            print(f"{s:14s} {e.get('status', '-'):8s} {e.get('time', '')}  {json.dumps(e.get('info', {}))[:150]}")
        print("selected:", ctx.status.get("selected"))
    elif a.cmd == "worker":
        worker(a.worker_name, ctx)
    elif a.cmd in ("baselines", "cpu_bench", "sparsity"):  # optional, after the 18 stages
        run_baselines(ctx, a, a.cmd)
    else:
        ctx.acquire(a.force_unlock)
        run(ctx, a.only, a.stop_after)


if __name__ == "__main__":
    main()
