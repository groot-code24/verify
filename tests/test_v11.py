"""BHIMM-0.6B v1.1 (D-037): self-distilled general data filters, chat examples in the trainer, check item sets."""
import json

from reverify.distill import selfgen
from reverify.eval import general


def row(source="gsm8k", think=True, gold="18"):
    return {"id": "x", "source": source, "think": think, "prompt": "p", "gold": gold}


def gen(text, finished=True):
    return {"text": text, "finished": finished, "tokens": 10}


def test_check_keeps_correct_thinking_answer():
    assert selfgen.check(row(), gen("<think>\n16 + 2 = 18\n</think>\n\nThe answer is \\boxed{18}.")) is None


def test_check_rejects_wrong_unfinished_and_bad_format():
    assert selfgen.check(row(), gen("<think>\nx\n</think>\n\n\\boxed{17}")) == "wrong"
    assert selfgen.check(row(), gen("<think>\nstill thinking", finished=False)) == "unfinished"
    assert selfgen.check(row(), gen("no think block \\boxed{18}")) == "think_format"
    assert selfgen.check(row("alpaca", think=False, gold=None), gen("<think>\n\n</think>\n\nHi")) == "think_format"
    assert selfgen.check(row("alpaca", think=False, gold=None), gen(" ")) == "empty"


def test_check_rejects_looping_output():
    loop = "विश्वास " * 300
    assert selfgen.degenerate(loop)
    assert selfgen.check(row("alpaca", think=False, gold=None), gen(loop)) == "degenerate"
    lines = "\n".join(["- Drink a glass of water every morning."] * 5)
    assert selfgen.degenerate(lines)
    assert not selfgen.degenerate("A normal answer.\nWith two different lines of text in it.")


def test_build_example_chat_masks_prompt_and_keeps_think_tags():
    from transformers import AutoTokenizer

    from reverify.train.sft import build_example
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception:  # offline CI without the tokenizer cached
        import pytest
        pytest.skip("Qwen3 tokenizer not available")
    resp = "<think>\n2+2=4\n</think>\n\n\\boxed{4}"
    e = build_example(tok, {"kind": "chat", "prompt": "What is 2+2?", "think": True, "response": resp}, 512)
    target = [t for t in e["labels"] if t != -100]
    assert tok.decode(target) == resp + tok.eos_token
    prompt = tok.decode(e["input_ids"][:len(e["input_ids"]) - len(target)])
    assert prompt.endswith("<|im_start|>assistant\n") and "<think>" not in prompt
    off = build_example(tok, {"kind": "chat", "prompt": "Hi", "think": False, "response": "Hello!"}, 512)
    assert tok.decode(off["input_ids"]).endswith("<think>\n\n</think>\n\nHello!" + tok.eos_token)
    assert build_example(tok, {"kind": "chat", "prompt": "Hi", "think": False, "response": "x " * 600}, 256) is None


def test_check_items_disjoint_from_step1_and_deterministic():
    step1 = set(general._indices(1319, 50, "gsm8k", False))
    a = general._indices(1319, 200, "gsm8k", True)
    assert len(a) == 200 and not step1 & set(a)
    assert a == general._indices(1319, 200, "gsm8k", True)
    import random
    assert general._indices(1172, 150, "arc", False) == random.Random(0).sample(range(1172), 150)


def test_build_splits_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(selfgen, "RAW", tmp_path / "raw")
    monkeypatch.setattr(selfgen, "OUT", tmp_path)
    (tmp_path / "raw").mkdir()
    good = "<think>\nok\n</think>\n\n\\boxed{18}"
    recs = {"gsm8k": [{**row(), "id": f"g{i}", **gen(good if i % 2 else "<think>\nx\n</think>\n\\boxed{1}")}
                      for i in range(40)],
            "alpaca": [{**row("alpaca", think=False, gold=None), "id": f"a{i}", **gen(f"Answer {i}.")}
                       for i in range(20)]}
    for s, rs in recs.items():
        (tmp_path / "raw" / f"raw_{s}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rs + rs[:3]) + '{"torn', encoding="utf-8")  # duplicates + torn line
    st = selfgen.build()
    assert st["gsm8k"] == {"kept": 20, "wrong": 20} and st["alpaca"] == {"kept": 20}
    train = [json.loads(l) for l in (tmp_path / "general_selfgen_train.jsonl").read_text(encoding="utf-8").splitlines()]
    dev = [json.loads(l) for l in (tmp_path / "general_selfgen_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train) + len(dev) == 40 and len(dev) == 2
    assert all(r["kind"] == "chat" for r in train + dev)
    assert not {r["id"] for r in train} & {r["id"] for r in dev}


def _release(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("release_v11", Path(__file__).parents[1] / "scripts" / "release_v11.py")
    rel = importlib.util.module_from_spec(spec)
    sys.modules["release_v11"] = rel
    spec.loader.exec_module(rel)
    monkeypatch.setattr(rel, "REL", tmp_path / "rel")
    monkeypatch.setattr(rel, "STAGE", tmp_path / "rel" / "upload")
    monkeypatch.setattr(rel, "CHECK", tmp_path / "check")
    return rel


def test_release_card_and_staging(tmp_path, monkeypatch):
    import pytest
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    rel = _release(tmp_path, monkeypatch)
    merged = rel.REL / "merged"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text(json.dumps({"num_hidden_layers": 28, "num_attention_heads": 16,
        "num_key_value_heads": 8, "hidden_size": 1024, "vocab_size": 151936, "max_position_embeddings": 40960,
        "tie_word_embeddings": True}))
    save_file({"model.embed_tokens.weight": torch.zeros(10, 4), "model.layers.0.w": torch.zeros(5, 2)},
              str(merged / "model.safetensors"))
    (rel.REL / "adapter").mkdir()
    (rel.REL / "adapter" / "adapter_config.json").write_text("{}")
    for q in rel.QUANTS:
        (rel.REL / f"reverify-{q}.gguf").write_bytes(b"x" * 1000)
    rel.CHECK.mkdir()
    (rel.CHECK / "verdict.json").write_text(json.dumps({
        "final": "PASS: v1.1 can replace BHIMM-0.6B",
        "acc": {"base/gsm8k": [0.68, 200], "d1/gsm8k": [0.38, 200], "v11/gsm8k": [0.66, 200],
                "base/arc": [0.43, 200], "d1/arc": [0.40, 200], "v11/arc": [0.42, 200]},
        "re": {"d1": {"redocred_dev": 0.5, "challenge_dev_v1": 0.6, "synthetic_dev": 0.9},
               "v11": {"redocred_dev": 0.51, "challenge_dev_v1": 0.6, "synthetic_dev": 0.9}}}))
    fake = {"B_verifier": {"micro_f1": 0.7}, "efficiency": {"mean_latency_s": 3.2}}
    monkeypatch.setattr(rel, "_run", lambda rid: fake)
    rel.stage("someone/BHIMM-0.6B", "https://github.com/x/y", None)
    files = {p.relative_to(rel.STAGE).as_posix() for p in rel.STAGE.rglob("*") if p.is_file()}
    assert {"README.md", "LICENSE", "config.json", "model.safetensors", "BHIMM-0.6B-Q4_K_M.gguf",
            "BHIMM-0.6B-Q8_0.gguf", "adapter/adapter_config.json", "eval/verdict.json"} <= files
    card = (rel.STAGE / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: apache-2.0") and "base_model: Qwen/Qwen3-0.6B" in card
    for section in ("## Highlights", "## Model overview", "## Quickstart", "## Best practices", "## Evaluation",
                    "## Training", "## Limitations", "## License", "## Citation"):
        assert section in card
    assert "| 68.0 | 38.0 | **66.0** |" in card and "| 28 |" in card and "16 for queries, 8 for keys/values" in card
    assert "ollama run hf.co/someone/BHIMM-0.6B:Q4_K_M" in card
    assert "challenge_v1.jsonl" not in card


def test_release_refuses_progress_repo_and_failed_check(tmp_path, monkeypatch):
    import pytest
    rel = _release(tmp_path, monkeypatch)

    class Api:
        def list_repo_files(self, repo):
            return ["README.md", "ws/data/processed/silver_train.jsonl", "private/challenge_v1.jsonl"]
    with pytest.raises(SystemExit, match="PROGRESS files"):
        rel.safe_target(Api(), "u/BHIMM-0.6B", "u/re-verify-state")
    with pytest.raises(SystemExit, match="progress repo"):
        rel.safe_target(Api(), "u/re-verify-state", "u/re-verify-state")
    with pytest.raises(SystemExit, match="did not PASS"):
        rel.publish("u/BHIMM-0.6B", "u/re-verify-state", private=False, force=False)


class _Hub:
    """In-memory stand-in for HfApi: repos are {name: {"private": bool, "files": {path: bytes}, "commits": [title]}};
    `alias` maps old names to current ones like Hugging Face does after a rename."""

    def __init__(self, repos, alias=None, fail_upload=False):
        self.repos, self.alias, self.fail_upload = repos, alias or {}, fail_upload

    def _get(self, repo):
        repo = self.alias.get(repo, repo)
        if repo not in self.repos:
            raise KeyError(repo)
        return repo, self.repos[repo]

    def model_info(self, repo, files_metadata=False):
        from types import SimpleNamespace as NS
        name, r = self._get(repo)
        return NS(id=name, private=r["private"],
                  siblings=[NS(rfilename=f, size=len(b)) for f, b in r["files"].items()])

    def list_repo_files(self, repo):
        return list(self._get(repo)[1]["files"])

    def list_repo_commits(self, repo):
        from types import SimpleNamespace as NS
        return [NS(title=t) for t in self._get(repo)[1]["commits"]]

    def create_repo(self, repo, repo_type="model", private=False, exist_ok=False):
        self.repos.setdefault(repo, {"private": private, "files": {}, "commits": ["init"]})

    def update_repo_settings(self, repo, private):
        self._get(repo)[1]["private"] = private

    def upload_folder(self, folder_path, repo_id, allow_patterns=None, commit_message="", delete_patterns=None):
        from pathlib import Path
        r = self._get(repo_id)[1]
        files = sorted(p for p in Path(folder_path).rglob("*") if p.is_file())
        if self.fail_upload:
            files = files[:1]
        for f in files:
            rel = f.relative_to(folder_path).as_posix()
            if allow_patterns is None or rel in allow_patterns:
                r["files"][rel] = f.read_bytes()
        r["commits"].append(commit_message)

    def create_commit(self, repo, operations, commit_message):
        r = self._get(repo)[1]
        for op in operations:
            r["files"].pop(op.path_in_repo)
        r["commits"].append(commit_message)

    def super_squash_history(self, repo, commit_message):
        self._get(repo)[1]["commits"] = [commit_message]


def _hub_with_progress_in_model_repo():
    files = {"README.md": b"progress", "ws/data/processed/silver_train.jsonl": b"{}\n" * 3,
             "private/challenge_v1.jsonl": b"secret", "EXP-D1-qwen3-06b-seqkd/best_adapter/adapter_model.safetensors": b"w" * 9}
    return _Hub({"u/BHIMM-0.6B": {"private": False, "files": files, "commits": ["a", "b"]}},
                alias={"u/re-verify-state": "u/BHIMM-0.6B"})


def _fake_download(hub):
    def snapshot_download(repo, allow_patterns, local_dir):
        from pathlib import Path
        for f in allow_patterns:
            p = Path(local_dir) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(hub._get(repo)[1]["files"][f])
        return local_dir
    return snapshot_download


def test_publish_moves_progress_out_of_model_repo(tmp_path, monkeypatch):
    import huggingface_hub
    rel = _release(tmp_path, monkeypatch)
    hub = _hub_with_progress_in_model_repo()
    before = dict(hub.repos["u/BHIMM-0.6B"]["files"])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_download(hub))
    monkeypatch.setattr(rel, "passed", lambda: True)
    rel.STAGE.mkdir(parents=True)
    (rel.STAGE / "README.md").write_text("card")
    (rel.STAGE / "BHIMM-0.6B-Q4_K_M.gguf").write_bytes(b"g")
    # the notebook passes the model repo itself (or the old name re-verify-state) as the progress repo
    rel.publish("u/BHIMM-0.6B", "u/re-verify-state", private=False, force=False)
    prog, model = hub.repos["u/bhimm-0.6b-progress"], hub.repos["u/BHIMM-0.6B"]
    assert prog["private"] and all(prog["files"][f] == b for f, b in before.items())
    assert set(model["files"]) == {"README.md", "BHIMM-0.6B-Q4_K_M.gguf"} and model["files"]["README.md"] == b"card"
    assert not model["private"] and rel.MOVE_MSG not in model["commits"] and "a" not in model["commits"]


def test_move_keeps_everything_if_copy_fails(tmp_path, monkeypatch):
    import huggingface_hub
    import pytest
    rel = _release(tmp_path, monkeypatch)
    hub = _hub_with_progress_in_model_repo()
    hub.fail_upload = True
    before = dict(hub.repos["u/BHIMM-0.6B"]["files"])
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_download(hub))
    with pytest.raises(SystemExit, match="copy incomplete"):
        rel.move_progress(hub, "u/BHIMM-0.6B", "u/bhimm-0.6b-progress", tmp_path / "mv")
    assert hub.repos["u/BHIMM-0.6B"]["files"] == before  # nothing deleted
    hub.fail_upload = False  # run again: finishes the copy, then empties the model repo
    rel.move_progress(hub, "u/BHIMM-0.6B", "u/bhimm-0.6b-progress", tmp_path / "mv")
    assert hub.repos["u/BHIMM-0.6B"]["files"] == {} and hub.repos["u/BHIMM-0.6B"]["commits"] == ["BHIMM-0.6B"]
    assert hub.repos["u/bhimm-0.6b-progress"]["files"] == before


def test_candidates_keep_v11_names_and_v12_changes_only_the_mix():
    import importlib.util

    import yaml
    from pathlib import Path
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("candidate_t", root / "scripts" / "candidate.py")
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
    # v1.1's result files keep their original names, so its recorded verdict stays readable
    assert cand.verdict_name("v11") == "verdict.json" and cand.gguf_prefix("v11") == "V11GGUF"
    assert cand.release_dir(root, "v11") == root / "exports" / "v11_release"
    assert cand.verdict_name("v12") == "verdict_v12.json"
    v11 = yaml.safe_load((root / cand.CANDIDATES["v11"]["config"]).read_text())
    v12 = yaml.safe_load((root / cand.CANDIDATES["v12"]["config"]).read_text())
    assert v12["data"]["train"]["general_selfgen_train"] == 1000
    assert v12["experiment_id"] == cand.CANDIDATES["v12"]["exp"]
    assert v12["output_dir"] == cand.CANDIDATES["v12"]["ckpt"]
    allowed = {"experiment_id", "data_version", "data", "output_dir"}
    assert {k for k in v11.keys() | v12.keys() if v11.get(k) != v12.get(k)} <= allowed
    assert v11["data"]["eval"] == v12["data"]["eval"]
    assert {k: v for k, v in v11["data"]["train"].items() if k != "general_selfgen_train"} == \
        {k: v for k, v in v12["data"]["train"].items() if k != "general_selfgen_train"}
