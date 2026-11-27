"""One test per bug in FAILURES.md (F-006 .. F-017). Each reproduces the original failure."""
import json

from reverify.data.build import UNLABELABLE_CUES
from reverify.eval.metrics import score_doc
from reverify.format import parse_output
from reverify.hardware import adapt
from reverify.verifier import verify


def _doc(sents, names, rels):
    return {"id": "d", "sents": sents,
            "entities": [{"id": f"e{i}", "names": n if isinstance(n, list) else [n], "mentions": []} for i, n in enumerate(names)],
            "relations": [{"subject_id": s, "relation": r, "object_id": o, "evidence": ev, "evidence_source": "gold",
                           "status": "explicit"} for s, r, o, ev in rels]}


def test_f006_grounding_is_token_bounded():
    r = verify([{"s": "Ma", "r": "OWNS", "o": "Beta Corp", "ev": [0]}], ["Marta owns Beta Corp."])
    assert r.kept == [] and r.dropped[0][1] == "entity_not_in_text"
    r = verify([{"s": "Marta", "r": "OWNS", "o": "Beta Corp", "ev": [0]}], ["Marta owns Beta Corp."])
    assert len(r.kept) == 1


def test_f007_month_may_is_not_a_hedge():
    r = verify([{"s": "Acme", "r": "ACQUIRED", "o": "Beta", "ev": [0]}], ["In May 2020, Acme acquired Beta."],
               hedge_filter=True)
    assert len(r.kept) == 1
    r = verify([{"s": "Acme", "r": "ACQUIRED", "o": "Beta", "ev": [0]}], ["Acme may acquire Beta."], hedge_filter=True)
    assert r.kept == []


def test_f008_malformed_fields_never_crash_scorer():
    doc = _doc(["A owns B."], ["A", "B"], [("e0", "OWNS", "e1", [0])])
    for raw in ['{"relations":[{"s":null,"r":"OWNS","o":"B","ev":[0]}]}', '{"relations":[{"s":"A","r":"OWNS","o":"B","ev":0}]}',
                '{"relations":[{"s":["A"],"r":"OWNS","o":"B"}]}', '{"relations":{"s":"A"}}', '{"relations":[{"s":"A","r":"OWNS","o":"B","ev":"0, 1"}]}']:
        rels, _ = parse_output(raw)
        for r in rels:
            assert isinstance(r["s"], str) and isinstance(r["o"], str) and all(isinstance(i, int) for i in r["ev"])
        score_doc(doc, rels)
    rels, _ = parse_output('{"relations":[{"s":"A","r":"OWNS","o":"B","ev":"0, 1"}]}')
    assert rels[0]["ev"] == [0, 1]


def test_f009_lenient_unique_entity_matching():
    doc = _doc(["Varenne Motors makes the Pelican electric scooter.", "Marlowe Bank and Marlowe Group differ."],
               ["Varenne Motors", "Pelican", "Marlowe Bank", "Marlowe Group"],
               [("e0", "MANUFACTURER_OF", "e1", [0])])
    pred = [{"s": "Varenne Motors", "r": "MANUFACTURER_OF", "o": "Pelican electric scooter", "ev": [0]}]
    assert score_doc(doc, pred)["counts"]["tp"] == 1
    assert score_doc(doc, pred, match="strict")["counts"]["tp"] == 0
    # ambiguous containment ("Marlowe" in two entities) and single-token fragments never match
    assert score_doc(doc, [{"s": "Marlowe", "r": "OWNS", "o": "Pelican", "ev": [1]}])["counts"]["fp_unresolved_entity"] == 1
    assert score_doc(doc, [{"s": "Motors", "r": "MANUFACTURER_OF", "o": "Pelican", "ev": [0]}])["counts"]["tp"] == 0


def test_f010_t4_profile_fits_memory():
    t = adapt({"cuda": True, "gpu_mem_gb": 14.7, "bf16": False}, 0.5, 1024)
    assert t["precision"] == "fp16" and t["load_dtype"] == "fp32"
    logits_gb = t["micro_batch"] * 1024 * 152_000 * 10 / 1e9
    assert logits_gb < 0.5 * 14.7 and t["micro_batch"] * t["grad_accum"] == 16


def test_f011_unlabelable_cue_filter():
    for s in ["It was acquired by Sony in 2004.", "The joint venture began in 1999.", "Investors include Acme."]:
        assert UNLABELABLE_CUES.search(s)
    assert not UNLABELABLE_CUES.search("Acme owns the stadium.")


def test_split_sentences_for_space_input():
    from reverify.format import split_sentences
    t = ("Before founding Brightwater Health, Lena Moritz was a nurse at St. Aldric's Hospital. Acme Inc. bought "
         "Beta in May. J. Smith is the CEO!\nA new line starts here")
    assert split_sentences(t) == ["Before founding Brightwater Health, Lena Moritz was a nurse at St. Aldric's Hospital.",
                                  "Acme Inc. bought Beta in May.", "J. Smith is the CEO!", "A new line starts here"]
    assert split_sentences("") == []


def test_f031_one_llama_cpp_pin_everywhere():
    """Notebook, Space and requirements use the same llama-cpp-python release; 0.3.19 Linux wheels need musl."""
    from pathlib import Path

    from reverify.export import LLAMA_CPP_COMMIT, LLAMA_CPP_PY_VERSION
    root = Path(__file__).resolve().parents[1]
    assert LLAMA_CPP_PY_VERSION != "0.3.19" and len(LLAMA_CPP_COMMIT) == 40
    for f in ("space/requirements.txt", "requirements.txt"):
        pins = [ln.split("#")[0] for ln in (root / f).read_text(encoding="utf-8").splitlines() if "llama" in ln.lower()]
        code = " ".join(pins)
        assert f"=={LLAMA_CPP_PY_VERSION}" in code and "0.3.19" not in code, f


def test_f032_data_files_are_written_with_lf(tmp_path, monkeypatch):
    """Windows text mode wrote CRLF, so data hashes computed on Windows never matched Linux (Colab)."""
    from reverify.data import build
    monkeypatch.setattr(build, "OUT", tmp_path)
    build.write([{"a": 1}, {"b": "x"}], "t")
    assert (tmp_path / "t.jsonl").read_bytes() == b'{"a": 1}\n{"b": "x"}\n'


def test_f034_old_torchao_is_refused_before_any_stage(monkeypatch):
    """Colab preinstalls torchao 0.10; peft 0.21 then fails inside get_peft_model. The pipeline must stop up front."""
    from importlib import metadata

    import pytest

    from reverify import pipeline
    real = metadata.version
    monkeypatch.setattr(metadata, "version", lambda n: "0.10.0" if n == "torchao" else real(n))
    with pytest.raises(SystemExit, match="pip uninstall -y torchao"):
        pipeline.check_environment()
    monkeypatch.setattr(metadata, "version", lambda n: "0.16.1" if n == "torchao" else real(n))
    pipeline.check_environment()


def test_f036_nothing_git_would_publish_contains_private_test_sentences():
    """A CPU rehearsal wrote raw outputs that echoed private challenge_v1 sentences, and .gitignore did not exclude
    them. Scan every file git would add (tracked + untracked-not-ignored) for any private sentence."""
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parents[1]
    private = root / "benchmark" / "challenge_v1.jsonl"
    if not private.exists():
        pytest.skip("private test set not present (public clone)")
    sents = {s.strip() for line in private.read_text(encoding="utf-8").splitlines() if line.strip()
             for s in json.loads(line)["sents"] if len(s.strip()) >= 30}
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    leaks = []
    for f in filter(None, out.splitlines()):
        p = root / f
        if f == "benchmark/challenge_v1.jsonl" or not p.is_file() or p.stat().st_size > 20_000_000:
            continue
        text = p.read_bytes().decode("utf-8", "ignore")
        hit = next((s for s in sents if s in text), None)
        if hit:
            leaks.append(f"{f}: {hit[:60]}")
    assert not leaks, "private test sentences in publishable files:\n" + "\n".join(leaks)


def _example_entity_names():
    """Entity names used in prompt material (ontology examples, one-shot) and in public demos (Space, model card)."""
    import re
    from pathlib import Path

    import yaml

    from reverify.format import ONE_SHOT
    root = Path(__file__).resolve().parents[1]
    rels = yaml.safe_load(open(root / "reverify/resources/ontology_v0.1.yaml", encoding="utf-8"))["relations"]
    ex = [s for r in rels.values() for k in ("positive", "negative") for s in (r.get(k) or [])]
    app = (root / "space/app.py").read_text(encoding="utf-8")
    ex += re.findall(r'"([^"]+)"', app.split("EXAMPLES = [", 1)[1].split("]\n", 1)[0])
    ex += re.findall(r'split_sentences\("([^"]+)"\)', (root / "scripts/publish_hf.py").read_text(encoding="utf-8"))
    ex.append(ONE_SHOT)
    stop = {"The", "He", "She", "It", "Its", "His", "Her", "Company", "Acme", "Beta", "A", "B", "Example", "Sentence",
            "Last", "Analysts", "In", "Format", "May", "Founding", "Former", "Jane", "Roe"}
    names = set()
    for s in ex:
        for m in re.findall(r"[A-Z][\w&-]*(?: [A-Z0-9][\w&-]*)*", s):
            if m.split()[0] not in stop and (not m.isupper() or m in ("IKEA", "MIT")):
                names.add(m)
    return names - {"CEO", "COO"}


def test_f036_examples_never_use_entities_from_evaluation_sets():
    """Prompt examples are shown to the models (the Opus prompt includes the ontology examples) and demo text is
    public. ch-074's sentences were ontology examples, and the Space demo used three private test sentences."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    names = _example_entity_names()
    assert len(names) > 20  # the extraction works
    sets = {"challenge_dev_v1": root / "benchmark/challenge_dev_v1.jsonl", "challenge_v1": root / "benchmark/challenge_v1.jsonl",
            "redocred_dev": root / "data/processed/redocred_dev.jsonl", "redocred_test": root / "data/processed/redocred_test.jsonl"}
    hits = []
    for name, p in sets.items():
        if not p.exists():
            continue
        text = "\n".join(s for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
                         for s in json.loads(line)["sents"])
        hits += [f"{n} in {name}" for n in names if re.search(r"(?<![\w])" + re.escape(n) + r"(?![\w])", text)]
    assert not hits, hits


def test_d026_exposed_items_are_excluded_for_every_system():
    from pathlib import Path

    import pytest

    from reverify.inference.llamacpp_runner import load_eval_docs
    root = Path(__file__).resolve().parents[1]
    ids = [ln.strip() for ln in (root / "benchmark/challenge_v1.excluded_ids.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip() and not ln.startswith("#")]
    assert len(ids) == len(set(ids)) == 24 and all(i.startswith("ch-") for i in ids)
    if not (root / "benchmark/challenge_v1.jsonl").exists():
        pytest.skip("private test set not present")
    docs = load_eval_docs("challenge_v1", None)
    assert len(docs) == 76 and not {d["id"] for d in docs} & set(ids)
