"""The browser runtime (site/bhimm-core.js) must give the same prompt, parsing and verifier decisions as the Python
runtime. Needs Node.js; skipped without it. Texts below are made up for this test (never from an evaluation set)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from reverify.engine import chatml
from reverify.format import parse_output, split_sentences, system_prompt, user_prompt
from reverify.verifier import verify

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")

TEXTS = [
    "Mira Patel founded Lumen Labs in 2015. Dr. Arun Rao is the chief executive officer of Lumen Labs Inc. today.",
    "J. K. Verma joined Orchid Systems.\nOrchid Systems is headquartered in Pune!  Is it? \"Yes,\" said the firm.",
    "Delta Brands acquired Orbis Foods. Delta Brands may also buy Sunfield Dairy. It was not sold in May 2020.",
    "Café Zürich partnered with Ålborg Ventures. Ålborg Ventures partnered with Café Zürich (2019). e.g. Nothing here.",
]
OUTPUTS = [
    '{"relations":[{"s":"Mira Patel","r":"FOUNDER_OF","o":"Lumen Labs","ev":[0]},'
    '{"s":"Arun Rao","r":"EXECUTIVE_OF","o":"Lumen Labs Inc.","ev":["1"]}]}',
    'noise {"relations":[{"s":"J. K. Verma","r":"EMPLOYEE_OF","o":"Orchid Systems","ev":[5]},'
    '{"s":"Orchid Systems","r":"HEADQUARTERED_IN","o":"Pune","ev":0},{"s":"it","r":"OWNS","o":"Pune","ev":[1]}]} tail',
    '{"relations":[{"s":"Delta Brands","r":"ACQUIRED","o":"Orbis Foods","ev":[0]},'
    '{"s":"Delta Brands","r":"ACQUIRED","o":"Sunfield Dairy","ev":[1]},{"s":"Delta Brands","r":"BOUGHT","o":"Orbis Foods"},'
    '{"s":"Orbis","r":"OWNS","o":"Orbis","ev":[0]},{"s":null,"r":"OWNS","o":"X"}]}',
    '{"relations":[{"s":"Café Zürich","r":"PARTNERED_WITH","o":"Ålborg Ventures","ev":[0]},'
    '{"s":"Ålborg Ventures","r":"PARTNERED_WITH","o":"Café Zürich","ev":[1]},{"s":"Ghost Co","r":"OWNS","o":"Café Zürich","ev":[0]',
]


def run_js(cases):
    script = """
import * as C from %s;
const cases = JSON.parse(process.argv.at(-1));
const out = cases.map(([text, raw, hedge]) => {
  const sents = C.splitSentences(text);
  const [rels, ok] = C.parseOutput(raw);
  const v = C.verify(rels, sents, {hedgeFilter: hedge});
  return {sents, prompt: C.chatml(sents), rels, ok, kept: v.kept, dropped: v.dropped.map(d => d[1])};
});
console.log(JSON.stringify({system: C.SYSTEM_PROMPT, out}));
""" % json.dumps((ROOT / "site" / "bhimm-core.js").as_uri())
    res = subprocess.run([NODE, "--input-type=module", "-e", script, json.dumps(cases)], capture_output=True,
                         text=True, encoding="utf-8", check=True)
    return json.loads(res.stdout)


@pytest.mark.skipif(NODE is None, reason="Node.js not installed")
def test_browser_runtime_matches_python_prompt_parser_and_verifier():
    cases = [[t, o, h] for t, o in zip(TEXTS, OUTPUTS) for h in (False, True)]
    js = run_js(cases)
    assert js["system"] == system_prompt(with_definitions=False)
    for (text, raw, hedge), got in zip(cases, js["out"]):
        sents = split_sentences(text)
        assert got["sents"] == sents
        assert got["prompt"] == chatml(system_prompt(with_definitions=False), user_prompt(sents), True)
        rels, ok = parse_output(raw)
        assert (got["rels"], got["ok"]) == (rels, ok)
        v = verify(rels, sents, hedge_filter=hedge)
        assert got["kept"] == v.kept
        assert got["dropped"] == [why for _, why in v.dropped]
