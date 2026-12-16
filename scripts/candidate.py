"""Which BHIMM-0.6B update the check / release scripts work on: set BHIMM_CANDIDATE (default v11).

Every candidate is compared with the same Qwen3-0.6B ("base") and BHIMM-0.6B v1.0 ("d1") results, under the same
pass rules (DECISIONS.md D-037); only the candidate's own files differ, so earlier candidates' results stay as they are.
"""
from __future__ import annotations

import os
from pathlib import Path

CANDIDATES = {
    # v1.1: EXP-D1 recipe + all ~2,500 self-generated general answers. Checked 2026-12-15: FAIL (RE dev -5 points).
    "v11": {"version": "1.1", "exp": "EXP-V11-qwen3-06b-mix", "config": "configs/train_bhimm_v11_mix.yaml",
            "ckpt": "checkpoints/v11_mix", "decision": "D-037"},
    # v1.2: the same, with 1,000 general answers so relation extraction keeps more weight (D-038).
    "v12": {"version": "1.2", "exp": "EXP-V12-qwen3-06b-mix1k", "config": "configs/train_bhimm_v12_mix.yaml",
            "ckpt": "checkpoints/v12_mix", "decision": "D-038"},
}

KEY = os.environ.get("BHIMM_CANDIDATE", "v11")
if KEY not in CANDIDATES:
    raise SystemExit(f"BHIMM_CANDIDATE={KEY!r}: choose one of {', '.join(CANDIDATES)}")
C = CANDIDATES[KEY]
VERSION = C["version"]


def verdict_name(key: str = KEY) -> str:
    return "verdict.json" if key == "v11" else f"verdict_{key}.json"  # v1.1 keeps its original file name


def gguf_prefix(key: str = KEY) -> str:
    return f"{key.upper()}GGUF"


def release_dir(root: Path, key: str = KEY) -> Path:
    return root / "exports" / f"{key}_release"
