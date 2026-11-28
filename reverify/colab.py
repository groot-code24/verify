"""Make notebook cells 6-8 work after Colab's "Restart session" (FAILURES.md F-035).

A restart clears every Python variable (cell 1's settings, the secrets copied into os.environ) but keeps the files on
disk. Cell 1 saves its settings to SETTINGS; cells 6-8 call restore(globals()) first.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SETTINGS = Path("/content/re_verify_settings.json")
WORK = Path("/content/re-verify")
KEYS = ["HF_USER", "STATE_REPO", "RUN_OPUS", "PUBLISH", "MODEL_REPO", "SPACE_REPO", "GITHUB_URL", "PUBLISH_PRIVATE",
        "FORCE_UNLOCK", "STOP_AFTER", "RUN_BASELINES", "RUN_CPU_BENCH", "BHIMM_SIZE", "PROFILE", "RUN_SPARSITY"]


def save(g: dict, path: Path = SETTINGS) -> None:
    path.write_text(json.dumps({k: g[k] for k in KEYS}, indent=1), encoding="utf-8", newline="\n")


def _secret(name: str) -> str | None:
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:  # noqa: BLE001 - secret missing / no notebook access / not on Colab
        return None


def restore(g: dict, path: Path = SETTINGS, work: Path = WORK) -> list[str]:
    """Fill in missing settings, secrets and working directory. Returns what had to be restored."""
    restored = []
    missing = [k for k in KEYS if k not in g]
    if missing:
        if not path.exists():
            raise SystemExit("Settings not found: run the notebook from the top (Runtime -> Run all).")
        saved = json.loads(path.read_text(encoding="utf-8"))
        g.update({k: saved[k] for k in missing if k in saved})
        restored.append("settings")
    if not (work / "reverify").is_dir():
        raise SystemExit("The code is not unpacked in this runtime (new or reset machine): Runtime -> Run all.")
    os.chdir(work)
    if not os.environ.get("HF_TOKEN"):
        tok = _secret("HF_TOKEN")
        if not tok:
            raise SystemExit("Secret HF_TOKEN missing: add it in the key-icon Secrets panel with 'Notebook access' on.")
        os.environ["HF_TOKEN"] = tok
        restored.append("HF_TOKEN")
    if g.get("RUN_OPUS") and not os.environ.get("ANTHROPIC_API_KEY"):
        key = _secret("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
            restored.append("ANTHROPIC_API_KEY")
    for k, v in (("CUDA_VISIBLE_DEVICES", "0"), ("TOKENIZERS_PARALLELISM", "false")):
        os.environ.setdefault(k, v)
    if restored:
        print("Python session had been restarted; restored:", ", ".join(restored))
    return restored
