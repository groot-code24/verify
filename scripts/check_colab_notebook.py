"""Check that notebooks/RE_Verify_Colab.ipynb embeds exactly the current code, then run the test suite on the
embedded copy (what Colab actually runs).

    python scripts/check_colab_notebook.py
"""
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_colab_notebook as m  # noqa: E402


def main() -> int:
    nb = json.loads((m.ROOT / "notebooks" / "RE_Verify_Colab.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][3]["source"])
    nb_sha = re.search(r'== "([0-9a-f]{64})"', src).group(1)
    _, sha, _ = m.build_zip()
    print(f"notebook {nb_sha[:16]} | repo {sha[:16]} | {'IN SYNC' if nb_sha == sha else 'OUT OF DATE: run make_colab_notebook.py'}")
    if nb_sha != sha:
        return 1
    with tempfile.TemporaryDirectory() as d:
        zipfile.ZipFile(io.BytesIO(base64.b64decode(re.search(r'CODE_B64 = "([^"]+)"', src).group(1)))).extractall(d)
        env = {**os.environ, "PYTHONPATH": d}
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=d, env=env,
                           capture_output=True, text=True)
        print("embedded copy:", (r.stdout.strip().splitlines() or ["no output"])[-1])
        return r.returncode


if __name__ == "__main__":
    sys.exit(main())
