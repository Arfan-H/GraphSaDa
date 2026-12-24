"""Fixture bersama: satu korpus sintetis kecil yang sudah melalui merge + ekstraksi kamus."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def run(*args):
    """Jalankan skrip pipeline sebagai proses terpisah (seperti dipakai pengguna)."""
    res = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"Gagal: {' '.join(map(str, args))}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


@pytest.fixture(scope="session")
def syn_data(tmp_path_factory):
    import make_synthetic
    out = tmp_path_factory.mktemp("syn")
    make_synthetic.generate(out, lecturers=36, seed=11)
    run("merge_dedup.py", "--data", out)
    run("extract_llm.py", "run", "--data", out, "--provider", "kamus")
    run("extract_llm.py", "flatten", "--data", out, "--provider", "kamus")
    run("normalize_entities.py", "--data", out)
    return out
