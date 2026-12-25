"""The code printed in the workshop is complete: rebuilt from the pages, in a folder without slamfoundry, it passes the reader's tests."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pages_hold_a_working_system(tmp_path, monkeypatch):
    # every chapter has a validate.py too, and importing one of those starts its whole run: ours must be the one that is found
    monkeypatch.syspath_prepend(str(ROOT / "workshop"))
    monkeypatch.delitem(sys.modules, "validate", raising=False)
    from validate import tangle
    monkeypatch.delitem(sys.modules, "validate")
    tangle(tmp_path)
    r = subprocess.run([sys.executable, "-W", "error", "-m", "pytest", "-q", "-W", "error", "-p", "no:cacheprovider", "-c", os.devnull,
                        "--rootdir", ".", "tests"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]


def test_pages_are_expanded_from_the_current_code(tmp_path):
    import shutil
    shutil.copytree(ROOT / "workshop", tmp_path / "workshop")
    subprocess.run([sys.executable, tmp_path / "workshop/expand.py"], check=True, capture_output=True)
    for p in (ROOT / "workshop").glob("*.qmd"):
        assert (tmp_path / "workshop" / p.name).read_text() == p.read_text(), f"run python workshop/expand.py ({p.name})"
