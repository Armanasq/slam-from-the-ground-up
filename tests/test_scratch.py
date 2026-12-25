"""Every chapter's "Write it yourself" section shows its whole scratch.py, and that file runs alone, without slamfoundry."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pages_and_files_agree_and_run():
    r = subprocess.run([sys.executable, ROOT / "tools/scratch.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
