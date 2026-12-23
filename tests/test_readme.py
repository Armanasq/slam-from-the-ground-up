"""The README's example prints what the README says it prints."""
import re
import subprocess
import sys
from pathlib import Path


def test_readme_example():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code, shown = (re.search(rf"```{k}\n(.*?)```", text, re.S)[1] for k in ("python", "text"))
    out = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out == shown
