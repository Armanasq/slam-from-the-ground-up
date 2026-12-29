"""tools/native_speed.py --check, the check that a kernel has not become slower: its two promises, on three of its cases, with the
ratios stored here first, so that they hold on any machine. A planted slowdown of 1.3 times in every call into a kernel is reported for
each case, and 20 repeats without one report nothing. The bars are those of the tool, fixed before its first run."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from slamfoundry import _native

TOOL = Path(__file__).resolve().parents[1] / "tools" / "native_speed.py"
CASES = "ba jacobians", "features hamming", "maps beams"

pytestmark = pytest.mark.skipif(any(_native.load(m) is None for m in ("ba", "features", "maps")), reason="the kernels are not built or are switched off")


def check(stored, *args):
    """The tool in its own process: it asks for one thread before NumPy is imported."""
    return subprocess.run([sys.executable, str(TOOL), "--check", "--file", str(stored), "--only", *CASES, *args], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(TOOL.parents[1])})


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    path = tmp_path_factory.mktemp("speed") / "ratios.json"
    p = check(path, "--store")
    assert p.returncode == 0, p.stderr
    return path


def test_a_planted_slowdown_is_found(stored):
    p = check(stored, "--plant", "1.3")
    assert p.returncode == 1, p.stdout + p.stderr
    said = {line[:22].strip(): line for line in p.stdout.splitlines()}
    assert all("SLOWER" in said[c] for c in CASES), p.stdout


def test_quiet_in_20_repeats(stored):
    p = check(stored, "--repeats", "20")
    assert p.returncode == 0 and "0 of 60 measurements slower" in p.stdout, p.stdout + p.stderr
