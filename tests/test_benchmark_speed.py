"""tools/native_speed.py --check, the check that a kernel has not become slower. A kernel made twice as slow
is reported, on three cases, with the ratios stored here first, so that it holds on any machine; 1.3 times, the size the check is made for, is
too near the noise of a busy one for a test (docs/native-kernels.md has the count). The rule that keeps a machine with
other work from raising an alarm is tested with made-up readings. That the check stays quiet is many minutes of timing and no test for a
shared machine: python tools/native_speed.py --check --repeats 20."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from slamfoundry import _native

TOOL = Path(__file__).resolve().parents[1] / "tools" / "native_speed.py"
sys.path.insert(0, str(TOOL.parent))
import native_speed  # noqa: E402

CASES = "ba jacobians", "features hamming", "maps beams"


def test_a_case_is_slower_only_if_over_all_three_readings():
    readings = {"quiet": [1.0], "one high": [1.3, 1.0], "two high": [1.3, 1.3, 1.1], "slower": [1.3, 1.2, 1.4]}
    left, clock, read_at = {n: list(r) for n, r in readings.items()}, [0.0], []

    def read(name):
        read_at.append((name, clock[0]))
        clock[0] += 1.0
        return left[name].pop(0)

    def sleep(seconds):
        clock[0] += seconds
    got, slower = native_speed.judge(readings, read, sleep=sleep, now=lambda: clock[0])
    assert slower == ["slower"] and got == readings
    assert [n for n, _ in read_at] == ["quiet", "one high", "two high", "slower", "one high", "two high", "slower", "two high", "slower"]
    for name in readings:                                              # later moments: APART after the reading before, which took 1 s
        at = [t for n, t in read_at if n == name]
        assert all(b - a >= 1.0 + native_speed.APART for a, b in zip(at, at[1:])), name


@pytest.mark.skipif(any(_native.load(m) is None for m in ("ba", "features", "maps")), reason="the kernels are not built or are switched off")
def test_a_planted_slowdown_is_found(tmp_path):
    def check(*args):                                                  # in its own process: it asks for one thread before NumPy is imported
        return subprocess.run([sys.executable, str(TOOL), "--check", "--file", str(tmp_path / "ratios.json"), "--only", *CASES, *args],
                              capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TOOL.parents[1])})
    p = check("--store")
    assert p.returncode == 0, p.stderr
    p = check("--plant", "2")
    assert p.returncode == 1, p.stdout + p.stderr
    said = {line[:22].strip(): line for line in p.stdout.splitlines()}
    assert all("SLOWER" in said[c] for c in CASES), p.stdout
