"""tools/where_time_goes.py --per-frame, on a meter and a record made by hand: each stage holds its own time and bytes without those of
the stages it calls, and the three ideals take out of a frame exactly the stages that they are about. The real clocks and the real counter
of bytes are held to planted stages by `--per-frame DIR --smoke`."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


@pytest.fixture(scope="module")
def tool():
    before = dict(os.environ)                                           # the tool asks for one thread when it is imported
    try:
        import where_time_goes
    finally:
        os.environ.clear()
        os.environ.update(before)
    return where_time_goes


def test_a_stage_holds_what_is_its_own(tool):
    now = np.zeros(2)                                                   # seconds of CPU and bytes, moved by hand

    def spend(cpu, size):
        now[:] += cpu, size
    s = SimpleNamespace(leaf=lambda: spend(1, 10))
    s.outer = lambda: (spend(2, 20), s.leaf(), s.leaf())
    s.shut = lambda: (spend(4, 40), s.leaf())
    clock = tool.Clock(lambda: now.copy())
    clock.opaque = {"not split"}
    for name, part in (("leaf", "leaf"), ("outer", "outer"), ("shut", "not split")):
        clock.wrap(s, name, part)
    s.outer()
    before = dict(clock.more)
    s.outer()
    s.shut()
    assert clock.more["leaf"].tolist() == [4, 40] and clock.more["outer"].tolist() == [4, 40]
    assert clock.more["not split"].tolist() == [5, 50] and clock.calls == {"leaf": 4, "outer": 2, "not split": 1}
    assert before["outer"].tolist() == [2, 20]                          # what was read after a frame stays as it was


def test_what_the_ideals_leave(tool, tmp_path):
    stages = ["tracker", "window solve", "rest"]
    cpu = np.array([[10, 0, 5, 15], [10, 60, 5, 75], [10, 0, 5, 15]]) * 1e-3     # the last column is the frame
    facts = dict(pipeline="stereo_inertial", sequence="made_up", cuda=False, period_s=0.05, ate_m=0.0, lost=0, peak_mb=1.0, base_mb=1.0,
                 load=[0, 0, 0], cpus=[0], solver_iterations={})
    np.savez(tmp_path / "a.npz", stages=stages, wall=cpu, cpu=cpu, size=cpu * 0, facts=json.dumps(facts))
    rows = {line.split(" | ")[0].strip("| "): line.split(" | ")[1:] for line in tool.answers(tmp_path).splitlines() if line.startswith("| ")}
    # one thread: the second frame takes 75 ms of a period of 50, and the third waits 25 ms for it, so 40 ms after its arrival
    assert rows["one thread, today"][2] == "1" and rows["one thread, today"][4].startswith("74 / 75")
    assert rows["ideal incremental solver"][0] == " / ".join(["15.0"] * 4) and rows["ideal incremental solver"][2] == "0"
    assert rows["ideal second thread (tracking's part)"][0] == " / ".join(["15.0"] * 4)     # the window solve is the back end's
    assert rows["ideal GPU-resident pipeline"][0] == " / ".join(["5.0"] * 4)                # tracker and window solve go, the rest stays
    assert "without the window solve 0" in tool.answers(tmp_path)
