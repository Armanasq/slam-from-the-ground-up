"""tools/benchmark.py on made-up systems with known answers, and docs/registry.csv. The pipelines on real recordings are
`python tools/benchmark.py --smoke`, which needs the data.

The bounds, fixed before the first run: an array of 100 MB kept shows as 100 +- 5 MB above a run without it (the meter's own
bound, tools/map_memory.py); a sleep of 50 ms has a median of 50 +- 2 ms; the ATE of the made-up estimate, a ripple of 1 cm
in z on an arc, equals the one worked out here from the two formulas to 1e-9 m, and evo's to 1e-6 m."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark as b                                                    # noqa: E402

from slamfoundry import compare                                          # noqa: E402


@pytest.fixture(scope="module")
def plants(tmp_path_factory):
    out = tmp_path_factory.mktemp("benchmark") / "plants.json"
    b.run([("plant", k) for k in b.PLANTS], out, keep=out.parent / "traj")
    return out, {r["sequence"]: r for r in json.loads(out.read_text())["runs"]}


def test_memory_and_time_of_a_run(plants):
    _, r = plants
    assert abs(r["memory"]["peak_mb"] - r["null"]["peak_mb"] - 100) <= 5
    assert abs(r["sleep"]["ms_per_frame_median"] - 50) <= 2


def test_a_crash_is_in_the_record(plants):
    _, r = plants
    assert set(r) == set(b.PLANTS)
    assert r["crash"]["status"] == "failed" and "planted crash" in r["crash"]["error"]
    assert [w["first"] for w in r["warn"]["warnings"]] == ["RuntimeWarning: planted warning"]


def test_errors_of_a_run(plants):
    out, r = plants
    z = 0.01 * np.sin(7 * 0.05 * np.arange(20))                          # the ripple; an alignment takes its mean up, and a little tilt
    assert r["null"]["coverage_percent"] == 100 and r["null"]["losses"]["count"] == 0
    assert r["null"]["ate_m"] <= np.sqrt(np.mean((z - z.mean()) ** 2)) + 1e-9
    assert str(out.parent) not in out.read_text() and str(Path.home()) not in out.read_text()


def test_ate_is_evos(plants):
    pytest.importorskip("evo")
    out, r = plants
    stem = out.parent / "traj" / "plant_null"
    assert abs(b.evo_ate(f"{stem}_ref.txt", f"{stem}_est.txt") - r["null"]["ate_m"]) <= 1e-6


def test_a_second_call_makes_only_what_is_missing(plants, capsys):
    out, first = plants
    b.run([("plant", k) for k in b.PLANTS], out)
    said = capsys.readouterr().out
    after = {r["sequence"]: r for r in json.loads(out.read_text())["runs"]}
    assert set(after) == set(first)
    if not b.version()["uncommitted"]:                                   # a changed library is measured again
        assert all(f"plant:{k} is there" in said for k in b.PLANTS if k != "crash") and "planted crash" in said


def test_a_time_under_load_is_marked(plants):
    _, r = plants
    for k in ("null", "memory", "sleep"):
        assert r[k]["times_usable"] == (r[k]["load_max"] <= 4)


def test_the_registry_names_every_recording_and_no_closed_one_is_run():
    rows = compare.read_registry(ROOT / "docs" / "registry.csv")
    names = {r["sequence"] for r in rows}
    run = {s for seqs in b.RUNS.values() for s in seqs}
    closed = {r["sequence"] for r in rows if r["note"].startswith("closed")}
    assert run <= names and not run & closed
    assert {"V1_02_medium", "V1_03_difficult", "tumvi_room4", "tumvi_room5", "tumvi_room6", "CSAIL"} <= closed
    assert b.use_of("V1_02_medium") == "held-out" and b.use_of("kitti_00") == b.use_of("never_heard_of") == "development"
    for pipeline, sequence in (("keyframe_slam", "V1_02_medium"), ("lio", "kitti_05")):
        with pytest.raises(ValueError, match="no run"):
            b.build(pipeline, sequence, 1)


@pytest.mark.parametrize("path", sorted(ROOT.glob("docs/benchmarks.json")))
def test_the_record_holds_no_folder_and_marks_busy_times(path):
    text = path.read_text()
    assert "/home/" not in text
    for r in json.loads(text)["runs"]:
        assert r["status"] != "ok" or r["times_usable"] == (r["load_max"] <= 4)
        assert r["use"] == b.use_of(r["sequence"])
