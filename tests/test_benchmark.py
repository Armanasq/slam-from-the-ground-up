"""tools/benchmark.py on made-up systems with known answers, and docs/registry.csv. The pipelines on real recordings are
`python tools/benchmark.py --smoke`, which needs the data.

The bounds, fixed before the first run: an array of 100 MB kept shows as 100 +- 5 MB above a run without it (the meter's own
bound, tools/map_memory.py); a sleep of 50 ms has a median of 50 +- 2 ms; the ATE of the made-up estimate, a ripple of 1 cm
in z on an arc, equals the one worked out here from the two formulas to 1e-9 m, and evo's to 1e-6 m."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark as b                                                    # noqa: E402

from slamfoundry import compare                                          # noqa: E402
from slamfoundry.core.types import Trajectory                            # noqa: E402
from slamfoundry.io import tum                                           # noqa: E402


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
        assert all(f"plant:{k} draw 0 is there" in said for k in b.PLANTS if k != "crash") and "planted crash" in said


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


def test_a_draw_is_a_change_of_one_grey_level():
    image = np.random.default_rng(1).integers(0, 256, (120, 160)).astype(np.uint8)
    one = b.noisy([image], 1, 7)[0]
    assert b.noisy([image], 0, 7)[0] is image
    assert np.array_equal(one, b.noisy([image], 1, 7)[0]) and not np.array_equal(one, b.noisy([image], 2, 7)[0])
    d = one.astype(int) - image
    assert np.abs(d).max() == 1 and 0.62 <= (d != 0).mean() <= 0.71


def test_the_median_and_range_of_draws():
    run = dict(pipeline="keyframe_slam", sequence="s", frames_asked=0, status="ok", use="development", times_usable=False,
               ms_per_frame_median=9.0, frames=10, frames_lost=0, peak_mb=1.0, rpe_m=0.0, causal_rpe_m=0.0, kitti_percent=None,
               causal_kitti_percent=None)
    runs = [dict(run, ate_m=a, causal_ate_m=2 * a) for a in (3.0, 1.0, 2.0)]
    runs.append(dict(pipeline="keyframe_slam", sequence="s", frames_asked=0, status="failed", use="development"))
    e, = b.summary(runs)
    assert (e["draws"], e["ok"]) == (4, 3)
    assert e["corrected_ate_m"] == [2.0, 1.0, 3.0] and e["causal_ate_m"] == [4.0, 2.0, 6.0]
    assert e["ms_per_frame_median"] is None                              # no run was made at a load that allows a time
    lio, = b.summary([dict(run, pipeline="lio", ate_m=1.0)])
    assert lio["causal_ate_m"] == [1.0] * 3 and lio["corrected_ate_m"] is None


def test_the_page_is_made_from_the_record():
    import benchmark_page
    record = json.loads((ROOT / "docs" / "benchmarks.json").read_text())
    page = benchmark_page.page(record)
    assert (ROOT / "docs" / "benchmarks.md").read_text() == page
    assert "| verdict, on this recording |" in page and "| verdict |" not in page      # each row there is one sequence


def test_two_systems_are_scored_on_the_frames_both_have():
    import compare_others as other
    images = np.arange(10, dtype=np.int64) * 50_000_000
    poses = np.tile(np.eye(4), (10, 1, 1))
    poses[:, 0, 3] = np.arange(10)
    ours = Trajectory(images[1:], poses[1:])                             # starts a frame late
    theirs = Trajectory(np.delete(images, 4) + 300, np.delete(poses, 4, 0))   # lost a frame, stamps printed to 0.3 us
    stopped = Trajectory(images[:3], poses[:3])                          # gave up: fails, and takes no frame from the others
    (a, c, s), n, share = other.common_frames([ours, theirs, stopped], images)
    assert n == 8 and s is None and share == [0.9, 0.9, 0.3]
    assert np.array_equal(a.stamps, c.stamps) and np.array_equal(a.T[:, 0, 3], [1, 2, 3, 5, 6, 7, 8, 9])
    assert np.array_equal(a.T, c.T)                                      # each stamp has the pose that came with it


def test_a_verdict_row_says_whose_errors_are_larger():
    import compare_others as other
    v = compare.judge({"s": [2.0, 2.1, 2.2, 2.3, 2.4]}, {"s": [1.0, 1.1, 1.2, 1.3, np.inf]}, ("ours", "theirs"))
    row = other.verdict_row("s", "ATE, cm", 7, 9, v, ([1.0, 0.5], [0.25]))
    assert row[2:6] == ["7 of 9", "2.2 (2.0 to 2.4)", "1.1 (1.0 to 1.3), 1 failed", "50.0 % / 25.0 %"]
    assert row[6] == {"A": "ours better", "B": "**ours worse**", "cannot tell": "cannot tell"}[v.answer]
    flipped = compare.judge({"s": [1.0, 1.1, 1.2, 1.3, 1.4]}, {"s": [2.0, 2.1, 2.2, 2.3, 2.4]})
    assert other.verdict_row("s", "ATE, cm", 7, 9, flipped, ([1.0], [1.0]))[6] == "ours better"
    assert other.verdict_row("s", "ATE, cm", 7, 9, compare.judge(flipped.errors[1], flipped.errors[0]), ([1.0], [1.0]))[6] == "**ours worse**"


def test_a_stored_trajectory_is_used_only_when_it_was_made_as_asked(tmp_path, monkeypatch):
    import compare_others as other
    library = {"commit": "a", "uncommitted": False}
    monkeypatch.setattr(b, "version", lambda: dict(library))
    monkeypatch.setattr(other, "ALL", 20)                                # the made-up system has as many frames as are asked for
    est = tmp_path / "plant_null_est.txt"

    def made():
        before = est.stat().st_mtime_ns if est.exists() else None
        other.run_ours(tmp_path, 1, [("plant", "null", 0)])
        return est.stat().st_mtime_ns != before

    assert made() and not made()
    library["commit"] = "b"                                              # another commit
    assert made() and not made()
    monkeypatch.setenv("SLAMFOUNDRY_NATIVE", "0")                        # other kernels
    assert made() and not made()
    monkeypatch.setattr(other, "ALL", 30)                                # another length
    assert made() and not made()
    (tmp_path / "plant_null.stamp.json").unlink()                        # nothing says what it was made of
    assert made()
    library["uncommitted"] = True                                        # changes have no name
    assert made() and made()

    calls = []                                                           # KISS-ICP's side goes by the same rule

    def fake(cmd, **_):
        calls.append(cmd)
        tum.write_trajectory(f"{cmd[-1]}.txt", Trajectory(np.arange(2, dtype=np.int64) * 100_000_000, np.tile(np.eye(4), (2, 1, 1))))
        Path(f"{cmd[-1]}.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(b, "data", lambda *_: "the same")
    monkeypatch.setattr(other.subprocess, "run", fake)
    for commit, seq, total in (("c", "00", 1), ("c", "00", 1), ("d", "00", 2), ("d", "09", 3), ("d", "00", 3)):
        library.update(commit=commit, uncommitted=False)
        other.run_kiss(tmp_path, seq, 0, 200, system="lio")
        assert len(calls) == total


def test_a_stamp_changes_with_the_files_of_the_data(tmp_path, monkeypatch):
    monkeypatch.setenv("SLAM_EUROC", str(tmp_path))
    f = tmp_path / "V2_01_easy" / "mav0" / "imu0" / "data.csv"
    f.parent.mkdir(parents=True)
    f.write_text("1\n")
    first = b.data("stereo_inertial", "V2_01_easy")
    assert b.data("stereo_inertial", "V2_01_easy") == first
    f.write_text("1\n2\n")
    assert b.data("stereo_inertial", "V2_01_easy") != first


@pytest.mark.parametrize("path", sorted(ROOT.glob("docs/benchmarks.json")))
def test_the_record_holds_no_folder_and_marks_busy_times(path):
    text = path.read_text()
    assert "/home/" not in text
    for r in json.loads(text)["runs"]:
        assert r["status"] != "ok" or r["times_usable"] == (r["load_max"] <= 4)
        assert r["use"] == b.use_of(r["sequence"])
