"""slamfoundry.score and `python -m slamfoundry score`: the errors of five poses counted by hand, evo on a made trajectory, and
what must be said when an estimate covers part of the reference, has no stamps or cannot be read."""
import csv
import json
import subprocess
import sys
import warnings

import numpy as np
import pytest
from slamfoundry import score
from slamfoundry.__main__ import main
from slamfoundry.core.types import Trajectory
from slamfoundry.io import tum
from slamfoundry.lie import exp_so3


def poses(p, yaw=None):
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, 3] = p
    if yaw is not None:
        T[:, :3, :3] = [exp_so3([0, 0, a]) for a in yaw]
    return T


def five():
    """Five poses 1 m apart along x, one a second. The estimate is 0.5 m to the side at pose 2 and turned by 10 deg at the last."""
    p = np.outer(np.arange(5.0), [1, 0, 0])
    q = p.copy()
    q[2, 1] = 0.5
    t = np.arange(5) * 10**9
    return Trajectory(t, poses(p)), Trajectory(t, poses(q, np.radians([0, 0, 0, 0, 10])))


def test_five_poses_by_hand():
    r = score.score(*five(), align="none")
    a = r.errors["ate_m"]                                                     # 0, 0, 0.5, 0, 0
    assert [a[s] for s in score.STATS] == pytest.approx([np.sqrt(0.05), 0.1, 0, 0.2, 0, 0.5])
    assert r.errors["ate_deg"]["rmse"] == pytest.approx(np.sqrt(20)) and r.errors["ate_deg"]["max"] == pytest.approx(10)
    assert r.errors["rpe_m"]["rmse"] == pytest.approx(np.sqrt(0.5 / 4))       # 0, 0.5, 0.5, 0
    assert r.errors["rpe_deg"]["rmse"] == pytest.approx(5)                    # 0, 0, 0, 10
    assert r.rpe_pairs == 4 and r.matched == 5 and r.cover == 100 and r.gap == (1, 0, 1) and r.kitti is None


def thinned():
    """100 s of a reference at 10 Hz and an estimate of it that is 3 m off at nine poses of ten and right at the tenth."""
    n = 1001
    t = np.arange(n) * 10**8
    p = np.outer(0.1 * np.arange(n), [1, 0, 0]) + np.outer(np.sin(0.01 * np.arange(n)), [0, 5, 0])
    q = p.copy()
    q[np.arange(n) % 10 != 0, 2] += 3 * np.where(np.arange(n) % 2, 1, -1)[np.arange(n) % 10 != 0]
    return Trajectory(t, poses(p)), Trajectory(t, poses(q))


def test_taking_the_bad_poses_out_is_said():
    ref, est = thinned()
    whole = score.score(ref, est)
    assert whole.in_cover == 1001 == whole.matched and whole.warnings == [] and "1001 of the reference's 1001 poses" in str(whole)
    good = score.score(ref, est[::10])
    assert good.errors["ate_m"]["rmse"] < 1e-9 and good.cover == 100 and (good.matched, good.in_cover) == (101, 1001)
    assert "101 of the reference's 1001 poses" in str(good) and "a pose every 1 s and the reference one every 0.1 s" in str(good)
    # half of the poses gone here and there, the step left as it was: said against the estimate's own step
    keep = np.sort(np.random.default_rng(0).choice(1001, 600, replace=False))
    holes = score.score(ref, est[keep])
    assert len(holes.warnings) == 1 and "% of the poses that the estimate's own step of 0.1 s calls for" in holes.warnings[0]
    said = int(holes.warnings[0].split()[0])
    assert 36 <= said <= 41                                               # 401 of 1001 are gone
    # what is not said: a camera at 20 Hz against a reference at 200 Hz, and a few poses in a hundred that are missing
    fast = Trajectory(np.arange(2000) * 5 * 10**6, poses(np.outer(np.arange(2000.0), [1e-2, 0, 0]) + np.outer(np.sin(np.arange(2000) / 100), [0, 1, 0])))
    assert score.score(fast, fast[::10]).warnings == [] and score.score(ref, est[np.arange(1001) % 40 != 7]).warnings == []


def test_delta_in_metres_and_frames():
    r = score.score(*five(), align="none", delta=2, metres=True)              # pairs (0,2), (1,3), (2,4): 0.5, 0, 0.5 m
    assert r.rpe_pairs == 3 and r.errors["rpe_m"]["rmse"] == pytest.approx(np.sqrt(0.5 / 3))
    assert score.score(*five(), delta=2).rpe_pairs == 3
    none = score.score(*five(), delta=50, metres=True)
    assert "rpe_m" not in none.errors and "too short: no two matched poses are 50 m apart" in str(none)
    with pytest.raises(ValueError, match="whole number"):
        score.score(*five(), delta=1.5)


def test_pairs_in_metres_are_those_of_evo():
    evo = pytest.importorskip("evo.core.filters")
    rng = np.random.default_rng(0)
    step = rng.uniform(0, 1.5, (400, 3))
    step[100:140] = 0                                                         # standing still: many poses at one distance
    step[300] = 40                                                            # and a hole that no pair may bridge
    T = poses(np.cumsum(step, axis=0))
    for d in (0.5, 3.0, 17.0):
        i, j = score.pairs(T, d, True)
        assert list(zip(i.tolist(), j.tolist())) == evo.filter_pairs_by_path(T, d, 0.1 * d, all_pairs=True)


def test_half_a_run_is_said_next_to_its_errors():
    t = np.arange(1000) * 10**8                                               # 100 s at 10 Hz
    T = poses(np.stack([np.sin(t / 7e9), np.cos(t / 9e9), t / 1e11], 1))
    r = score.score(Trajectory(t, T), Trajectory(t[:500], T[:500]))
    assert r.cover == pytest.approx(50) and r.gap == pytest.approx((50, 49.9, 99.9))
    assert "WARNING the errors below are of 50 % of the reference" in str(r)
    assert r.errors["ate_m"]["max"] < 1e-9 and "reference  " in str(r)


def test_scale_and_kitti_score():
    """300 m straight, the estimate 1 % too long, nothing left after sim3. A segment of L m ends at the first pose further than
    L, so its error is 0.01 (L + 1) / L: 20 segments of 100 m and 10 of 200 m, every tenth first frame."""
    T = poses(np.outer(np.arange(301.0), [0, 0, 1]))
    E = T.copy()
    E[:, :3, 3] *= 1.01
    r = score.score(T, E)
    assert r.segments == 30 and r.kitti[0] == pytest.approx((20 * 1.01 + 10 * 1.005) / 30) and r.kitti[1] == 0
    assert not r.timed and "no stamps" in str(r) and r.reference == ""
    s = score.score(T, E, align="sim3")
    assert s.scale == pytest.approx(1 / 1.01) and s.errors["ate_m"]["max"] < 1e-9 and s.kitti[0] < 1e-9
    with pytest.raises(ValueError, match="line by line"):
        score.score(T, E[:-1])
    with pytest.raises(ValueError, match="does the estimate move"), np.errstate(invalid="ignore", divide="ignore"):
        score.score(T, poses(np.zeros((301, 3))), align="sim3")
    with pytest.raises(ValueError, match="and the reference"):
        score.score(poses(np.zeros((301, 3))), T, align="sim3")


def test_a_late_reference_is_said():
    t = np.arange(4000) * 10**7                                               # 40 s at 100 Hz of a body that turns every way
    s = t / 1e9
    T = poses(np.stack([np.sin(s), np.cos(0.7 * s), 0.1 * s], 1))
    T[:, :3, :3] = [exp_so3([0.5 * np.sin(1.3 * x), 0.4 * np.sin(0.9 * x + 1), 0.8 * np.sin(0.6 * x)]) for x in s]
    r = score.score(Trajectory(t + 40_000_000, T), Trajectory(t, T))          # the reference's stamps 40 ms late
    assert "FAULT the reference's stamps are 40.0 ms too late" in r.reference and "cannot say which" in r.reference


def test_the_command_on_files(tmp_path, capsys):
    ref, est = five()
    tum.write_trajectory(tmp_path / "ref.txt", ref)
    tum.write_trajectory(tmp_path / "est.txt", est)
    rows = ["#timestamp,p,p,p,qw,qx,qy,qz"] + [f"{t},{x[0, 3]},{x[1, 3]},{x[2, 3]},1,0,0,0" for t, x in zip(ref.stamps, ref.T)]
    (tmp_path / "ref.csv").write_text("\n".join(rows) + "\n")
    r, e = str(tmp_path / "ref.txt"), str(tmp_path / "est.txt")
    for reference in (r, str(tmp_path / "ref.csv")):
        assert main(["score", reference, e, "--align", "none", "--table", str(tmp_path / "t.csv")]) == 0
        row, = csv.DictReader((tmp_path / "t.csv").read_text().splitlines())
        assert float(row["ate_m_rmse"]) == pytest.approx(np.sqrt(0.05)) and row["matched"] == "5" and row["failed"] == ""
    assert "ATE translation m" in capsys.readouterr().out

    (tmp_path / "bad.txt").write_text("1.0 2.0\n")
    (tmp_path / "far.txt").write_text("\n".join(f"{t + 1000} {t} 0 0 0 0 0 1" for t in range(5)) + "\n")
    for name in ("t.md", "t.tex"):
        assert main(["score", r, e, str(tmp_path / "bad.txt"), str(tmp_path / "far.txt"), str(tmp_path / "none.txt"), "--table", str(tmp_path / name)]) == 1
    out = capsys.readouterr().out
    assert out.count("FAILED") == 6 and "0 poses within 10 ms of the reference" in out and "8 fields" in out
    assert len((tmp_path / "t.md").read_text().splitlines()) == 2 + 4
    assert (tmp_path / "t.tex").read_text().count(r"\\") == 1 + 4 and r"ate\_m\_rmse" in (tmp_path / "t.tex").read_text()
    for wrong in (["score", r], ["score", str(tmp_path / "bad.txt"), e], ["score", r, e, "--delta", "1.5f"], ["score", r, e, "--delta", "3"],
                  ["score", r, e, "--table", "t.xlsx"]):
        with pytest.raises(SystemExit) as x:
            main(wrong)
        assert x.value.code == 2


def test_kitti_files(tmp_path, capsys):
    T = poses(np.outer(np.arange(20.0), [0, 0, 1]))
    np.savetxt(tmp_path / "ref.txt", T[:, :3].reshape(20, 12), fmt="%.6e")
    np.testing.assert_array_equal(score.kitti_file(tmp_path / "ref.txt"), T)
    tum.write_trajectory(tmp_path / "tum.txt", Trajectory(np.arange(20) * 10**8, T))
    assert score.kitti_file(tmp_path / "tum.txt") is None
    assert main(["score", str(tmp_path / "ref.txt"), str(tmp_path / "ref.txt")]) == 0
    assert "paired line by line" in capsys.readouterr().out
    assert main(["score", str(tmp_path / "ref.txt"), str(tmp_path / "tum.txt")]) == 1
    assert "one of the two has stamps" in capsys.readouterr().out
    np.savetxt(tmp_path / "scaled.txt", 2 * T[:, :3].reshape(20, 12))
    with pytest.raises(ValueError, match="R R"):
        score.kitti_file(tmp_path / "scaled.txt")


def test_matplotlib_only_for_a_figure(tmp_path):
    ref, est = five()
    tum.write_trajectory(tmp_path / "ref.txt", ref)
    tum.write_trajectory(tmp_path / "est.txt", est)
    code = "import sys; from slamfoundry.__main__ import main; main(sys.argv[1:]); print('matplotlib' in sys.modules)"
    run = lambda *more: subprocess.run([sys.executable, "-c", code, "score", str(tmp_path / "ref.txt"), str(tmp_path / "est.txt"), *more],
                                       capture_output=True, text=True, check=True).stdout.split()[-1]
    assert run() == "False"
    pytest.importorskip("matplotlib")
    assert run("--plot", str(tmp_path / "f.pdf")) == "True" and (tmp_path / "f.pdf").read_bytes().startswith(b"%PDF")


# ---------- losses ----------

def drive(t=None):
    """A reference at 10 Hz for 100 s on a winding path."""
    t = np.arange(1001) / 10 if t is None else t
    return Trajectory(np.rint(t * 1e9).astype(np.int64), poses(np.c_[t, 5 * np.sin(t / 7), np.cos(t / 11)]))


def holed():
    """The reference's own poses, none between 20 and 30 s, none between 50 and 53 s, none after 90 s, and those between the
    first two holes 0.3 m too high."""
    ref = drive()
    t = ref.seconds()
    keep = np.flatnonzero((t <= 20) | ((t >= 30) & (t <= 50)) | ((t >= 53) & (t <= 90)))
    T = ref.T[keep].copy()
    T[(t[keep] >= 30) & (t[keep] <= 50), 2, 3] += 0.3
    return ref, Trajectory(ref.stamps[keep], T)


def test_losses_by_hand():
    ref, est = holed()
    r = score.losses(ref, est, align="none")
    assert r["count"] == 3 and [x["length_s"] for x in r["losses"]] == pytest.approx([10, 3, 10])
    assert [x["recovered"] for x in r["losses"]] == [True, True, False]
    assert r["recover_median_s"] == pytest.approx(6.5) and r["recover_max_s"] == pytest.approx(10)
    assert r["lost_share"] == pytest.approx(0.23) and r["longest_gap_s"] == pytest.approx(10) and r["start_s"] == 0
    assert [p["poses"] for p in r["pieces"]] == [201, 201, 371]
    assert [p["ate_m"] for p in r["pieces"]] == pytest.approx([0, 0.3, 0], abs=1e-12)
    assert r["pieces_ate_m"] == pytest.approx(0.3 * np.sqrt(201 / 773))
    text = score.losses_text(r)
    assert "3 losses" in text and "23.0 %" in text and "not found again" in text


def test_pieces_are_aligned_each_on_its_own():
    """After a loss a system starts a world of its own: here the second piece is turned by 90 deg and 50 m away."""
    ref, est = holed()
    T = est.T.copy()
    t = est.seconds(ref.stamps[0])
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = exp_so3([0, 0, np.pi / 2]), [50, 0, 0]
    T[t >= 30] = move @ T[t >= 30]
    moved = Trajectory(est.stamps, T)
    assert score.score(ref, moved).errors["ate_m"]["rmse"] > 5
    assert [p["ate_m"] for p in score.losses(ref, moved)["pieces"]] == pytest.approx([0, 0, 0], abs=1e-9)


def test_flags_lost_poses_a_late_start_and_a_run_of_nothing():
    ref = drive()
    t = ref.seconds()
    flagged = score.losses(ref, ref, lost=(t > 20) & (t < 30))
    assert flagged["count"] == 1 and flagged["losses"][0]["length_s"] == pytest.approx(10) and flagged["lost_share"] == pytest.approx(0.1)
    late = score.losses(ref, ref[np.flatnonzero(t >= 5)])
    assert late["count"] == 0 and late["start_s"] == pytest.approx(5) and late["lost_share"] == pytest.approx(0.05)
    nothing = score.losses(ref, ref, lost=np.ones(len(ref), bool))
    assert nothing["count"] == 0 and nothing["start_s"] == pytest.approx(100) and nothing["lost_share"] == 1 and nothing["pieces"] == []
    assert score.losses(ref, ref, gap=0.05)["count"] == 1000                  # every step is longer
    for bad in (dict(gap=0), dict(lost=[True])):
        with pytest.raises(ValueError):
            score.losses(ref, ref, **bad)


# ---------- the offset ----------

def curve(t):
    return np.c_[3 * np.cos(t), 3 * np.sin(1.3 * t), np.sin(0.7 * t)]


def sampled(t, late=0.0):
    """The curve at the times t, its stamps `late` seconds after them."""
    return Trajectory(10**12 + np.rint((t + late) * 1e9).astype(np.int64), poses(curve(t)))


@pytest.mark.parametrize("late", [-0.020, 0.0, 0.0137])
def test_an_offset_of_the_stamps_is_found(late):
    """The truth is the closed form: the estimate is sampled from it, not from the reference's samples."""
    ref, est = sampled(np.arange(0, 20, 0.01)), sampled(np.arange(0.503, 19.5, 0.1), late)
    if late:
        with pytest.warns(UserWarning, match="not 0"):
            r = score.offsets(ref, est)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = score.offsets(ref, est)
    assert r["offset_s"] == pytest.approx(-late, abs=0.001) and not r["at_edge"] and (r["warning"] != "") == bool(late)
    assert r["rmse"] <= r["rmse_0"] and len(r["offsets_s"]) == 101 and r["offsets_s"][0] == -0.05


def test_an_offset_that_cannot_be_told_and_one_out_of_range():
    t = np.arange(0, 20, 0.01)
    line = Trajectory(np.rint(t * 1e9).astype(np.int64), poses(np.outer(t, [1.0, 2.0, 0.0])))
    r = score.offsets(line, line[np.arange(0, len(t), 7)])
    assert r["offset_s"] is None and "cannot be told" in score.offsets_text(r)
    with pytest.warns(UserWarning):
        far = score.offsets(sampled(t), sampled(np.arange(0.5, 19.5, 0.1), -0.08))
    assert far["offset_s"] == pytest.approx(0.05) and far["at_edge"]


def test_a_hole_of_the_reference_is_not_bridged():
    t = np.arange(0, 20, 0.01)
    ref = sampled(t[(t < 5) | (t > 9)])
    est = sampled(np.arange(0.5, 19.5, 0.1))
    r = score.offsets(ref, est)
    s = est.seconds(10**12)
    assert r["offset_s"] == 0 and r["poses"] == int(((s + 0.05 < 4.99) | (s - 0.05 > 9.01)).sum())


def test_the_command_with_losses_offsets_and_json(tmp_path, capsys):
    ref, est = holed()
    for name, tr in (("ref", ref), ("est", est)):
        tum.write_trajectory(tmp_path / f"{name}.txt", tr)
    assert main(["score", str(tmp_path / "ref.txt"), str(tmp_path / "est.txt")]) == 0
    plain = capsys.readouterr().out
    assert main(["score", str(tmp_path / "ref.txt"), str(tmp_path / "est.txt"), "--losses", "--offset", "--json", str(tmp_path / "r.json")]) == 0
    more = capsys.readouterr().out
    assert more.startswith(plain.rstrip("\n")) and "3 losses" in more and "best offset" in more
    doc = json.loads((tmp_path / "r.json").read_text())
    assert doc[0]["losses"]["count"] == 3 and "offset" in doc[0] and doc[0]["matched"] == 773
