"""slamfoundry.score and `python -m slamfoundry score`: the errors of five poses counted by hand, evo on a made trajectory, and
what must be said when an estimate covers part of the reference, has no stamps or cannot be read."""
import csv
import subprocess
import sys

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
