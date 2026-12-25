"""slamfoundry.io readers. Known answers: the files' own text split by hand here, line counts, KITTI 00's published length
(4541 frames), and slamfoundry 1's datasets readers for the same numbers (a second reader, same files).
EuRoC tests use the development sequence V2_01_easy, never V1_02_medium (exam only)."""
import os
from pathlib import Path
import numpy as np
import pytest
from slamfoundry import datasets, eval as ev, exam, graph
from slamfoundry.io import euroc, kitti, tum
from slamfoundry.types import Trajectory, Measurement

EUROC = Path(os.environ.get("SLAM_EXTRA", "/nonexistent")) / "euroc"
SEQ = "V2_01_easy"
has_euroc = pytest.mark.skipif(not (EUROC / SEQ / "mav0").exists(), reason="EuRoC V2_01_easy not fetched")
has_kitti = pytest.mark.skipif(not os.environ.get("SLAM_KITTI") or not (Path(os.environ["SLAM_KITTI"]) / "00/times.txt").exists(),
                               reason="KITTI 00 not available")


def _rows(path):
    return [l.split(",") for l in Path(path).read_text().splitlines() if l and l[0] != "#"]


@has_euroc
def test_euroc_groundtruth_and_imu():
    d = EUROC / SEQ / "mav0"
    rows = _rows(d / "state_groundtruth_estimate0/data.csv")
    gt = euroc.groundtruth(SEQ, EUROC)
    assert isinstance(gt, Trajectory) and len(gt) == len(rows)
    assert gt.stamps[0] == int(rows[0][0]) and gt.stamps[-1] == int(rows[-1][0])
    assert np.array_equal(gt.T[0, :3, 3], [float(x) for x in rows[0][1:4]])
    os.environ["SLAM_EUROC"], keep = str(EUROC), os.environ.get("SLAM_EUROC")
    try:
        t1, T1, raw = datasets.euroc_groundtruth(SEQ)
    finally:
        if keep is None:
            del os.environ["SLAM_EUROC"]
        else:
            os.environ["SLAM_EUROC"] = keep
    # same text, same quat_to_R; only the row views' strides differ, and numpy's norm sums those in another order
    # (measured 1.6e-15), so 16 ulp of a unit entry rather than bit equality
    assert np.abs(gt.T - T1).max() <= 16 * 2**-52 and np.array_equal(gt.meta["b_a"], raw[:, 14:17])
    assert np.abs(gt.stamps * 1e-9 - t1).max() < 1e-6
    imu = euroc.imu(SEQ, EUROC)
    r = _rows(d / "imu0/data.csv")
    assert len(imu) == len(r) and isinstance(imu[0], Measurement)
    assert imu[7].stamp == int(r[7][0]) and np.array_equal(imu[7].data, [float(x) for x in r[7][1:]])
    cams = euroc.camera(SEQ, "cam0", EUROC)
    assert len(cams) == len(_rows(d / "cam0/data.csv")) and cams[0].data.suffix == ".png"


@has_euroc
def test_euroc_transforms_chain_the_extrinsics():
    tf = euroc.transforms(SEQ, EUROC)
    ex = euroc.extrinsics(SEQ, EUROC)
    gt = euroc.groundtruth(SEQ, EUROC)
    q = gt.stamps[100:110]
    assert np.allclose(tf.lookup("world", "cam1", q), gt.T[100:110] @ ex["cam1"], rtol=0, atol=1e-13)
    assert np.allclose(tf.lookup("cam0", "cam1"), np.linalg.inv(ex["cam0"]) @ ex["cam1"], rtol=0, atol=1e-12)


@has_kitti
def test_kitti_00():
    tr = kitti.poses("00")
    assert len(tr) == 4541                                     # KITTI odometry 00: 4541 frames
    assert tr.stamps[0] == 0
    first = (Path(os.environ["SLAM_KITTI"]) / "00/times.txt").read_text().split()[1]
    from decimal import Decimal
    assert tr.stamps[1] == int(Decimal(first) * 10**9)
    assert np.array_equal(tr.T, datasets.kitti_poses("00"))
    tf = kitti.transforms("00")
    assert np.allclose(tf.lookup("world", "velo", tr.stamps[5]), tr.T[5] @ datasets.kitti_calib("00")["T_cam0_velo"],
                       rtol=0, atol=1e-12)
    m = kitti.velodyne(0, "00")
    assert m.data.shape[1] == 4 and m.data.shape[0] * 16 == (Path(os.environ["SLAM_KITTI"]) / "00/velodyne/000000.bin").stat().st_size


def test_tum_trajectory_round_trip(tmp_path):
    """Hand-written TUM lines (scalar-last quaternion): the stamps come back exact, the poses equal slamfoundry 1's
    exam.read_tum, and write -> read reproduces stamps exactly and poses to the quaternion round trip."""
    p = tmp_path / "t.txt"
    p.write_text("# t x y z qx qy qz qw\n1305031102.175304 1.0 2.0 3.0 0 0 0.7071067811865476 0.7071067811865476\n"
                 "1305031102.211304 1.1 2.0 3.0 0 0 0 1\n")
    tr = tum.read_trajectory(p)
    assert tr.stamps.tolist() == [1305031102175304000, 1305031102211304000]
    assert np.allclose(tr.T[0, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15)   # 90 deg about z
    assert np.array_equal(tr.T, exam.read_tum(p)[1])
    q = tmp_path / "u.txt"
    tum.write_trajectory(q, tr)
    back = tum.read_trajectory(q)
    assert np.array_equal(back.stamps, tr.stamps) and np.abs(back.T - tr.T).max() < 1e-15


def test_trajectory_validates_its_input():
    T = np.tile(np.eye(4), (3, 1, 1))
    with pytest.raises(TypeError):
        Trajectory(np.array([0.0, 1.0, 2.0]), T)
    with pytest.raises(ValueError):
        Trajectory(np.array([0, 2, 1]), T)
    bad = T.copy()
    bad[1, 0, 0] = 2.0
    with pytest.raises(ValueError):
        Trajectory(np.array([0, 1, 2]), bad)
    with pytest.raises(TypeError):
        Measurement("imu0", 0.5, "imu0", None)
    tr = Trajectory(np.array([0, 10, 20]), T)
    assert len(tr[::2]) == 2 and tr.seconds()[-1] == 2e-8


def test_matching_two_trajectories_that_start_at_different_times():
    """The second one starts 0.3 s later and has every pose of the first from there on. In seconds() of their own both start
    at 0, which would pair pose 0 with pose 0."""
    t = 1_403_636_580_000_000_000 + 100_000_000 * np.arange(10)
    a, b = (Trajectory(s, np.tile(np.eye(4), (len(s), 1, 1))) for s in (t, t[3:]))
    i, j = ev.associate(a, b, 0.02)
    assert i.tolist() == [3, 4, 5, 6, 7, 8, 9] and j.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert ev.associate(a, b, 0.02, offset=-0.3)[0].tolist() == [0, 1, 2, 3, 4, 5, 6]


# ---- files that are damaged, or hold something the reader does not know ----

SE2_EDGE = "EDGE_SE2 {} {} 1 0 0.1 2 0 0 2 0 3\n"


@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.parametrize("line, says", [("1 nan 2 3 0 0 0 1", "pose 1"), ("1 1 2 3 0 0 0 0", "pose 1"), ("1 1 2 3 0 0 1", "8 fields")])
def test_a_trajectory_with_a_bad_pose_is_refused(tmp_path, line, says):
    p = tmp_path / "t.txt"
    p.write_text(f"0 1 2 3 0 0 0 1\n{line}\n")
    with pytest.raises(ValueError, match=says):
        tum.read_trajectory(p)


def test_an_empty_trajectory_file_is_refused(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("# time tx ty tz qx qy qz qw\n")
    with pytest.raises(ValueError, match="no poses"):
        tum.read_trajectory(p)


@pytest.mark.parametrize("text, says", [
    ("", "no EDGE_SE2 or EDGE_SE3:QUAT"), (SE2_EDGE.format(0, 1) + "EDGE_SE2 1 2 1 0 0.1\n", "line 2: EDGE_SE2 with 3 numbers"),
    (SE2_EDGE.format(0, 1) + "LANDMARK2 0 7 1 1 1 0 1\n", "line 2: LANDMARK2"),
    (SE2_EDGE.format(0, 1) + "EDGE_PRIOR_SE2 0 0 0 0 1 0 0 1 0 1\n", "line 2: EDGE_PRIOR_SE2"),
    (SE2_EDGE.format(0, 1) + "VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1\n", "2D and 3D"),
    ("VERTEX_SE2 0 0 0 0\n" + SE2_EDGE.format(0, 1), "1 of 2 poses")])
def test_a_g2o_file_that_would_be_misread_is_refused(tmp_path, text, says):
    """A landmark or a prior that is skipped changes the problem, and the optimiser then solves the wrong one."""
    p = tmp_path / "g.g2o"
    p.write_text(text)
    with pytest.raises(ValueError, match=says):
        graph.read_g2o(p)


def test_g2o_ids_with_gaps_are_renumbered(tmp_path):
    """After keyframes were removed a map's ids have gaps. The same graph with ids 0, 1, 2 is the reference."""
    out = []
    for ids in ((0, 1, 2), (4, 10, 11)):
        p = tmp_path / f"{ids[0]}.g2o"
        p.write_text("PARAMS_SE2OFFSET 0 0 0 0\n" + "".join(f"VERTEX_SE2 {i} {k} 0 0.1\n" for k, i in enumerate(ids))
                     + SE2_EDGE.format(ids[0], ids[1]) + SE2_EDGE.format(ids[2], ids[1]) + f"FIX {ids[0]}\n")
        out.append(graph.read_g2o(p))
    a, b = out
    assert a["ids"] == [0, 1, 2] and b["ids"] == [4, 10, 11] and a["n"] == b["n"] == 3
    assert [f[:2] for f in b["factors"]] == [(0, 1), (2, 1)] == [f[:2] for f in a["factors"]]
    assert np.array_equal(a["X0"], b["X0"]) and np.array_equal(a["info"], b["info"])


def test_a_truncated_kitti_or_euroc_table_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("SLAM_KITTI", str(tmp_path))
    monkeypatch.setenv("SLAM_EUROC", str(tmp_path))
    (tmp_path / "00/velodyne").mkdir(parents=True)
    (tmp_path / "00/poses.txt").write_text("1 0 0 0 0 1 0 0 0 0 1\n" * 2)
    (tmp_path / "00/velodyne/000000.bin").write_bytes(b"\0" * 20)
    (tmp_path / "s/mav0/imu0").mkdir(parents=True)
    (tmp_path / "s/mav0/imu0/data.csv").write_text("#t\n1,2,3,4,5,6\n2,2,3,4,5,6\n")
    for f, says in ((lambda: datasets.kitti_poses(), "12 numbers"), (lambda: datasets.kitti_velodyne(0), "16 bytes"),
                    (lambda: datasets.euroc_imu("s"), "7 columns")):
        with pytest.raises(ValueError, match=says):
            f()
