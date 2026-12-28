"""slamfoundry.stress: faults put into made-up recordings, the same for the same seed, and what three systems make of them."""
import json
import sys

import numpy as np
import pytest
from slamfoundry import lio, stress, system
from slamfoundry.__main__ import main
from slamfoundry.core.types import Trajectory

NS = 10**9


def poses(p):
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, 3] = p
    return T


def toy(n=200):
    """10 Hz "scans" that hold the sensor's true position, a 100 Hz "IMU", images of ones, and the truth."""
    t = np.arange(n) * NS // 10
    p = np.c_[t / NS, np.sin(t / NS), np.zeros(n)]
    rec = {"scan": (t, [np.full((5, 4), 1.0) + np.r_[x, 0] for x in p]), "image": (t, [(np.ones((4, 6), np.uint8),) * 2] * n),
           "imu": (np.arange(10 * n) * NS // 100, np.zeros((10 * n, 6)))}
    return rec, Trajectory(t, poses(p))


def seen(rec):
    """A system that trusts its scans: the mean of each, and lost where a point is near the sensor."""
    t, scans = rec["scan"]
    near = np.array([np.linalg.norm(P[0, :3]) < 0.6 for P in scans])
    return Trajectory(t, poses(np.array([P[:, :3].mean(0) - 1 for P in scans]))), near


def test_the_faults_themselves():
    rec, _ = toy()
    t, scans = rec["scan"]
    for fault, size in (("black", 2.0), ("dropped", 1.0), ("blocked", 2.0), ("imu_gap", 0.5), ("time_offset", 0.02)):
        out, onset, hit = stress.inject(rec, fault, size, seed=3)
        again = stress.inject(rec, fault, size, seed=3)
        assert onset == again[1] and hit == again[2]
        for k in out:
            assert np.array_equal(out[k][0], again[0][k][0]) and all(np.array_equal(a, b) for a, b in zip(out[k][1], again[0][k][1]))
        if fault != "time_offset":
            assert stress.inject(rec, fault, size, seed=4)[1] != onset
            assert 0.25 * (19.9 - size) <= onset <= 0.75 * (19.9 - size)
        inside = (t / NS >= onset - 1e-9) & (t / NS < onset + size - 1e-9) if onset is not None else None
        if fault == "black":
            assert hit == inside.sum() == 20 and [not L.any() and not R.any() for L, R in out["image"][1]] == inside.tolist()
            assert out["scan"][1] is scans and rec["image"][1][0][0].all()                   # nothing else, and not the caller's
        elif fault == "blocked":
            r = np.linalg.norm([P[:, :3] for P in out["scan"][1]], axis=2)
            assert hit == 20 and np.allclose(r[inside], 0.5) and np.array_equal(r[~inside], np.linalg.norm([P[:, :3] for P in scans], axis=2)[~inside])
            assert all(np.array_equal(P[:, 3], Q[:, 3]) for P, Q in zip(out["scan"][1], scans))
        elif fault == "dropped":
            assert hit == 2 * inside.sum() and np.array_equal(out["scan"][0], t[~inside]) and len(out["image"][1]) == 190
            assert np.array_equal(out["imu"][0], rec["imu"][0])
        elif fault == "imu_gap":
            gone = len(rec["imu"][0]) - len(out["imu"][0])
            assert hit == gone == 50 and len(out["imu"][1]) == len(out["imu"][0]) and len(out["scan"][0]) == 200
        else:
            assert hit == 2000 and onset is None and np.array_equal(out["imu"][0], rec["imu"][0] + 20_000_000) and out["scan"] == rec["scan"]


def test_faults_that_cannot_be_put_in():
    rec, _ = toy(30)
    only = {"scan": rec["scan"]}
    for r, fault, size in ((only, "black", 1), (only, "imu_gap", 1), (only, "time_offset", 0.02), (rec, "frost", 1), (rec, "dropped", 3), (rec, "black", 0)):
        with pytest.raises(ValueError):
            stress.inject(r, fault, size)


def test_the_table_of_a_system(tmp_path):
    rec, ref = toy()
    r = stress.stress(seen, rec, ref, seed=3)
    rows = {x["fault"]: x for x in r.rows}
    assert list(rows) == ["clean", "black", "dropped", "blocked", "imu_gap", "time_offset"]
    assert rows["clean"]["ate_m"] < 1e-12 and rows["clean"]["losses"] == 0 and rows["clean"]["frames_hit"] == 0
    assert rows["blocked"]["losses"] == 1 and rows["blocked"]["longest_gap_s"] == pytest.approx(2.1) and rows["blocked"]["ate_m"] < 1e-12
    assert rows["dropped"]["longest_gap_s"] == pytest.approx(1.1) and rows["dropped"]["poses"] == 190
    assert rows == {x["fault"]: x for x in stress.stress(seen, rec, ref, seed=3).rows}
    assert "blocked" in str(r) and "time_offset" in str(r) and "seed 3" in str(r)
    doc = json.loads(r.json(tmp_path / "s.json"))
    assert doc == json.loads((tmp_path / "s.json").read_text()) and doc["rows"][0]["fault"] == "clean" and doc["seed"] == 3
    one = stress.stress(seen, rec, ref, faults=[("black", 0.5)])
    assert [x["fault"] for x in one.rows] == ["clean", "black"] and one.rows[1]["size"] == 0.5 and one.rows[1]["frames_hit"] == 5


def test_a_system_that_breaks_is_a_row_and_one_that_gives_nothing_too():
    rec, ref = toy()

    def breaks(r):
        if any(not L.any() for L, _ in r["image"][1]):
            raise RuntimeError("no corners")
        return seen(r)

    r = stress.stress(breaks, rec, ref, faults=["black"])
    assert r.rows[0]["error"] == "" and r.rows[1]["error"] == "RuntimeError: no corners" and r.rows[1]["ate_m"] is None
    assert "RuntimeError: no corners" in str(r)
    r = stress.stress(lambda x: (ref, np.ones(len(ref), bool)), rec, ref, faults=[])
    assert r.rows[0]["ate_m"] is None and r.rows[0]["lost_share"] == 1 and "0 poses" in r.rows[0]["error"]


def room(n, seed):
    """Points on the floor and four walls of a 20 x 20 x 4 m room, 1 cm of noise."""
    rng = np.random.default_rng(seed)
    P, k = np.c_[rng.uniform(-10, 10, (n, 2)), rng.uniform(-2, 2, n)], rng.integers(0, 5, n)
    P[k == 0, 2] = -2
    for w, (a, s) in enumerate(((0, -10), (0, 10), (1, -10), (1, 10)), 1):
        P[k == w, a] = s
    return P + rng.normal(0, 0.01, P.shape)


def walk(n=40):
    """The sensor goes 0.1 m a scan along x through the room."""
    t = np.arange(n) * NS // 10
    p = np.outer(t / NS, [1.0, 0, 0])
    return {"scan": (t, [room(20000, i) - p[i] for i in range(n)])}, Trajectory(t, poses(p))


def lidar(rec):
    t, scans = rec["scan"]
    od = lio.Odometry(voxel_src=0.5, voxel_merge=0.25)
    for P in scans:
        od.step(P)
    return Trajectory(t, np.array(od.poses)), np.array(od.lost)


def test_lio_under_blocked_scans():
    rec, ref = walk()
    r = stress.stress(lidar, rec, ref, faults=[("blocked", 1.0), ("dropped", 0.5)])
    clean, blocked, dropped = r.rows
    assert clean["ate_m"] < 0.02 and clean["losses"] == 0 and blocked["frames_hit"] == 10
    assert blocked["lost_share"] > 0.2 and blocked["error"] == "" and dropped["poses"] == 35


def stereo(n=24, W=480, H=240, f=300.0, b=0.2, Z=4.0):
    """A textured wall 4 m away and a camera that slides along it by 4 pixels a frame: disparity f b / Z = 15 pixels."""
    wall = np.random.default_rng(0).integers(0, 256, (H // 4, (W + 4 * n + 40) // 4), dtype=np.uint8).repeat(4, 0).repeat(4, 1)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    pairs = [(wall[:, 4 * i:4 * i + W].copy(), wall[:, 4 * i + 15:4 * i + 15 + W].copy()) for i in range(n)]
    t = np.arange(n) * NS // 10
    return {"image": (t, pairs)}, Trajectory(t, poses(np.outer(np.arange(n), [4 * Z / f, 0, 0]))), K, b


def test_keyframe_slam_under_black_images():
    pytest.importorskip("cv2")
    rec, ref, K, b = stereo()

    def slam(r):
        t, pairs = r["image"]
        s = system.KeyframeSLAM(K, b, None)
        for L, R in pairs:
            s.step(L, R)
        p = s.pieces()                                                     # every piece in its own world, lost frames left out
        T = np.tile(np.eye(4), (len(t), 1, 1))
        for q in np.unique(p[p >= 0]):
            T[p == q] = s.trajectory(q)[p == q]
        return Trajectory(t[p >= 0], T[p >= 0])

    r = stress.stress(slam, rec, ref, faults=[("black", 0.8)], gap=0.3)
    clean, black = r.rows
    assert clean["ate_m"] < 0.02 and clean["losses"] == 0
    assert black["frames_hit"] == 8 and black["losses"] == 1 and black["longest_gap_s"] == pytest.approx(0.9) and black["poses"] == 24 - 8
    assert black["pieces_ate_m"] < 0.02 and black["error"] == ""


def test_the_command(tmp_path, monkeypatch, capsys):
    (tmp_path / "made_case.py").write_text(
        "from test_stress import seen, toy\n\ndef case():\n    rec, ref = toy()\n    return seen, rec, ref\n\nnothing = 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "test_stress", sys.modules[__name__])
    assert main(["stress", "made_case:case", "--fault", "black", "--fault", "blocked=1", "--seed", "3", "--json", str(tmp_path / "o.json")]) == 0
    out = capsys.readouterr().out
    assert "blocked" in out and "seed 3" in out
    doc = json.loads((tmp_path / "o.json").read_text())
    assert [(x["fault"], x["size"]) for x in doc["rows"]] == [("clean", None), ("black", 2.0), ("blocked", 1.0)]
    for bad in (["made_case"], ["made_case:absent"], ["made_case:nothing"], ["made_case:case", "--fault", "frost"], ["made_case:case", "--fault", "black=x"]):
        with pytest.raises(SystemExit) as e:
            main(["stress", *bad])
        assert e.value.code == 2


def test_kiss_icp_on_the_walk():
    pytest.importorskip("kiss_icp")
    rec, ref = walk(20)
    T = stress.kiss_icp(rec, max_range=30.0)
    assert np.array_equal(T.stamps, rec["scan"][0]) and T.child == "lidar"
    assert np.abs(T.T[:, :3, 3] - ref.T[:, :3, 3]).max() < 0.05
    assert np.array_equal(T.T, stress.kiss_icp(rec, max_range=30.0).T)
