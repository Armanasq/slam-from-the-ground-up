"""Tests of slamfoundry.system against answers worked by hand (chapter 16) and against numerical differences."""
import json
import os
import pickle
import sys
from contextlib import nullcontext
from pathlib import Path

import gtsam
import numpy as np
import pytest
from slamfoundry import _native, lie, place, profile, system
from slamfoundry.pose import make_T


def chain(xs):
    return np.array([make_T(np.eye(3), [x, 0.0, 0.0]) for x in xs])


def test_loop_correction_four_keyframes_by_hand():
    # keyframes at 0, 10, 20, 30 m along x; odometry says +10 m per step, the loop says keyframe 3 is 28 m from 0.
    # Least squares with identity weights spreads the 2 m over the four edges: 0.5 m each (text, eq-sys-graph).
    Twc = chain([0, 10, 20, 30])
    T3 = make_T(np.eye(3), [28.0, 0, 0])
    loops = [(0, 3, np.linalg.inv(Twc[0]) @ T3)]
    X, h = system.correct_loop(Twc, Twc, [(0, 1), (1, 2), (2, 3)], loops, 0, [2], T3, 3)
    assert np.allclose(X[:, 0, 3], [0, 9.5, 19.0, 28.5], atol=1e-9), X[:, 0, 3]
    # a point made by keyframe 3 at x = 31 moves with keyframe 3's correction, -1.5 m
    D3 = X[3] @ np.linalg.inv(Twc[3])
    assert np.allclose(D3 @ [31.0, 0, 0, 1], [29.5, 0, 0, 1], atol=1e-9)


def test_covisibility_by_hand():
    sees = {0: range(1, 7), 1: range(4, 10), 2: range(6, 11)}
    kf = np.concatenate([[k] * len(v) for k, v in sees.items()])
    pt = np.concatenate([list(v) for v in sees.values()])
    W = system.covisibility(kf, pt, 3, 11).toarray()
    assert W[0, 1] == 3 and W[0, 2] == 1 and W[1, 2] == 4 and np.all(np.diag(W) == 0) and np.allclose(W, W.T)


def test_essential_edges():
    W = system.covisibility(np.r_[[0] * 120, [1] * 120, [2] * 120], np.r_[np.arange(120), np.arange(120), np.arange(100, 220)],
                            3, 220)
    assert W[0, 1] == 120 and W[1, 2] == 20
    act = np.ones(3, bool)
    assert system.essential_edges(W, [-1, 0, 1], act, 100) == [(0, 1), (1, 2)]
    assert system.essential_edges(W, [-1, 0, 0], act, 100) == [(0, 1), (0, 2)]          # tree only, weight 20 < 100
    assert system.essential_edges(W, [-1, 0, 0], act, 15) == [(0, 1), (0, 2), (1, 2)]


def test_redundant_keyframe():
    # 10 close points; 9 are seen by four other keyframes at the same level, 1 by four at a coarser level (+2)
    lev = np.zeros(10, int)
    others = [np.zeros(4, int)] * 9 + [np.full(4, 2)]
    assert not system.redundant_keyframe(lev, np.ones(10, bool), others)              # 9 > 0.9 * 10 is false
    others = [np.zeros(4, int)] * 10
    assert system.redundant_keyframe(lev, np.ones(10, bool), others)
    assert not system.redundant_keyframe(lev, np.ones(10, bool), [np.zeros(3, int)] * 10)   # three others: not enough


def test_cull_points():
    bad = system.cull_points(np.array([5, 5, 4, 3, 1]), 6, np.array([2, 4, 3, 2, 1]), np.array([1, 5, 5, 5, 1]),
                             np.array([5, 10, 10, 10, 10]))
    # found 1/5 < 0.25; ok; age 2 with 3 obs; age 3 with 2 obs; age 5: no longer checked
    assert bad.tolist() == [True, False, True, True, False]


def test_sim3_graph_jacobian():
    rng = np.random.default_rng(3)
    X = np.array([lie.exp_sim3(rng.normal(0, 0.5, 7)) for _ in range(3)])
    fac = [(0, 1, lie.exp_sim3(rng.normal(0, 0.3, 7)), np.eye(7)), (1, 2, lie.exp_sim3(rng.normal(0, 0.3, 7)), np.eye(7))]
    g = system.Sim3Graph(3, fac, fixed=[0])
    J = g.jacobian(X).toarray()
    h, Jn = 1e-6, np.zeros_like(J)
    for c in range(J.shape[1]):
        d = np.zeros(J.shape[1]); d[c] = h
        Jn[:, c] = (g.residual(g.retract(X, d)).ravel() - g.residual(g.retract(X, -d)).ravel()) / (2 * h)
    assert np.abs(J - Jn).max() < 1e-6, np.abs(J - Jn).max()


IM = np.zeros((4, 4), np.uint8)


def _scripted(monkeypatch, poses):
    """A KeyframeSLAM whose tracker returns poses[k] for frame k and records the prediction it was handed."""
    preds = []
    pts = (np.zeros((40, 2)), np.zeros((40, 32), np.uint8), np.zeros(40, int))
    monkeypatch.setattr(system.vo, "orb_features", lambda *a, **k: pts)
    monkeypatch.setattr(system.vo, "need_keyframe", lambda *a, **k: False)

    def track(Xw, Dw, p, d, o, K, shape, T_pred):
        preds.append(T_pred)
        return poses[s.k_last].copy(), np.arange(40), np.arange(40), None

    def new_kf(self, *a):
        self.M.add(np.zeros((40, 3)), np.zeros((40, 32), np.uint8), self.n_kf + 1)
        self.n_kf += 1
        self.kfT.append(self.T_cw)

    monkeypatch.setattr(system.vo, "track", track)
    monkeypatch.setattr(system.KeyframeSLAM, "_new_keyframe", new_kf)
    s = system.KeyframeSLAM(np.eye(3), 0.5, None, system.Settings(cull=False, loops=False))
    return s, preds


def _motion(n, seed=0):
    """Camera poses T_CW of a camera that turns and accelerates: no two frame-to-frame motions are equal."""
    rng = np.random.default_rng(seed)
    T, out = np.eye(4), []
    for _ in range(n):
        out.append(T.copy())
        T = lie.exp_se3(np.r_[0, 0, -1.0, 0, 0.02, 0] + 0.05 * rng.standard_normal(6)) @ T
    return out


def test_prediction_without_gaps_is_bit_identical(monkeypatch):
    # gap 1 everywhere (frame index given, or not): the prediction is the old one, v @ T_cw with v = T_k T_{k-1}^-1
    poses = _motion(8)
    old = [poses[k - 1] @ system.inv_T(poses[k - 2]) @ poses[k - 1] if k > 1 else poses[0] for k in range(1, 8)]
    for given in (True, False):
        s, preds = _scripted(monkeypatch, poses)
        for k in range(8):
            s.step(IM, IM, k) if given else s.step(IM, IM)
        assert len(preds) == 7 and all(np.array_equal(p, o) for p, o in zip(preds, old))


def test_prediction_spans_the_gap(monkeypatch):
    # constant twist xi per frame: after frames 0, 1, 2 then 5 (two dropped), the prediction is Exp(3 xi) T_2;
    # then 6 after the 3-frame motion: Exp(xi) T_5; then 9: Exp(3 xi) T_6
    xi = np.r_[0.1, -0.05, -1.2, 0.01, 0.03, -0.02]
    poses = [lie.exp_se3(k * xi) for k in range(10)]
    s, preds = _scripted(monkeypatch, poses)
    for k in (0, 1, 2, 5, 6, 9):
        s.step(IM, IM, k)
    assert np.allclose(preds[2], lie.exp_se3(3 * xi) @ poses[2], atol=1e-12)
    assert np.allclose(preds[3], lie.exp_se3(xi) @ poses[5], atol=1e-12)
    assert np.allclose(preds[4], lie.exp_se3(3 * xi) @ poses[6], atol=1e-12)


# ---------------------------------------------------------------- map-point descriptors (F1r2's defect, chapter 16)

def _d(**bytes_):
    """A 32-byte descriptor, zero except the bytes given as b<index>=value."""
    d = np.zeros(32, np.uint8)
    for k, v in bytes_.items():
        d[int(k[1:])] = v
    return d


# Five observations of one point; bits spread over bytes 0 and 17. Hamming distances, by hand:
#   d0-d1 4, d0-d2 5, d0-d3 6, d0-d4 8, d1-d2 1, d1-d3 2, d1-d4 4, d2-d3 1, d2-d4 3, d3-d4 2.
# Sorted rows with the zero self-distance, median = element (5 - 1) // 2 = 2:
#   d0 [0 4 5 6 8] -> 5, d1 [0 1 2 4 4] -> 2, d2 [0 1 1 3 5] -> 1, d3 [0 1 2 2 6] -> 2, d4 [0 2 3 4 8] -> 3.
# The representative is d2: neither the first (creation) nor the last (newest) view.
FIVE = [_d(b0=0x30, b17=0xC0), _d(), _d(b0=0x01), _d(b0=0x03), _d(b0=0x0F)]


def test_distinctive_by_hand():
    D = np.array(FIVE + [_d(), _d(b0=0xFF)] + [_d(b3=7)])        # point 0: five rows; point 4: two; point 9: one
    grp = np.array([0] * 5 + [4, 4] + [9])
    # two observations: both medians are the zero self-distance, the tie keeps the first (ORB-SLAM's strict <)
    assert system.distinctive(D, grp).tolist() == [2, 5, 7]


def test_update_descriptors_skips_culled_keyframes_by_hand():
    # point 0 seen by keyframes 0..4 with FIVE[k]; keyframe 2 is culled (its row is not good): of d0, d1, d3, d4 the
    # medians (element (4 - 1) // 2 = 1) are d0 [0 4 6 8] -> 4, d1 [0 2 4 4] -> 2, d3 [0 2 2 6] -> 2, d4 [0 2 4 8] -> 2,
    # so d1 (first of the tie). Point 1, made by keyframe 3, seen once: its own descriptor
    s = system.KeyframeSLAM(np.eye(3), 0.5, None)
    s.M.add(np.zeros((1, 3)), FIVE[0][None], 1)
    for k in range(5):
        if k == 3:
            s.M.add(np.zeros((1, 3)), _d(b9=1)[None], 4)
        pts = [0, 1] if k >= 3 else [0]
        s.ob.add(k, np.array(pts), np.zeros((len(pts), 3)), np.ones(len(pts)))
        s.obD = np.r_[s.obD, [FIVE[k]] + ([_d(b9=1)] if k >= 3 else [])]
    s.ob.good[2] = False
    s._update_descriptors(np.array([0, 1]))
    assert np.array_equal(s.M.D[0], FIVE[1]) and np.array_equal(s.M.D[1], _d(b9=1))


def test_tracking_leaves_descriptors(monkeypatch):
    # frames tracked without a keyframe must not change any map point's descriptor (the defect overwrote them)
    poses = _motion(4)
    s, _ = _scripted(monkeypatch, poses)
    monkeypatch.setattr(system.vo, "orb_features", lambda *a, **k: (np.zeros((40, 2)), np.full((40, 32), 255, np.uint8),
                                                                     np.zeros(40, int)))
    for k in range(4):
        s.step(IM, IM, k)
    assert len(s.M.D) == 40 and not s.M.D.any()


_EXTRA = Path(os.environ.get("SLAM_EXTRA", "/nonexistent"))


@pytest.mark.skipif(not (_EXTRA / "kitti/06/image_0/000833.png").exists() or
                    not (_EXTRA / "ch16_cache/voc_euroc.npz").exists(), reason="KITTI 05/06 or chapter 16's cache missing")
@pytest.mark.parametrize("seq, t, c_frame", [("06", 833, 0), ("05", 1311, 555)])
def test_revisit_matches_the_keyframe_map(seq, t, c_frame, monkeypatch):
    # chapter 16's diag_reloc.py as a test: the map of frames c_frame - 60 .. c_frame + 60 (relocalisation off), the
    # points of the keyframe nearest c_frame and two on either side, matched to the revisit frame t as _verify does.
    # Verification needs min_inliers = 50 matches. Before the fix: 21 (06) and 52 (05; 45 in F1r2's full run), while
    # raw ORB on the same image pairs matches 497 and 272
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "chapters" / "16-keyframe-slam"))
    rv = pytest.importorskip("revisits", reason="the course is not here")
    from slamfoundry import vo
    K, b = rv.calib(seq)
    sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings(reloc=False))
    s0 = max(0, c_frame - 60)
    for i in range(s0, c_frame + 61):
        sl.step(*rv.image(seq, i), k=i)
    kf = np.array(sl.kf_frame) + s0
    c = int(np.argmin(np.abs(kf - c_frame)))
    _, _, D = sl._kf_points(list(range(max(0, c - 2), min(len(kf), c + 3))))
    q = vo.orb_features(rv.image(seq, t)[0], sl.cfg.n)[1]
    n = len(vo.match(D, q, None, max_dist=50, ratio=0.8)[0])
    assert n >= sl.cfg.min_inliers, n


def test_merge_moves_the_whole_disconnected_map():
    # two maps that share no edge: A = keyframes 0, 1, 2 at x = 0, 1, 2; B = 3, 4, 5, truly at x = 3, 4, 5 but
    # estimated 100 m away and turned 30 deg (tracking was lost between them). The loop 2 -> 3 measures the truth and
    # keyframe 3 has no covisible neighbour. Moving all of B with keyframe 3 satisfies every edge, so LM starts at
    # zero cost and takes no step; the true poses come out exactly
    truth = chain([0, 1, 2, 3, 4, 5])
    off = make_T(lie.exp_so3(np.r_[0, 0, np.radians(30)]), [100.0, -40.0, 5.0])
    Twc = truth.copy()
    Twc[3:] = off @ truth[3:]
    edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
    Z = system.inv_T(truth[2]) @ truth[3]
    X, h = system.correct_loop(Twc, Twc, edges, [(2, 3, Z)], 2, [], truth[3], 3)
    assert len(h["cost"]) == 1 and h["cost"][0] < 1e-20
    assert np.allclose(X, truth, atol=1e-9)


_OLD_RUN = """
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import revisits as rv
from slamfoundry import system
assert system.__file__.startswith(sys.argv[2]), system.__file__
K, b = rv.calib("06")
sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings())
for i in range(40):
    sl.step(*rv.image("06", i), k=i)
np.savez(sys.argv[3], T=sl.trajectory(), D=sl.M.D, kf=np.array(sl.kf_frame))
"""


@pytest.mark.skipif(not (_EXTRA / "kitti/06/image_0/000040.png").exists() or
                    not (_EXTRA / "ch16_cache/voc_euroc.npz").exists(), reason="KITTI 06 or chapter 16's cache missing")
def test_newest_policy_is_the_code_before_a9a7953(tmp_path, monkeypatch):
    # descriptor_policy="newest" must be slamfoundry/system.py at a9a7953^ (tracking overwrote descriptors, no
    # representative), bit for bit: 40 frames of KITTI 06, default Settings (no loop closes this early, so the merge
    # case of correct_loop, also new in a9a7953, is not reached). The old code runs from git archive, PYTHONPATH
    import subprocess
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", "a9a7953^:slamkit/system.py"], capture_output=True).returncode:
        pytest.skip("the old commit is not here: a clone with --depth 1, or no repository")
    old = tmp_path / "old"
    (old / "slamfoundry").mkdir(parents=True)              # the library had its former name in that commit
    subprocess.run(f"git -C {root} archive a9a7953^:slamkit/ | tar -x -C {old / 'slamfoundry'}", shell=True, check=True)
    ch16 = root / "chapters" / "16-keyframe-slam"
    env = dict(os.environ, PYTHONPATH=str(old))
    subprocess.run([sys.executable, "-c", _OLD_RUN, str(ch16), str(old), str(tmp_path / "old.npz")], cwd=tmp_path,
                   env=env, check=True)
    ref = np.load(tmp_path / "old.npz")
    monkeypatch.syspath_prepend(str(ch16))
    rv = pytest.importorskip("revisits", reason="the course is not here")
    K, b = rv.calib("06")

    def run(pol):
        sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings(descriptor_policy=pol))
        for i in range(40):
            sl.step(*rv.image("06", i), k=i)
        return sl.trajectory(), sl.M.D, np.array(sl.kf_frame)

    with _native.off():                                    # the old commit has NumPy code only: compare like with like
        out = {pol: run(pol) for pol in ("newest", "representative")}
    T, D, kf = out["newest"]
    assert np.array_equal(kf, ref["kf"]) and np.array_equal(D, ref["D"]) and np.array_equal(T, ref["T"])
    # The compiled kernels round differently: the same decisions, and positions within the 1e-6 m that
    # docs/native-kernels.md allows a kernel
    Tk, Dk, kfk = run("newest")
    assert np.array_equal(kfk, kf) and np.array_equal(Dk, D) and np.abs(Tk - T)[:, :3, 3].max() <= 1e-6
    assert not np.array_equal(out["representative"][1], D[:len(out["representative"][1])])   # the run tells them apart


def test_a_long_loop_is_closed_all_the_way():
    """300 keyframes on a circle whose heading drifts, one loop edge: the correction must reach the far side of the
    chain within the iteration cap. Reference: GTSAM on the same graph. With the damping starting at 1e-3, twenty
    iterations ended before the solve had arrived."""
    rng, n = np.random.default_rng(0), 300
    step = lie.SE3.exp(np.r_[1, 0, 0, 0, 0, 2 * np.pi / n])
    true, drift = [np.eye(4)], [np.eye(4)]
    for _ in range(n - 1):
        true.append(true[-1] @ step)
        drift.append(drift[-1] @ step @ lie.SE3.exp(np.r_[rng.normal(0, 0.02, 3), 0, 0, np.radians(0.5) * (0.5 + rng.normal())]))
    true, drift = np.array(true), np.array(drift)
    edges = [(i, i + k) for k in (1, 2) for i in range(n - k)]
    X, h = system.correct_loop(drift, drift, edges, [(0, n - 1, true[-1])], 0, list(range(n - 6, n - 1)), true[-1], n - 1)
    assert h["converged"]
    G, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for i, j, Z in [(i, j, system.inv_T(drift[i]) @ drift[j]) for i, j in edges] + [(0, n - 1, true[-1])]:
        G.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), gtsam.noiseModel.Unit.Create(6)))
    G.add(gtsam.NonlinearEqualityPose3(0, gtsam.Pose3()))
    for i, T in enumerate(drift):
        v.insert(i, gtsam.Pose3(T))
    prm = gtsam.LevenbergMarquardtParams()
    prm.setMaxIterations(500)
    prm.setRelativeErrorTol(1e-14)
    prm.setAbsoluteErrorTol(1e-14)
    ref = gtsam.LevenbergMarquardtOptimizer(G, v, prm).optimize()
    assert max(np.linalg.norm(X[i, :3, 3] - ref.atPose3(i).translation()) for i in range(n)) < 1e-3


def _lane(scale=1.0):
    """Sixty keyframes along x, 1 m apart, exact odometry, and two loops back to the start that contradict each other: from
    keyframe 59, exact, and from 55, half a metre to the side."""
    Twc = np.array([make_T(np.eye(3), [scale * x, 0, 0]) for x in range(60)])
    side = make_T(np.eye(3), [scale * 55, scale * 0.5, 0])
    return Twc, [(i, i + 1) for i in range(59)], [(0, 59, Twc[59]), (0, 55, side)]


def test_loops_that_disagree_do_not_turn_the_map():
    # If the chain could not turn, its edges would be springs in a row, and keyframe 55 would hang between the wrong loop (one
    # spring), the 4 edges and the loop of 59 (five in a row) and the 55 edges back to the start: 0.5 / (1 + 1/5 + 1/55) = 0.410 m.
    # With identity information a turn costs almost nothing beside metres, and the map swings further than any loop asks for.
    Twc, edges, loops = _lane()
    off = {}
    for depth in (1.0, 15.0):
        X, h = system.correct_loop(Twc, Twc, edges, loops, 0, [], Twc[55] @ make_T(np.eye(3), [0, 0.5, 0]), 55, depth=depth)
        assert h["converged"]
        off[depth] = np.abs(X[:, 1, 3]).max()
    assert abs(off[15.0] - 0.5 / (1 + 1 / 5 + 1 / 55)) < 0.01, off
    assert off[1.0] > 0.6, off


def test_the_map_does_not_depend_on_the_unit_of_length():
    # The same places written in centimetres must give the same map. Identity information fails this: it adds metres to radians.
    def solve(scale, depth):
        Twc, edges, loops = _lane(scale)
        return system.correct_loop(Twc, Twc, edges, loops, 0, [], loops[1][2], 55, iters=200, depth=depth)[0][:, :3, 3] / scale
    assert np.abs(solve(1.0, 15.0) - solve(100.0, 1500.0)).max() < 1e-6
    assert np.abs(solve(1.0, 1.0) - solve(100.0, 1.0)).max() > 1e-2


def test_a_loop_needs_verifications_that_agree(monkeypatch):
    """Three keyframes in a row recognise the same place. With one pose for the place the loop closes at the third; when the
    third pose is 1.35 m off, as on EuRoC MH_03 from frame 6, it does not, and the count starts again."""
    def attempt(shifts, **kw):
        slam = system.KeyframeSLAM(np.eye(3), 0.1, None, system.Settings(cooldown=10, theta_score=30, **kw))
        n, closed = 60, []
        slam.kfT = [make_T(np.eye(3), [-0.1 * i, 0, 0]) for i in range(n)]
        slam.culled, slam.bow, slam.kf_frame, slam.last_loop = [False] * n, np.ones((n, 4)), list(range(n)), -99
        slam.voc = place.Vocabulary(np.zeros((1, 32), np.uint8))
        monkeypatch.setattr(slam, "_scene_depth", lambda: 5.0)
        monkeypatch.setattr(slam, "close", lambda k, *a: closed.append(k))
        w = np.r_[np.zeros(40), np.full(n - 41, 50)]                     # shared points with the recent keyframes only
        for k, dx in zip(range(n - len(shifts), n), shifts):
            truth = slam.kfT[k] @ make_T(np.eye(3), [0.3 + dx, 0, 0])    # the loop moves the map by 0.3 m, plus this error
            monkeypatch.setattr(slam, "_verify", lambda *a, T=truth: (T, 60, 5, None, None))
            slam._loop(k, np.resize(w[-k:], k) if k < n - 1 else w, None, None, None)
        return closed
    assert attempt([0, 0.05, 0]) == [59]
    assert attempt([0, 0, 1.35]) == []
    assert attempt([0, 0, 1.35], loop_agree=np.inf) == [59]              # not compared: the wrong pose closes the loop


# ---------------------------------------------------------------- the file of a map, and finding an image in it

def _room(seed=0, n=1500):
    """A scene of its own: points with random descriptors, and a camera that sees them without error."""
    rng = np.random.default_rng(seed)
    X, D = rng.uniform([-6, -4, 6], [6, 4, 20], (n, 3)), rng.integers(0, 256, (n, 32), np.uint8)

    def look(T_wc):
        Y = (np.c_[X, np.ones(n)] @ system.inv_T(T_wc).T)[:, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = Y[:, :2] / Y[:, 2:] * 400 + [320, 240]
        ok = np.flatnonzero((Y[:, 2] > 1) & (u >= 0).all(1) & (u < [640, 480]).all(1))
        return u[ok], D[ok], np.zeros(len(ok), int), Y[ok, 2]
    return look, D


@pytest.fixture
def drive(monkeypatch):
    """Runs KeyframeSLAM over views of a scene, given as poses T_WC; the images are blank. Keyframe 2 is culled by hand and a loop is
    entered by hand, so that every array of the file has rows."""
    look, D = _room()
    now = []

    def see(T_wc, look=look):
        now[:] = look(T_wc)
        return np.zeros((480, 640), np.uint8)

    monkeypatch.setattr(system.vo, "orb_features", lambda *a: tuple(now[:3]))
    monkeypatch.setattr(system.vo, "stereo", lambda *a: (np.arange(len(now[3])), now[3], 400 * 0.5 / now[3]))
    s = system.KeyframeSLAM(np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]]), 0.5, place.Vocabulary(D, 5, 3),
                            system.Settings(rule="every", cull_ratio=1.0, loop_agree=np.inf), row_offset=0.0)
    path = [make_T(lie.exp_so3(np.r_[0, 0.01 * k, 0]), [0.1 * k, 0, 0.05 * k]) for k in range(20)]
    for T in path[:12]:
        s.step(see(T), IM)
    s._cull(2)
    s.loops.append((0, 11, system.inv_T(path[0]) @ path[11]))
    s.pending = (3, 1, 0, path[1])
    return s, see, path


def _state(s, left_out=("log", "image", "events", "closures", "snaps", "snap_every", "timing")):
    """Everything in a KeyframeSLAM but what save() names as left out, growing arrays cut to what is in use. The
    vocabulary's _table is made from its children and centres when it is first needed."""
    d, n = {k: v for k, v in vars(s).items() if k not in left_out}, s.ob.n
    d["ob"] = {k: v[:n] if isinstance(v, np.ndarray) else v for k, v in vars(s.ob).items()}
    d["obD"], d["bow"], d["voc"], d["M"] = s.obD[:n], s.bow[:len(s.kfT)], s.voc and {k: v for k, v in vars(s.voc).items() if k != "_table"}, vars(s.M)
    return d


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, np.ndarray) and a.ndim:
        return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    return a == b


def test_a_loaded_map_goes_on_as_if_never_stopped(drive, tmp_path):
    # the run that was never saved is the reference. A new attribute that save() forgets fails here
    s, see, path = drive
    f = tmp_path / "room"                                                        # np.savez alone would write room.npz
    s.save(f)
    r = system.KeyframeSLAM.load(f)
    assert [p.name for p in tmp_path.iterdir()] == ["room"]
    assert [k for k, v in _state(s).items() if not _same(v, _state(r)[k])] == []
    assert np.array_equal(s.trajectory(), r.trajectory())
    for T in path[12:]:
        s.step(see(T), IM), r.step(see(T), IM)
        assert np.array_equal(s.T_cw, r.T_cw)
    a, b = _state(s), _state(r)
    a["ba_stats"], b["ba_stats"] = np.array(a["ba_stats"])[:, :4], np.array(b["ba_stats"])[:, :4]      # the fifth is a time
    assert [k for k in a if not _same(a[k], b[k])] == []


def test_a_map_without_vocabulary_is_saved_but_cannot_be_asked(drive, tmp_path):
    s, see, path = drive
    s.voc = None
    s.save(tmp_path / "m.npz")
    r = system.KeyframeSLAM.load(tmp_path / "m.npz")
    r.step(see(path[12]), IM)
    assert np.allclose(r.trajectory()[-1], path[12], atol=1e-6)
    with pytest.raises(ValueError, match="vocabulary"):
        r.localise(see(path[0]))
    with pytest.raises(ValueError, match="empty"):
        system.KeyframeSLAM(np.eye(3), 0.5, None).save(tmp_path / "m.npz")


def test_localise_finds_the_place_and_leaves_the_map_alone(drive, tmp_path):
    # the camera is exact, so its true pose is the answer: between the keyframes, 0.3 m aside and turned by 3 deg
    s, see, path = drive
    before = pickle.dumps(_state(s))
    T = path[5] @ make_T(lie.exp_so3(np.r_[0.03, -0.04, 0]), [0.2, 0.2, -0.1])
    X, n, piece = s.localise(see(T))
    assert np.abs(X - T).max() < 1e-6 and n >= 50 and piece == 0
    assert s.localise(see(np.eye(4), _room(seed=1)[0])) == (None, 0, None)             # another room
    assert s.localise(see(make_T(np.eye(3), [0, 0, 100.0]))) == (None, 0, None)        # an image without a feature
    assert pickle.dumps(_state(s)) == before
    for wrong in (np.zeros((376, 1241), np.uint8), np.zeros((480, 640, 3), np.uint8)):
        with pytest.raises(ValueError, match=r"map was made from images of \(480, 640\)"):
            s.localise(wrong)
        with pytest.raises(ValueError, match=r"map was made from images of \(480, 640\)"):
            s.step(wrong, wrong)


def test_a_file_that_is_no_whole_map_is_refused_by_name(drive, tmp_path):
    s, _, _ = drive
    f, x = tmp_path / "m.npz", tmp_path / "x.npz"
    s.save(f)
    raw, a = f.read_bytes(), dict(np.load(f))

    def refused(why):
        with pytest.raises(ValueError, match=f"x.npz.*{why}"):
            system.KeyframeSLAM.load(x)
    with pytest.raises(FileNotFoundError):
        system.KeyframeSLAM.load(tmp_path / "none")
    for part in (b"", b"text", raw[:len(raw) // 2], raw[:-30], pickle.dumps(a)):
        x.write_bytes(part)
        refused("damaged")
    np.savez(x, a=np.zeros(3))
    refused("not a map")
    rng = np.random.default_rng(0)
    for at in rng.integers(0, len(raw), 100):                                    # one wrong bit: refused, or a bit that no array uses
        y = bytearray(raw)
        y[at] ^= 1 << rng.integers(8)
        x.write_bytes(y)
        try:
            assert _same(_state(s), _state(system.KeyframeSLAM.load(x))), at
        except ValueError as e:
            assert "x.npz" in str(e)
    # whole files whose numbers do not fit together. An index outside the map would be followed by compiled code
    far, nan, culled = a["obs_point"].copy(), a["point_X"].copy(), a["culled"][:, ::-1]
    far[7], nan[3, 1] = len(a["point_X"]), np.nan
    for change, why in ((dict(format=np.array(2)), "format 2"), (dict(obs_point=far), "obs_point points outside"),
                        (dict(point_X=nan), "point_X is not finite"), (dict(point_X=a["point_X"][:-1]), "point_desc"),
                        (dict(kf_T_cw=a["kf_T_cw"].astype("f4")), "kf_T_cw is float32"), (dict(culled=culled), "culled"),
                        (dict(voc_edge=a["voc_edge"][1:]), "voc_edge"), (dict(kf_obs=a["kf_obs"][::-1]), "kf_obs"),
                        (dict(meta=np.array("{}")), "settings"), (dict(point_kf=np.array([None])), "damaged")):
        np.savez(x, **{**a, **change})
        refused(why)
    np.savez(x, **{k: v for k, v in a.items() if k != "loop_Z"})
    refused("loop_Z")


def test_saving_that_fails_keeps_the_old_file(drive, tmp_path, monkeypatch):
    s, _, _ = drive
    f = tmp_path / "m.npz"
    s.save(f)
    old = f.read_bytes()

    def full(out, **a):
        out.write(b"half")
        raise OSError("no space left on device")
    monkeypatch.setattr(system.np, "savez_compressed", full)
    with pytest.raises(OSError):
        s.save(f)
    assert f.read_bytes() == old


def test_the_two_thread_model_is_loaded_with_its_own_arguments(drive, tmp_path):
    s, _, _ = drive
    s.save(tmp_path / "m.npz")
    r = profile.TwoThreadModel.load(tmp_path / "m.npz", period=0.05)
    assert type(r) is profile.TwoThreadModel and r.period == 0.05 and np.array_equal(r.M.X, s.M.X)


@pytest.mark.parametrize("compiled", [True, False])
def test_a_covered_lens_does_not_end_the_run(drive, compiled):
    """Longer in the dark than the window of the local adjustment and its lookback (10 + 40 keyframes), then a known place again."""
    s, see, path = drive
    with nullcontext() if compiled else _native.off():
        for _ in range(60):
            s.step(see(make_T(np.eye(3), [0, 0, 100.0])), IM)
        assert s.st["lost"][-60:] == [True] * 60
        for T in (path[5], path[6]):
            s.step(see(T), IM)
            assert np.abs(s.trajectory()[-1] - T).max() < 1e-6
        assert s.st["lost"][-2:] == [False, False] and s.parent.count(-1) == 1


# ---------------------------------------------------------------- a loss, and a map in several pieces

DARK = make_T(np.eye(3), [0, 0, 100.0])                                          # from here no point is seen


def test_lost_frames_add_nothing_to_the_map(drive):
    """On KITTI 00 sixty black images made sixty empty keyframes. Four dark frames, then the camera is back where the tracker left it:
    the map is found again by tracking, and nothing of the dark is in it."""
    s, see, path = drive
    n = len(s.kfT)
    for _ in range(4):
        s.step(see(DARK), IM)
    assert len(s.kfT) == n and s.st["lost"][-4:] == [True] * 4 and s.st["keyframe"][-4:] == [False] * 4
    s.step(see(path[11]), IM)
    assert not s.st["lost"][-1] and not s.st["reloc"][-1] and np.abs(s.trajectory()[-1] - path[11]).max() < 1e-6
    assert np.array_equal(s.v, np.eye(4))                                        # no motion is known across the dark
    s.step(see(path[12]), IM)
    assert np.abs(s.trajectory()[-1] - path[12]).max() < 1e-6


def test_a_new_piece_waits_and_needs_a_frame_with_points(drive):
    """Another room: its first five frames could still be a disturbance, the sixth starts a piece. In the dark none ever starts."""
    s, see, path = drive
    n, other = len(s.kfT), _room(seed=1)[0]
    for T in path[:5]:
        s.step(see(T, other), IM)
    assert len(s.kfT) == n and s.parent.count(-1) == 1
    s.step(see(path[5], other), IM)
    assert len(s.kfT) == n + 1 and s.parent[-1] == -1 and s.st["lost"][-1] and s.st["keyframe"][-1]
    s.step(see(path[6], other), IM)
    assert not s.st["lost"][-1] and s.parent.count(-1) == 2
    for _ in range(30):
        s.step(see(DARK), IM)
    assert s.parent.count(-1) == 2 and len(s.kfT) == n + 2


@pytest.fixture
def two_rooms(drive):
    """Twelve frames in one room, dark, and ten in another: a map in two pieces. The second begins at the predicted pose, one
    step of the last motion beyond path[11] and standing still from there, which is where path[0] of the other room comes to lie. n_local is so small that the map holds older keyframes."""
    s, see, path = drive
    s.cfg = s.cfg._replace(n_local=2, grace=2)
    s.M.n_local, other = 2, _room(seed=1)[0]
    for T in [DARK] * 2 + path[:10]:
        s.step(see(T, other), IM)
    return s, see, path, other, path[11] @ system.inv_T(path[10]) @ path[11] @ system.inv_T(path[0])


def test_health_follows_a_loss_and_a_new_piece(drive):
    """Twelve good frames, five dark ones, then another room: its first frame begins piece 12, named by its keyframe."""
    s, see, path = drive
    assert s.health() == ("ok", 0, "")
    for _ in range(5):
        s.step(see(DARK), IM)
        assert s.health()[:2] == ("lost", 0) and "prediction" in s.health().why
    n, other = len(s.kfT), _room(seed=1)[0]
    for T, why in ((path[0], "a new piece of the map starts here"), (path[1], "")):
        s.step(see(T, other), IM)
        assert s.health() == ("ok", n, why)
    assert system.KeyframeSLAM(s.K, s.b, None).health() == ("lost", 0, "no frame yet")


def test_every_pose_carries_its_piece(two_rooms, tmp_path):
    s, see, path, other, move = two_rooms
    s.save(tmp_path / "m.npz")
    for m in (s, system.KeyframeSLAM.load(tmp_path / "m.npz")):
        assert m.pieces().tolist() == [0] * 12 + [-1] * 2 + [12] * 10 and m.kf_pieces().tolist() == [0] * 12 + [12] * 10
        A, B = m.trajectory(0), m.trajectory(12)
        assert np.abs(A[:12] - path[:12]).max() < 1e-6 and np.isfinite(A[:14]).all() and np.isnan(A[14:]).all()
        assert np.abs(B[14:] - move @ np.array(path[:10])).max() < 1e-6 and np.isnan(B[:14]).all()
        with pytest.warns(UserWarning, match="2 pieces"):
            assert np.array_equal(m.trajectory(), A, equal_nan=True)             # the larger one
        with pytest.raises(ValueError, match=r"no piece 5, only \[0, 12\]"):
            m.trajectory(5)
        for look, T, name in ((_room()[0], path[4], 0), (other, move @ path[4], 12)):
            X, n, piece = m.localise(see(path[4], look))
            assert piece == name and np.abs(X - T).max() < 1e-6
        assert m.stats()["piece"].tolist() == m.pieces().tolist()
    z = np.load(tmp_path / "m.npz")
    assert np.array_equal(z["kf_piece"], s.kf_pieces()) and np.array_equal(z["frame_piece"], s.pieces())


def test_a_place_in_an_older_piece_takes_the_camera_back_to_it(two_rooms):
    s, see, path, other, _ = two_rooms
    n = len(s.kfT)
    s.step(see(path[5]), IM)                                                   # the first room again
    assert s.st["reloc"][-1] and s.kf_pieces()[-1] == 0 and s.parent[-1] <= 5
    assert not np.isin(s._local(), np.flatnonzero((s.M.kf > 12) & (s.M.kf <= n))).any()
    for T in path[6:9]:
        s.step(see(T), IM)
    assert s.st["lost"][-4:] == [False] * 4 and np.abs(s.trajectory(0)[-4:] - path[5:9]).max() < 1e-6
    # neighbours by number, in different pieces: the last keyframes of the second room do not serve to verify a place in the first
    seen = []
    s._kf_points = lambda ks: seen.append(list(ks)) or (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 32), np.uint8))
    s._verify([11, 12, n], np.zeros((0, 2)), np.zeros((0, 32), np.uint8), np.zeros(0, int))
    assert seen == [[9, 10, 11], [12, 13, 14], [n, n + 1, n + 2]]


def test_the_loop_search_leaves_out_only_the_own_piece(two_rooms, monkeypatch):
    # the last keyframes of the other piece can hold the place that joins the two
    s, see, path, other, _ = two_rooms
    s.cfg, asked, k = s.cfg._replace(n_local=30, theta_score=1, theta_conn=0.5), [], len(s.kfT) - 1
    s.bow[:] = 1.0
    monkeypatch.setattr(s, "_verify", lambda cands, *a: asked.extend(cands))
    s.cfg, s.last_loop = s.cfg._replace(n_cand=99), -99
    s._loop(k, s._weights(k), None, None, None)
    assert sorted(asked) == [c for c in range(12) if c != 2]                     # 2 is culled


@pytest.mark.filterwarnings("error")
def test_a_loop_makes_two_pieces_one(two_rooms, tmp_path):
    """The loop says where the last keyframe of the second piece lies in the first. The whole piece moves there, and from then on, in the file
    too, there is one piece and one world. A later loss makes a second one again."""
    s, see, path, other, move = two_rooms
    k, there = len(s.kfT) - 1, make_T(lie.exp_so3(np.r_[0, 0.7, 0]), [3.0, 1.0, -2.0])          # where path[9] of the second room is in the first
    s.loops.clear()                                                                       # the one entered by hand contradicts nothing here
    s.close(k, 5, system.inv_T(there), 60)
    s.save(tmp_path / "m.npz")
    for m in (s, system.KeyframeSLAM.load(tmp_path / "m.npz")):
        assert not m.kf_pieces().any() and set(m.pieces()) == {-1, 0}
        T = m.trajectory()                                                                # a warning would be an error here
        assert np.abs(T[:12] - path[:12]).max() < 1e-6
        assert np.abs(T[14:] - there @ system.inv_T(path[9]) @ np.array(path[:10])).max() < 1e-6
    for T in [DARK] * 2 + path[:2]:
        s.step(see(T, _room(seed=2)[0]), IM)
    assert s.pieces()[-5:].tolist() == [0, -1, -1, k + 1, k + 1]


def test_maps_saved_before_the_pieces_had_names_still_load(two_rooms, tmp_path):
    s = two_rooms[0]
    s.save(tmp_path / "m.npz")
    a = dict(np.load(tmp_path / "m.npz"))
    meta = json.loads(str(a["meta"]))
    del a["kf_piece"], a["frame_piece"], meta["settings"]["grace"], meta["settings"]["min_seed"]
    np.savez(tmp_path / "old.npz", **{**a, "meta": np.array(json.dumps(meta))})
    r = system.KeyframeSLAM.load(tmp_path / "old.npz")
    assert np.array_equal(r.pieces(), s.pieces()) and r.cfg.min_seed == system.Settings().min_seed


def test_a_dark_first_image_does_not_spoil_the_row_offset(drive, monkeypatch):
    # the offset is measured once, on the first pair. A pair without a match gives NaN, and every later stereo match failed with it
    s, see, path = drive
    monkeypatch.setattr(system.vo, "stereo_row_offset", lambda *a: 0.25 if len(s.vo_now()) else float("nan"), raising=False)
    s = system.KeyframeSLAM(s.K, s.b, s.voc, s.cfg)
    s.vo_now = lambda: system.vo.orb_features()[0]
    for T in [DARK] * 7 + path[:3]:
        s.step(see(T), IM)
    assert s.row_offset == 0.25 and len(s.M.X) and s.st["lost"][-2:] == [False, False]


def _second_map(s, see, look, start, path):
    """Another run of the same camera, which begins at `start` in the room."""
    o = system.KeyframeSLAM(s.K, s.b, s.voc, s.cfg, row_offset=0.0)
    for T in path:
        o.step(see(start @ T, look), IM)
    return o


def test_two_maps_of_one_room_become_one(drive, tmp_path):
    """The camera is exact, so the second map lies where its run began. Both go through their files, as two sessions would."""
    s, see, path = drive
    start = make_T(lie.exp_so3(np.r_[0.02, 0.05, -0.03]), [0.4, -0.2, 0.3])
    o = _second_map(s, see, _room()[0], start, path[:8])
    s.save(tmp_path / "a.npz"), o.save(tmp_path / "b.npz")
    s, o = (system.KeyframeSLAM.load(tmp_path / f) for f in ("a.npz", "b.npz"))
    before = pickle.dumps(_state(o))
    assert s.join(o) == 8
    assert pickle.dumps(_state(o)) == before
    T, want = s.trajectory(), [*path[:12], *(start @ q for q in path[:8])]
    assert not s.kf_pieces().any() and np.abs(T - want).max() < 1e-6
    s.save(tmp_path / "ab.npz")                                                  # the file checks that all arrays fit together
    for m in (s, system.KeyframeSLAM.load(tmp_path / "ab.npz")):
        X, n, piece = m.localise(see(start @ path[4]))
        assert np.abs(X - start @ path[4]).max() < 1e-6 and piece == 0
        m.step(see(start @ path[8]), IM)                                       # the run goes on where the second one ended
        assert not m.st["lost"][-1] and np.abs(m.trajectory()[-1] - start @ path[8]).max() < 1e-6


def test_join_keeps_a_piece_that_it_does_not_find(two_rooms):
    # the second map has two pieces, the first room and a third one: only the first room is known here
    s, see, path, other, _ = two_rooms
    o = _second_map(s, see, _room()[0], path[2], path[:6])
    for T in path[:6]:
        o.step(see(T, _room(seed=2)[0]), IM)
    assert np.unique(o.kf_pieces()).tolist() == [0, 6] and s.join(o) >= 3
    assert np.unique(s.kf_pieces()).tolist() == [0, 12, 28]                      # 22 keyframes were here, and 6 are in the first piece of o
    assert np.abs(s.trajectory(0)[24:30] - path[2] @ np.array(path[:6])).max() < 1e-6


def test_maps_that_do_not_belong_together_are_not_joined(drive):
    s, see, path = drive
    before = pickle.dumps(_state(s))
    assert s.join(_second_map(s, see, _room(seed=1)[0], np.eye(4), path[:8])) == 0
    assert s.join(_second_map(s, see, _room()[0], np.eye(4), path[:2])) == 0     # two keyframes are fewer than n_consistent
    o = _second_map(s, see, _room()[0], np.eye(4), path[:8])
    for name, x in (("K", s.K * 1.01), ("b", 0.4), ("shape", (376, 1241))):
        keep = getattr(o, name)
        setattr(o, name, x)
        with pytest.raises(ValueError, match="one camera"):
            s.join(o)
        setattr(o, name, keep)
    with pytest.raises(ValueError, match="one camera"):
        s.join(s)
    o.voc = place.Vocabulary(_room(seed=3)[1], 5, 3)
    with pytest.raises(ValueError, match="same vocabulary"):
        s.join(o)
    assert pickle.dumps(_state(s)) == before


def test_hits_that_disagree_do_not_join(drive, monkeypatch):
    # every keyframe is found, but no two put the other map in the same place, as wrong matches in repeated structure would
    s, see, path = drive
    s.cfg = s.cfg._replace(loop_agree=0.1)
    o, found = _second_map(s, see, _room()[0], np.eye(4), path[:8]), []
    find = s._find
    def wrong(*a):
        r = find(*a)
        found.append(r)
        return (make_T(np.eye(3), [5.0 * len(found), 0, 0]) @ r[0], *r[1:])
    monkeypatch.setattr(s, "_find", wrong)
    assert s.join(o) == 0 and len(found) == 8 and all(r is not None for r in found)


# ---------------------------------------------------------------- another place recogniser, and depth images

class Seen:
    """A place recogniser that looks at the image alone. Its vector is the camera's position, which the test writes into the first
    pixels, and its score is minus the distance: every score is below zero, and the best is the nearest keyframe."""
    W = 3

    def describe(self, image, desc):
        return image.ravel()[:3].astype(float)

    def scores(self, v, V):
        return -np.linalg.norm(V - v, axis=1)


def test_a_place_recogniser_of_ones_own(drive, tmp_path):
    s, see, path = drive
    s = system.KeyframeSLAM(s.K, s.b, Seen(), s.cfg, row_offset=0.0)

    def at(k, T=None):
        im = see(path[k] if T is None else T).copy()
        im.ravel()[:3] = k, 0, 0
        return im
    for k in range(12):
        s.step(at(k), IM)
    asked = []
    s._verify = lambda c, *a: asked.append(np.asarray(c).tolist()) or system.KeyframeSLAM._verify(s, c, *a)
    s._cull(4)                                                                   # its score, the best, must not be taken
    X, n, piece = s.localise(at(4))
    assert sorted(asked[0][:2]) == [3, 5] and np.abs(X - path[4]).max() < 1e-6
    s.save(tmp_path / "m.npz")
    r = system.KeyframeSLAM.load(tmp_path / "m.npz", voc=Seen())
    assert np.array_equal(r.localise(at(4))[0], X) and np.array_equal(r.bow[:12], s.bow[:12])
    with pytest.raises(ValueError, match="give it as voc"):
        system.KeyframeSLAM.load(tmp_path / "m.npz")
    longer = Seen()
    longer.W = 4
    with pytest.raises(ValueError, match="3 numbers, this one gives 4"):
        system.KeyframeSLAM.load(tmp_path / "m.npz", voc=longer)
    with pytest.raises(ValueError, match="same vocabulary"):
        s.join(r)
    r.voc = s.voc
    assert s.join(r) == 11


def test_a_file_with_a_vocabulary_takes_no_other(drive, tmp_path):
    drive[0].save(tmp_path / "m.npz")
    with pytest.raises(ValueError, match="leave voc out"):
        system.KeyframeSLAM.load(tmp_path / "m.npz", voc=Seen())


def test_a_vocabulary_has_a_file_of_its_own(tmp_path):
    D = _room()[1]
    v, f, x = place.Vocabulary(D, 5, 3), tmp_path / "v", tmp_path / "x"
    v.save(f)
    r = place.Vocabulary.load(f)
    assert [q.name for q in tmp_path.iterdir()] == ["v"]
    assert _same({k: q for k, q in vars(v).items() if k != "_table"}, vars(r)) and np.array_equal(v.transform(D[::7]), r.transform(D[::7]))
    a = dict(np.load(f))
    loop, word = a["voc_edge"].copy(), a["voc_word"].copy()
    loop[-1, 1], word[-1] = 0, v.W
    for change in (dict(voc_edge=loop), dict(voc_word=word), dict(voc_centre=a["voc_centre"][:, :8]), dict(voc_shape=np.array([5, 2])),
                   dict(voc_idf=np.full(v.W, np.nan)), dict(voc_idf=np.array([None]))):
        np.savez(tmp_path / "x.npz", **{**a, **change})
        with pytest.raises(ValueError, match="x.npz is not a vocabulary"):
            place.Vocabulary.load(tmp_path / "x.npz")
    x.write_bytes(f.read_bytes()[:-40])
    with pytest.raises(ValueError, match="x is not a vocabulary"):
        place.Vocabulary.load(x)
    with pytest.raises(FileNotFoundError):
        place.Vocabulary.load(tmp_path / "none")


def _with_depth(see, T):
    """The image at pose T and the scene's own depths at the pixels of its points."""
    im = see(T)
    u, d, o, z = _room()[0](T)
    D = np.full((480, 640), np.nan)
    px = np.rint(u).astype(int).clip(0, [639, 479])
    D[px[:, 1], px[:, 0]] = z
    once = np.unique(px @ [1, 640], return_counts=True, return_inverse=True)
    D[tuple(px[once[2][once[1]] > 1].T[::-1])] = 0                               # two points on one pixel: no depth
    return im, D


def test_depth_images_in_place_of_the_right_one(drive):
    """The scene's own depths, written at the pixels of its points, and a camera without error: the poses are the answer. A baseline
    twice as long, which only sets the weight of a depth, changes nothing here."""
    s, see, path = drive

    for b in (0.5, 1.0):
        m = system.KeyframeSLAM(s.K, b, s.voc, s.cfg)
        for T in path[:10]:
            im, D = _with_depth(see, T)
            m.step(im, depth=D)
        assert np.abs(m.trajectory() - path[:10]).max() < 1e-6 and m.row_offset is None and len(m.M.X) > 300
    for bad in (dict(), dict(imR=IM, depth=D), dict(depth=D[:-1])):
        with pytest.raises(ValueError, match="either the right image or a depth|depth image is"):
            m.step(im, **bad)
    assert m.i == 10


@pytest.mark.skipif(not (Path(os.environ.get("SLAM_KITTI", "/nonexistent")) / "00/image_1/001640.png").exists() or
                    not (_EXTRA / "ch16_cache/voc_euroc.npz").exists(), reason="KITTI 00 or chapter 16's cache missing")
def test_two_drives_down_one_street_are_joined(tmp_path, monkeypatch):
    """KITTI 00 comes back to frames 116 to 204 at 1564 to 1639. Three maps built apart: the street, its second visit and another street.
    Every loop edge that join makes is held against the poses, within chapter 16's bound for a relocalisation there (F1r3: 2.50 m, 2.28 deg,
    2.25 m of it the poses' own error); they were 0.85 to 1.15 m off. Where the second map begins, seen from the first frame of
    the drive, tests less: poses 0 to 13 are an interpolation, with steps of 0.86 m and a heading that turns evenly."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "chapters" / "16-keyframe-slam"))
    rv = pytest.importorskip("revisits", reason="the course is not here")
    (K, b), voc, G, maps = rv.calib("00"), rv.vocabulary(), rv.poses("00"), {}
    for name, frames in dict(street=range(110, 211), again=range(1560, 1641), elsewhere=range(800, 861)).items():
        s = system.KeyframeSLAM(K, b, voc)
        for i in frames:
            s.step(*rv.image("00", i))
        s.save(tmp_path / name)
        maps[name] = system.KeyframeSLAM.load(tmp_path / name)
    A, B, kf = maps["street"], maps["again"], len(maps["street"].kfT)
    T = A.trajectory()
    assert A.join(maps["elsewhere"]) == 0 and np.array_equal(A.trajectory(), T)
    n = A.join(B)
    assert n >= 3 and len(A.loops) == n and not A.kf_pieces().any() and len(A.trajectory()) == 101 + 81
    frame = np.r_[110 + np.array(A.kf_frame[:kf]), 1560 + np.array(B.kf_frame)]
    for i, j, Z in A.loops:
        E = system.inv_T(system.inv_T(G[frame[i]]) @ G[frame[j]]) @ Z
        assert np.linalg.norm(E[:3, 3]) <= 2.50 and np.degrees(np.linalg.norm(lie.log_so3(E[:3, :3]))) <= 2.28


def test_the_two_thread_model_takes_a_depth_image(drive):
    """A queue that accepts every keyframe changes nothing, so the poses are the answer, as for the system it models."""
    s, see, path = drive
    m = profile.TwoThreadModel(s.K, 0.5, s.voc, s.cfg, period=0.05, max_queue=10**9)
    for T in path[:10]:
        im, D = _with_depth(see, T)
        m.step(im, depth=D)
    assert np.abs(m.trajectory() - path[:10]).max() < 1e-6 and len(m.frame_times()) == 10
