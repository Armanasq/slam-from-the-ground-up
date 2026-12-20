"""Tests of slamkit.system against answers worked by hand (chapter 16) and against numerical differences."""
import numpy as np
from slamkit import lie, system
from slamkit.pose import make_T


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
