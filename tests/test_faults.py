"""slamkit.faults against hand answers: no dataset needed."""
import numpy as np
from scipy.stats import chi2

from slamkit import faults


def _flow(x, y, f):
    """eq-atlas-rotflow written out row by row (the module builds it vectorised)."""
    return f * np.array([[x * y, -(1 + x * x), y], [1 + y * y, -x * y, -x]])


def test_rotflow_is_the_flow_of_a_small_rotation():
    # a point at (x, y, 1) seen by a camera rotated by delta: X' = Exp(-delta) X; compare with J delta
    from slamkit.lie import exp_so3
    f, x, y, d = 458.0, 0.3, -0.2, np.array([1e-6, -2e-6, 3e-6])     # small: the flow is first order
    X = np.array([x, y, 1.0]) * 4.0
    Xn = exp_so3(-d) @ X
    du = f * (Xn[:2] / Xn[2] - X[:2] / X[2])
    assert np.allclose(du, _flow(x, y, f) @ d, rtol=1e-4, atol=1e-9)


def test_offset_estimate_recovers_an_exact_offset():
    rng = np.random.default_rng(0)
    n, d = 200, 0.0123
    w = rng.normal(0, 0.5, (n, 3))
    w_hp = faults.hp(w)
    a, B = [], []
    for k in range(n):
        pts = rng.uniform(-0.6, 0.6, (30, 2))
        J = np.array([_flow(x, y, 458.0) for x, y in pts])
        r = J @ (w_hp[k] * d)
        a.append(np.einsum("mij,mi->j", J, r)); B.append(np.einsum("mij,mik->jk", J, J))
    assert abs(faults.offset_estimate(np.array(a), np.array(B), w, skip=0) - d) < 1e-12


def test_hp_removes_a_constant_and_keeps_a_spike():
    x = np.full((20, 3), 2.0)
    assert np.allclose(faults.hp(x), 0)
    x[10] += 9.0
    assert np.isclose(faults.hp(x)[10, 0], 9.0 - 1.0)        # 9 spread over 9 samples


def test_loop_test_uses_the_chi2_bound():
    b = chi2.ppf(0.99, 6)
    assert list(faults.loop_test([b - 1e-6, b + 1e-6])) == [False, True]


def _fake_fe(n=50):
    ids = np.arange(40)
    z = np.c_[np.linspace(10, 740, 40), np.full(40, 240.0), np.linspace(5, 735, 40)]
    return {"tracks": [(0.1 * k, ids.copy(), z.copy()) for k in range(n)], "K": np.array([[458.0, 0, 376], [0, 458, 240],
            [0, 0, 1]]), "b": 0.11, "T_BC": np.eye(4)}


def test_dropped_stream_accounting():
    fe, imu = _fake_fe(200), (np.arange(0, 20, 0.005), np.zeros((4000, 3)), np.zeros((4000, 3)))
    cfg = faults.inject(faults.segment("X", 0, 200), "dropped", 0.6, seed=1)
    tr, _, _, info = faults.apply(cfg, fe, imu, None)
    gap = np.diff([t for t, _, _ in tr]).max()
    assert np.isclose(gap, 0.6, atol=1e-9) or np.isclose(gap, 0.7, atol=1e-9)
    assert len(tr) in (200 - 5, 200 - 6)
    assert tr[-1][1].min() >= 2 * faults.NEW_ID                      # tracks after the gap are new tracks


def test_k1_injection_moves_a_corner_point_radially_by_k1_r3():
    fe, imu = _fake_fe(3), (np.arange(0, 1, 0.005), np.zeros((200, 3)), np.zeros((200, 3)))
    cfg = faults.inject(faults.segment("X", 0, 3), "intrinsics", 0.02, seed=1)    # odd seed: k1
    tr, _, K, info = faults.apply(cfg, fe, imu, None)
    assert info["variant"] == "k1" and np.allclose(K, fe["K"])
    u0 = fe["tracks"][0][2][-1, 0]
    rn = (u0 - 376) / 458.0
    assert np.isclose(tr[0][2][-1, 0] - u0, 458.0 * 0.02 * rn**3)


def test_texture_keeps_only_the_strip_and_restarts_lost_tracks():
    fe, imu = _fake_fe(200), (np.arange(0, 20, 0.005), np.zeros((4000, 3)), np.zeros((4000, 3)))
    cfg = faults.inject(faults.segment("X", 0, 200), "texture", 0.25, seed=2)
    tr, _, _, info = faults.apply(cfg, fe, imu, None)
    k = info["k_on"]
    assert (tr[k][2][:, 0] < 0.25 * 752).all() and len(tr[k][1]) < 40
    after = tr[info["k_off"]][1]
    assert (after >= faults.NEW_ID).sum() == 40 - len(tr[k][1])


def test_diagnose_follows_the_rule_order():
    sig = {"gap": 1.0, "tracks_min": 0.9, "loop_max": 0.1, "outlier_max": 0.01, "ba_step": 0.1, "offset_ms": 1.0,
           "radial": 1.0, "imu_chi2": 10.0, "res_px": 0.3, "ms_p95": 50.0}
    model = faults.fit_thresholds([sig, {**sig, "offset_ms": 1.2}])
    assert faults.diagnose(sig, model) == "clean"
    assert faults.diagnose({**sig, "offset_ms": 9.0}, model) == "time_offset"
    assert faults.diagnose({**sig, "offset_ms": 9.0, "gap": 7.0}, model) == "dropped"
    assert faults.diagnose({**sig, "loop_max": 1.5}, model) == "false_loop"
