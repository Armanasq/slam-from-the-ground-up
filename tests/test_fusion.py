"""Chapter 23 checks of slamkit.fusion against answers that do not come from slamkit: circle geometry, a known base
velocity, a batch least-squares smoother on a long chain, scipy's Riccati solver, and hand counts of gauge freedom."""
import numpy as np
import gtsam
from scipy.linalg import solve_continuous_are, solveh_banded
from slamkit import fusion

rng = np.random.default_rng(23)


def test_diff_drive_circle():
    # constant wheel travel per step: a circle of radius rad; one revolution (n steps of 2 pi / n) returns to the start
    b, rad, n = 1.6, 7.0, 1000
    dth = 2 * np.pi / n
    P = fusion.diff_drive(np.full(n, (rad + b / 2) * dth), np.full(n, (rad - b / 2) * dth), b)
    assert np.allclose(np.linalg.norm(P[:, :2] - [0.0, rad], axis=1), rad, atol=1e-9)
    assert np.allclose(P[-1, :2], 0.0, atol=1e-9) and np.isclose(P[-1, 2], 2 * np.pi)


def test_leg_velocity_recovers_known_base_motion():
    # planar two-link leg in the base x-z plane (joints about base y); foot fixed in the world; base translates at
    # v_w and pitches at w about y. The formula must return R^T v_w from joint angles alone.
    l1, l2, hip = 0.21, 0.23, np.array([0.19, 0.0, 0.0])
    foot_w, v_w, w = np.array([0.25, 0.0, -0.32]), np.array([0.4, 0.0, 0.05]), 0.3

    def Ry(a):
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

    def fk(q):   # foot in the base frame; angles measured from straight down, positive rotating -z toward +x
        return hip + np.array([l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]), 0.0,
                               -l1 * np.cos(q[0]) - l2 * np.cos(q[0] + q[1])])

    def jac(q):
        J = np.zeros((3, 2))
        J[0] = [l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1]), l2 * np.cos(q[0] + q[1])]
        J[2] = [l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]), l2 * np.sin(q[0] + q[1])]
        return J

    def ik(p):
        x, z = p[0] - hip[0], -(p[2] - hip[2])
        c2 = (x * x + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        q2 = -np.arccos(c2)
        q1 = np.arctan2(x, z) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
        return np.array([q1, q2])

    def q_at(t):
        R, tb = Ry(w * t), v_w * t
        return ik(R.T @ (foot_w - tb))

    t, h = 0.1, 1e-6
    q = q_at(t)
    assert np.allclose(fk(q), Ry(w * t).T @ (foot_w - v_w * t), atol=1e-12)
    qd = (q_at(t + h) - q_at(t - h)) / (2 * h)
    v_b = fusion.leg_body_velocity(np.array([0.0, w, 0.0]), fk(q), jac(q), qd)
    assert np.allclose(v_b, Ry(w * t).T @ v_w, atol=1e-6)


def _batch_smoother_var(q, r, fix_frames, K, want):
    """Smoother variances of a 1D random walk of K states (increment variance q) with fixes of variance r at
    fix_frames: entries `want` of the diagonal of the inverse of the tridiagonal information matrix, by banded solves."""
    diag = np.full(K, 2 / q)
    diag[[0, -1]] = 1 / q
    diag[np.asarray(fix_frames)] += 1 / r
    ab = np.vstack([np.r_[0.0, np.full(K - 1, -1 / q)], diag])       # upper form for solveh_banded
    out = []
    for i in want:
        e = np.zeros(K)
        e[i] = 1.0
        out.append(solveh_banded(ab, e)[i])
    return np.array(out)


def test_rw_fix_matches_batch_smoother():
    # the filter gain per fix is about 0.06 here, so edge effects decay over ~160 frames: use a chain of 20001
    q, r, N, K = 4e-4, 1.0, 10, 20001
    mid = 10000                                 # a fix node, far from both ends
    c = fusion.rw_fix(q, r, N)
    d = _batch_smoother_var(q, r, range(0, K, N), K, range(mid, mid + N))
    assert np.isclose(d[0], c["at_fix"], rtol=1e-6)
    assert np.isclose(d.mean(), c["mean"], rtol=1e-6)
    G = 60                                     # a gap: no fixes strictly between two nodes 60 frames apart
    fx = [k for k in range(0, K, N) if not (mid < k < mid + G)]
    dg = _batch_smoother_var(q, r, fx, K, [mid + G // 2])
    assert np.isclose(dg[0], fusion.smoother_gap(c["Pp"], q, G, G // 2), rtol=1e-6)


def test_lateral_steady_against_scipy_are():
    qc, Qa, R = 4e-4, 6.7e-7, 10.0
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    P = solve_continuous_are(A.T, np.array([[1.0], [0.0]]), np.diag([qc, Qa]), np.array([[R]]))
    c = fusion.lateral_steady(qc, Qa, R)
    assert np.allclose(P, [[c["p11"], c["p12"]], [c["p12"], c["p22"]]], rtol=1e-9)
    # with Qa = 0 the lateral channel is the 1-state one: smoother sqrt(qc R) / 2
    assert np.isclose(fusion.lateral_steady(qc, 0.0, R)["smooth"], np.sqrt(qc * R) / 2)


def test_lateral_smoother_against_discrete_batch():
    # the continuous smoother formula against a batch solve of the discrete chain with a fix every frame
    qc, Qa, r, K = 4e-4, 6.7e-7, 10.0, 1500
    n = 2 * K
    Y = np.zeros((n, n))
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Qi = np.linalg.inv(np.diag([qc, Qa]))
    for k in range(K - 1):
        B = np.hstack([-F, np.eye(2)])
        Y[2 * k:2 * k + 4, 2 * k:2 * k + 4] += B.T @ Qi @ B
    for k in range(K):
        Y[2 * k, 2 * k] += 1 / r
    var_y = np.linalg.inv(Y)[K, K]               # y of state K / 2, the middle of the chain
    c = fusion.lateral_steady(qc, Qa, r)
    assert abs(var_y / c["smooth"] - 1) < 0.03


def test_outage_and_drift_on_a_straight_line():
    # straight road, constant step v: lateral heading terms reduce to sums of squares that can be done by hand
    v, K, qc, sr = 0.8, 50, 4e-4, 1e-3
    p = np.zeros((K, 3))
    p[:, 2] = v * np.arange(K)
    hand = sr ** 2 * v ** 2 * np.array([sum(m * m for m in range(1, k)) for k in range(K)]) + 3 * qc * np.arange(K)
    assert np.allclose(fusion.drift_variance(p, qc, sr), hand, rtol=1e-12)
    lat, a1 = fusion.lateral_steady(qc, v ** 2 * sr ** 2, 10.0), 0.06
    D = v * np.arange(K)
    hand = (2 * a1 + lat["p11"] + lat["p22"] * D ** 2 / v ** 2 + 2 * lat["p12"] * D / v + hand)
    assert np.allclose(fusion.outage_variance(p, 0, qc, sr, a1, lat, v), hand, rtol=1e-12)


def _chain(n):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.arange(n) * 1.0
    T[:, 2, 3] = 0.1 * np.arange(n) ** 2     # a curved path, so three fixes are not collinear
    return T


def test_gauge_counts():
    # hand counts: relative factors leave the whole SE(3) free (6); one position fix leaves rotations about it (3);
    # two leave the rotation about the line through them (1); three non-collinear, or a full prior, leave none
    T = _chain(5)
    odo = fusion.noisy_odometry(T, 0.01, 0.001, rng)
    sig = gtsam.noiseModel.Diagonal.Sigmas(fusion.odo_sigmas(0.01, 0.001))
    v = gtsam.Values()
    for k, M in enumerate(fusion.dead_reckon(odo, T[0])):
        v.insert(k, gtsam.Pose3(M))
    for fix_frames, expect in [((), 6), ((2,), 3), ((0, 4), 1), ((0, 2, 4), 0)]:
        g = gtsam.NonlinearFactorGraph()
        for k in range(4):
            g.add(gtsam.BetweenFactorPose3(k, k + 1, odo[k], sig))
        for k in fix_frames:
            g.add(fusion.gnss_factor(k, T[k, :3, 3], 1.0))
        assert fusion.nullity(g, v)[0] == expect, fix_frames
    g, v0 = fusion.build_graph(odo, {}, fusion.odo_sigmas(0.01, 0.001), 1.0, T0=T[0])
    assert fusion.nullity(g, v0)[0] == 0


def test_gnss_factor_sees_translation_only():
    g = gtsam.NonlinearFactorGraph()
    g.add(fusion.gnss_factor(0, [1.0, 2.0, 3.0], 2.0))
    v = gtsam.Values()
    v.insert(0, gtsam.Pose3(gtsam.Rot3.Rz(0.7), gtsam.Point3(1.5, 2.0, 2.0)))
    assert np.isclose(g.error(v), 0.5 * (0.25 + 1.0) / 4.0)
    A, _ = g.linearize(v).jacobian()
    assert np.allclose(A[:, :3], 0.0)


def test_tight_factor_rank_and_null_direction():
    # three satellites in the x-z plane: the clock-free differences see x and z but not y
    e = np.radians(30)
    los = [[0, 0, 1.0], [np.cos(e), 0, np.sin(e)], [-np.cos(e), 0, np.sin(e)]]
    _, Lam = fusion.tight_factor(0, np.zeros(3), los, 1.0, rng)
    assert np.linalg.matrix_rank(Lam) == 2 and np.allclose(Lam @ [0, 1, 0], 0)
    assert np.isclose(Lam[0, 0], 1.5) and np.isclose(Lam[2, 2], 1 / 6) and np.isclose(Lam[0, 2], 0, atol=1e-12)


class GivenNoise:
    """In place of a random generator: the noise vector that the test chooses."""
    def __init__(self, n):
        self.n = np.asarray(n, float)

    def multivariate_normal(self, mean, cov):
        return self.n


def test_tight_factor_draws_the_error_it_claims():
    # six satellites: the fix is linear in the noise, z = G n, so its covariance G C G^T is exact without random draws.
    # Up to four satellites the weights cancel and an unweighted fix passes as well
    el, az = np.radians([20, 40, 60, 35, 70, 15]), np.radians([10, 120, 200, 300, 60, 250])
    u = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    G = np.array([fusion.tight_factor(0, np.zeros(3), u, 1.0, GivenNoise(e))[0].measurementIn() for e in np.eye(5)]).T
    Lam = fusion.tight_factor(0, np.zeros(3), u, 1.0, GivenNoise(np.zeros(5)))[1]
    assert np.allclose(G @ (np.eye(5) + 1) @ G.T, np.linalg.inv(Lam), rtol=1e-9, atol=1e-9)


def test_coloured_fixes_closed_form_against_exact_batch():
    # x_hat at one frame is a fixed weighted sum of the fixes, so its error variance is exact without random draws: the fix part
    # is w' C w with the true covariance C, and the odometry part is what the model reports minus its own fix part r_m w' w
    q, r, N, K, mid = 4e-4, 1.0, 10, 40001, 20000
    kf = np.arange(0, K, N)
    for tau, rm in ((300, 1.0), (30, 1.0), (300, 60.0)):
        unit = np.zeros(K)
        unit[mid] = 1.0
        diag = np.full(K, 2 / q)
        diag[[0, -1]] = 1 / q
        diag[::N] += 1 / rm
        col = solveh_banded(np.vstack([np.full(K, -1 / q), diag]), unit)
        w = col[::N] / rm
        C = r * np.exp(-np.abs(kf[:, None] - kf) / tau)
        exact = w @ C @ w + col[mid] - rm * w @ w
        true, rep = fusion.coloured_smoother(q, r, N, tau, rm)
        assert np.isclose(rep, col[mid], rtol=0.01) and np.isclose(true, exact, rtol=0.02 if tau > 100 else 0.05)
        z = np.random.default_rng(0).standard_normal((len(kf), 2))
        assert np.allclose(fusion.rw_smooth(z, q, rm, N, K)[mid], w @ z, atol=1e-9)
