"""slamfoundry.spline against answers that do not come from slamfoundry: hand-derived matrices, closed-form motions,
scipy's BSpline, and central differences."""
import numpy as np
from scipy.interpolate import BSpline
from slamfoundry import spline
from slamfoundry.lie import exp_so3


def test_cumulative_matrix_cubic_by_hand():
    # B0 = (1-u)^3/6, B1 = (4 - 6u^2 + 3u^3)/6, B2 = (1 + 3u + 3u^2 - 3u^3)/6, B3 = u^3/6, then cumulative sums
    hand = np.array([[6, 0, 0, 0], [5, 3, -3, 1], [1, 3, 3, -2], [0, 0, 0, 1]]) / 6
    assert np.abs(spline.cumulative_matrix(4) - hand).max() < 1e-15


def test_first_row_is_unit_vector_and_partition_of_unity():
    u = np.linspace(0, 1, 11)
    for k in range(2, 7):
        Mt = spline.cumulative_matrix(k)
        assert np.abs(Mt[0] - np.eye(k)[0]).max() < 1e-13          # Sommer et al., eq. 20
        B = (u[:, None] ** np.arange(k)) @ spline.blending_matrix(k).T
        assert np.abs(B.sum(1) - 1).max() < 1e-13 and B.min() > -1e-15


def test_constant_rate_and_constant_velocity_are_exact():
    dt, w, v = 0.1, np.array([0.3, -1.2, 0.5]), np.array([1.0, 2.0, -0.5])
    j = np.arange(12)
    R = exp_so3(j[:, None] * dt * w)
    P = j[:, None] * dt * v
    t = np.linspace(0, (12 - 3) * dt - 1e-9, 200)
    _, wt, at = spline.so3_eval(R, 0.0, dt, t)
    _, vt, acc = spline.r3_eval(P, 0.0, dt, t)
    assert np.abs(wt - w).max() < 1e-12 and np.abs(at).max() < 1e-10
    assert np.abs(vt - v).max() < 1e-12 and np.abs(acc).max() < 1e-10


def test_r3_matches_scipy_bspline():
    rng = np.random.default_rng(1)
    N, dt, t0 = 20, 0.25, 3.0
    P = rng.standard_normal((N, 3))
    knots = t0 + (np.arange(N + 4) - 3) * dt              # segment i <-> control points i .. i+3
    b = BSpline(knots, P[:, 0], 3)
    t = np.linspace(t0, t0 + (N - 3) * dt - 1e-9, 500)
    p, v, a = spline.r3_eval(P, t0, dt, t)
    for mine, d in [(p, 0), (v, 1), (a, 2)]:
        ref = b.derivative(d)(t) if d else b(t)
        assert np.abs(mine[:, 0] - ref).max() < 1e-10 * max(1, np.abs(ref).max())


def test_so3_derivatives_match_central_differences():
    rng = np.random.default_rng(2)
    N, dt = 15, 0.2
    R = exp_so3(np.cumsum(rng.normal(0, 0.3, (N, 3)), 0))
    t = np.sort(rng.uniform(0.01, (N - 3) * dt - 0.01, 300))
    t = t[np.abs((t / dt) - np.round(t / dt)) * dt > 2e-3]          # keep away from knots
    h = 1e-5
    Rp, wp, _ = spline.so3_eval(R, 0.0, dt, t + h)
    Rm, wm, _ = spline.so3_eval(R, 0.0, dt, t - h)
    _, w, al = spline.so3_eval(R, 0.0, dt, t)
    w_fd = spline.log_so3_batch(np.swapaxes(Rm, 1, 2) @ Rp) / (2 * h)
    assert np.abs(w_fd - w).max() < 1e-6
    assert np.abs((wp - wm) / (2 * h) - al).max() < 1e-4


def test_fit_recovers_a_spline_from_its_own_samples():
    rng = np.random.default_rng(3)
    N, dt = 14, 0.1
    R = exp_so3(np.cumsum(rng.normal(0, 0.2, (N, 3)), 0))
    P = np.cumsum(rng.normal(0, 0.1, (N, 3)), 0)
    t = np.arange(0, (N - 3) * dt + 1e-9, 0.01)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3], _, _ = spline.so3_eval(R, 0.0, dt, t)
    T[:, :3, 3], _, _ = spline.r3_eval(P, 0.0, dt, t)
    s = spline.fit(t, T, dt)
    tq = np.linspace(0, t[-1], 77)
    _, w0, _ = spline.so3_eval(R, 0.0, dt, tq)
    w1, f1 = spline.predict_imu(s, tq)
    _, _, a0 = spline.r3_eval(P, 0.0, dt, tq)
    assert np.abs(w1 - w0).max() < 1e-6
    Rq, _, _ = spline.so3_eval(R, 0.0, dt, tq)
    assert np.abs(f1 - np.einsum("nji,nj->ni", Rq, a0 + [0, 0, 9.81])).max() < 1e-6


def test_fit_is_well_posed_when_the_span_just_exceeds_whole_segments():
    # the full V2_01 run failed with a singular normal matrix: knots started at t[0] left the last control point
    # with weight ~0 when the data ended just past a knot
    dt = 0.1
    t = np.arange(0, 1.0 + 0.011, 0.01)                 # span 1.01 s: 11 segments, the last one nearly empty
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = exp_so3(np.outer(t, [0.2, -0.1, 0.4]))
    T[:, :3, 3] = np.outer(t, [1.0, 0.5, 0.0])
    t0, n = spline.knots_for(t, dt)
    B = spline._design(t, t0, dt, n, 4).toarray()
    assert np.linalg.cond(B.T @ B) < 1e8
    s = spline.fit(t, T, dt)
    w, _ = spline.predict_imu(s, t[10:-10])
    assert np.abs(w - [0.2, -0.1, 0.4]).max() < 1e-6
