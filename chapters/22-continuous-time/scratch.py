"""Chapter 22 from scratch: a cubic B-spline for rotations and positions,
fitted to samples at any times. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as Rot


def basis(u):
    """The four cubic weights at u in [0, 1): (3, n, 4), the value and
    the first and second derivative with respect to u."""
    one, zero = np.ones_like(u), np.zeros_like(u)
    B = [(1 - u) ** 3, 4 - 6 * u**2 + 3 * u**3,
         1 + 3 * u + 3 * u**2 - 3 * u**3, u**3]
    d = [-3 * (1 - u) ** 2, 9 * u**2 - 12 * u,
         3 + 6 * u - 9 * u**2, 3 * u**2]
    dd = [6 * (1 - u), 18 * u - 12 * one, 6 * one - 18 * u, zero + 6 * u]
    return np.moveaxis(np.array([B, d, dd]), 1, 2) / 6


def cumulative(B):
    """lambda_j is the sum of the weights from j to the last."""
    return B[..., ::-1].cumsum(-1)[..., ::-1]


def locate(t, t0, dt, n):
    """Segment i and position u in it, for a spline of n control points
    with knots every dt from t0."""
    x = (np.asarray(t) - t0) / dt
    i = np.floor(x).astype(int)
    if i.min() < 0 or i.max() > n - 4:
        raise ValueError("time outside the spline")
    return i, x - i


def design(t, t0, dt, n, order=0):
    """(len(t), n) matrix: times the control points it gives the value,
    or the derivative of that order in time."""
    i, u = locate(t, t0, dt, n)
    A = np.zeros((len(i), n))
    A[np.arange(len(i))[:, None], i[:, None] + range(4)] = basis(u)[order]
    return A / dt**order


def so3_eval(C, t, t0, dt):
    """Rotation, body rate and body angular acceleration at the times t
    of the spline with control rotations C."""
    i, u = locate(t, t0, dt, len(C))
    lam, d1, d2 = cumulative(basis(u))
    D = (C[:-1].inv() * C[1:]).as_rotvec()
    R, w, a = C[i], np.zeros((len(i), 3)), np.zeros((len(i), 3))
    for j in (1, 2, 3):
        d = D[i + j - 1]
        A = Rot.from_rotvec(lam[:, j, None] * d)
        R = R * A
        w = A.inv().apply(w) + d1[:, j, None] * d
        a = (A.inv().apply(a) + d2[:, j, None] * d
             + d1[:, j, None] * np.cross(w, d))
    return R, w / dt, a / dt**2


def knots(t, dt):
    """First knot and number of control points that cover the times t."""
    n = int((t.max() - t.min()) / dt) + 4
    spare = (n - 3) * dt - (t.max() - t.min())
    return t.min() - spare / 2, n


def fit_r3(groups, dt):
    """Least squares for the control points (n, 3). A group is (times,
    values (m, 3), order of the derivative that it measures, sigma)."""
    t0, n = knots(np.concatenate([g[0] for g in groups]), dt)
    A = [design(t, t0, dt, n, k) / s for t, _, k, s in groups]
    y = [z / s for _, z, _, s in groups]
    return np.linalg.lstsq(np.vstack(A), np.vstack(y), rcond=None)[0], t0


def so3_jacobian(C, t, t0, dt, h=1e-6):
    """Two sparse (3 m, 3 n) matrices: how the rotation and the angular
    acceleration at t change with small turns C[c] Exp(e) of C."""
    n, m, (i, _) = len(C), len(t), locate(t, t0, dt, len(C))
    R, _, a = so3_eval(C, t, t0, dt)
    D = np.zeros((m, 2, 3, 4, 3))
    for c in range(4):  # every fourth point: they never share a sample
        for k in range(3):
            E = np.zeros((n, 3))
            E[c::4, k] = h
            Re, _, ae = so3_eval(C * Rot.from_rotvec(E), t, t0, dt)
            d = np.stack([(R.inv() * Re).as_rotvec(), ae - a], 1) / h
            # in the segment of a sample, the turned point is i + j
            D[np.arange(m), :, :, (c - i) % 4, k] = d
    row = np.arange(3 * m).reshape(m, 3, 1, 1)
    col = 3 * (i[:, None] + range(4))[:, None, :, None] + range(3)
    row, col = (np.broadcast_to(x, (m, 3, 4, 3)) for x in (row, col))
    at, size = (row.ravel(), col.ravel()), (3 * m, 3 * n)
    return [sp.csr_matrix((D[:, k].ravel(), at), size) for k in (0, 1)]


def fit_so3(t, R, dt, sigma, q=None, rounds=10):
    """Gauss-Newton for the control rotations. q is the power of the
    white angular acceleration that a prior expects, None for no prior.
    Also returns how many control points the samples do not determine."""
    t0, n = knots(t, dt)
    C = R[np.abs(t[:, None] - (t0 + dt * (np.arange(n) - 1))).argmin(0)]
    mid = t0 + dt * (np.arange(n - 3) + 0.5)
    for _ in range(rounds):
        r = (so3_eval(C, t, t0, dt)[0].inv() * R).as_rotvec() / sigma
        J = so3_jacobian(C, t, t0, dt)[0] / sigma
        # the small number holds a control point that no sample sees
        H, g = J.T @ J + 1e-3 * sp.eye(3 * n), J.T @ r.ravel()
        if q:
            J = so3_jacobian(C, mid, t0, dt)[1]
            a = so3_eval(C, mid, t0, dt)[2]
            H, g = H + J.T @ J * dt / q, g - J.T @ a.ravel() * dt / q
        e = spsolve(H.tocsc(), g).reshape(-1, 3)
        C = C * Rot.from_rotvec(e)
        if np.abs(e).max() < 1e-6:
            break
    return C, t0, n - np.linalg.matrix_rank(design(t, t0, dt, n))


def truth(t):
    """Attitude and position of a body that shakes about all axes."""
    e = np.c_[0.8 * np.sin(1.1 * t), 0.4 * np.sin(2.3 * t + 1),
              0.3 * np.sin(4.1 * t)]
    p = np.c_[np.sin(0.9 * t), np.cos(1.7 * t), 0.4 * np.sin(3.1 * t)]
    return Rot.from_euler("ZYX", e), p


def rate(t, h=1e-4):
    """True body rate, by central difference of the true attitude."""
    a, b = truth(t - h)[0], truth(t + h)[0]
    return (a.inv() * b).as_rotvec() / (2 * h)


def random_rotations(n, size, seed=0):
    """A walk of n rotations about ever new axes."""
    C = [Rot.identity()]
    for v in np.random.default_rng(seed).normal(0, size, (n - 1, 3)):
        C.append(C[-1] * Rot.from_rotvec(v))
    return Rot.concatenate(C)


def test_by_hand():
    # the example of the chapter: yaw 0, 0.1, 0.3, 0.6, u = 0.3
    yaw = np.array([0, 0.1, 0.3, 0.6])
    lam = cumulative(basis(np.array([0.3])))[0, 0]
    np.testing.assert_allclose(lam, [1, 0.9428333, 0.3526667, 0.0045],
                               atol=1e-7)
    C = Rot.from_rotvec(yaw[:, None] * [0, 0, 1])
    R, w, a = so3_eval(C, [0.03], 0.0, 0.1)
    np.testing.assert_allclose(
        [R.as_rotvec()[0, 2], w[0, 2], a[0, 2]], [0.1661667, 1.8, 10],
        atol=1e-7)


def test_positions_against_scipy():
    from scipy.interpolate import BSpline

    P = np.random.default_rng(0).normal(size=(9, 3))
    t0, dt, t = 5.0, 0.2, np.linspace(5, 6.19, 40)
    ref = BSpline(t0 + dt * np.arange(-3, 10), P, 3)
    for k in range(3):
        np.testing.assert_allclose(design(t, t0, dt, 9, k) @ P,
                                   ref.derivative(k)(t) if k else ref(t),
                                   atol=1e-10)


def test_rates_by_differences():
    C, h = random_rotations(9, 0.5), 1e-5
    t = np.linspace(0.01, 1.19, 30)
    (Ra, wa, _), (_, w, a), (Rb, wb, _) = (
        so3_eval(C, t + s, 0.0, 0.2) for s in (-h, 0, h))
    np.testing.assert_allclose((Ra.inv() * Rb).as_rotvec() / (2 * h), w,
                               atol=1e-6)
    np.testing.assert_allclose((wb - wa) / (2 * h), a, atol=1e-5)
    # nothing may jump at 0.4, where a segment ends
    R, w, a = so3_eval(C, [0.4 - 1e-9, 0.4 + 1e-9], 0.0, 0.2)
    assert (R[0].inv() * R[1]).magnitude() < 1e-6
    np.testing.assert_allclose([w[0], a[0]], [w[1], a[1]], atol=1e-6)


def test_fits_return_the_spline():
    # samples of a spline, at irregular times: the fit must find it
    rng = np.random.default_rng(1)
    t = np.sort(np.r_[0, rng.uniform(0, 4, 200), 4])
    t0, n = knots(t, 0.25)
    C, P = random_rotations(n, 0.3), rng.normal(size=(n, 3))
    out, _, missing = fit_so3(t, so3_eval(C, t, t0, 0.25)[0], 0.25, 1e-3)
    assert missing == 0 and (out.inv() * C).magnitude().max() < 1e-8
    a, b = t[::2], t[1::2]  # positions from one sensor, velocity: other
    out, _ = fit_r3([(a, design(a, t0, 0.25, n) @ P, 0, 1.0),
                     (b, design(b, t0, 0.25, n, 1) @ P, 1, 1.0)], 0.25)
    np.testing.assert_allclose(out, P, atol=1e-8)


def test_prior_carries_a_constant_rate_over_a_gap():
    t, w = np.r_[0:1:0.02, 2:3:0.02], np.array([0.3, -0.5, 0.8])
    R = Rot.from_rotvec(t[:, None] * w)
    C, t0, missing = fit_so3(t, R, 0.1, 1e-3, q=1.0)
    assert missing > 0
    np.testing.assert_allclose(so3_eval(C, [1.5], t0, 0.1)[1][0], w,
                               atol=1e-6)


def held_out(t, R, dt, sigma, q=None, parts=5):
    """Rms error, per axis, with which fits predict the samples that they
    did not see, and the rms residual of a fit that sees them all."""
    def off(keep, ask):
        C, t0, _ = fit_so3(t[keep], R[keep], dt, sigma, q)
        d = so3_eval(C, t[ask], t0, dt)[0].inv() * R[ask]
        return d.as_rotvec()

    part, every = np.arange(len(t)) % parts, np.ones(len(t), bool)
    # the first and the last sample stay in, or the spline gets shorter
    part[[0, -1]] = -1
    e = np.concatenate([off(part != k, part == k) for k in range(parts)])
    return e.std(), off(every, every).std()


def test_held_out_against_the_formula():
    # of N samples, n control points take the share n / N of the noise
    t, rng = np.linspace(0, 10, 400), np.random.default_rng(0)
    t0, n = knots(t, 0.2)
    R = so3_eval(random_rotations(n, 0.3), t, t0, 0.2)[0]
    R = R * Rot.from_rotvec(rng.normal(0, 1e-3, (400, 3)))
    want = [(1 + n / 320) ** 0.5, (1 - n / 400) ** 0.5]
    out = np.array(held_out(t, R, 0.2, 1e-3))
    np.testing.assert_allclose(out / 1e-3, want, rtol=0.04)


def main():
    def rms(x):
        return np.sqrt((x**2).sum(1).mean())

    rng, sigma = np.random.default_rng(2), 2e-3
    t = np.sort(np.r_[0, rng.uniform(0, 10, 1000), 10])
    clean = truth(t)[0]
    noisy = clean * Rot.from_rotvec(rng.normal(0, sigma, (len(t), 3)))
    s = np.arange(0.5, 9.5, 0.005)  # another sensor, on its own times
    w = rate(s)
    d = np.diff(t)[:, None]
    naive = (noisy[:-1].inv() * noisy[1:]).as_rotvec() / d
    print(f"true rate {rms(w):.2f} rad/s, neighbours differenced: median "
          f"error {np.median(np.abs(naive - rate(t[:-1]))):.2f}")
    # each column is the rms error of the rate at the times s
    print("knots  missing   motion    noise     both   with prior")
    for dt in 0.02, 0.05, 0.1, 0.2, 0.4:
        a, both, prior = ((so3_eval(C, s, t0, dt)[1], m) for C, t0, m in (
            fit_so3(t, clean, dt, sigma), fit_so3(t, noisy, dt, sigma),
            fit_so3(t, noisy, dt, sigma, q=10.0)))
        e = rms(a[0] - w), rms(both[0] - a[0]), rms(both[0] - w)
        print(f"{dt:.2f} s  {both[1]:5d}" + "%9.3f" * 3 % e
              + f"{rms(prior[0] - w):11.3f}")
    print("knots   residual   held out")
    for dt in 0.05, 0.1, 0.2, 0.4:
        e, res = held_out(t, noisy, dt, sigma, q=10.0)
        print(f"{dt:.2f} s {1e3 * res:7.2f} {1e3 * e:10.2f} mrad")
    # two sensors that never measure at the same time
    tp, tv = np.arange(0, 10, 0.25), np.arange(0.013, 9.7, 0.02)
    pos = tp, truth(tp)[1] + rng.normal(0, 0.01, (len(tp), 3)), 0, 0.01
    v = (truth(tv + 1e-4)[1] - truth(tv - 1e-4)[1]) / 2e-4
    vel = tv, v + rng.normal(0, 0.05, v.shape), 1, 0.05
    for name, groups, dt in (("positions", [pos], 0.2),
                             ("positions", [pos], 0.5),
                             ("both", [pos, vel], 0.2)):
        P, t0 = fit_r3(groups, dt)
        e = design(s, t0, dt, len(P)) @ P - truth(s)[1]
        print(f"{name}, knots {dt} s: {100 * rms(e):.1f} cm")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
