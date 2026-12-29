"""The compiled kernel of the MSCKF (slamfoundry/_native/msckf.cpp) against the NumPy code in slamfoundry.vio, on simulated and
random input and on the edges. Skipped when it was not built.
The known answers that do not come from slamfoundry are marked as such."""
import numpy as np
import pytest

from slamfoundry import _native, vio
from slamfoundry.lie import exp_so3

K = _native.load("msckf")
pytestmark = pytest.mark.skipif(K is None, reason="slamfoundry._native.msckf is not built or is switched off")


def both(f):
    a = f()
    with _native.off():
        return a, f()


def close(a, b, tol=1e-12):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.abs(a - b).max(initial=0) <= tol * np.abs(b).max(initial=0), np.abs(a - b).max() / np.abs(b).max()


def views(seed, m=6, mono=()):
    """m body poses near the origin and one landmark in front of them: poses, noisy pixels, the landmark."""
    rng = np.random.default_rng(seed)
    cam = vio.default_cam()
    R, p, X = exp_so3(rng.normal(0, 0.1, (m, 3))), rng.normal(0, 0.4, (m, 3)), np.array([6.0, 0.5, -0.4])
    z = np.array([vio.project(cam, Ri, pi, X[None])[0][0] for Ri, pi in zip(R, p)]) + rng.normal(0, 1, (m, 3))
    z[list(mono), 2] = np.nan
    return cam, R, p, z, X


# ---------------------------------------------------------------- known answers from outside slamfoundry
def test_triangulate_by_hand():
    """f = 500, c = 0, baseline 0.1, camera = body, unrotated at (0, 0, 0) and (1, 0, 0). The landmark (1, 2, 10) projects
    to (500 x / 10, 500 y / 10, 500 (x - 0.1) / 10) = (50, 100, 45) and (0, 100, -5)."""
    cam = vio.Cam(np.diag([500.0, 500, 1]), 0.1, np.eye(4))
    z = np.array([[50.0, 100, 45], [0, 100, -5]])
    R, p = [np.eye(3)] * 2, [np.zeros(3), np.array([1.0, 0, 0])]
    assert np.abs(vio.triangulate(cam, R, p, z, [1.3, 1.6, 8]) - [1, 2, 10]).max() < 1e-9
    z[:, 2] = np.nan                                                     # two mono views see it too
    assert np.abs(vio.triangulate(cam, R, p, z, [1.3, 1.6, 8]) - [1, 2, 10]).max() < 1e-9


def test_propagate_by_hand():
    """Constant acceleration of 1 m/s^2 along x for 0.1 s from v = (0, 2, 0), then a quarter turn about z."""
    f = vio.Filter(vio.State(np.eye(3), np.zeros(3), np.array([0, 2.0, 0]), np.zeros(3), np.zeros(3)), np.eye(15),
                   vio.Noise(0, 0, 0, 0))
    F = f.propagate(np.zeros(3), np.array([1, 0, -vio.GW[2]]), 0.1)
    assert np.abs(f.p - [0.005, 0.2, 0]).max() < 1e-14 and np.abs(f.v - [0.1, 2, 0]).max() < 1e-14
    assert np.allclose(F[3:6, 6:9], 0.1 * np.eye(3), atol=1e-15) and np.allclose(F[0:3, 9:12], -0.1 * np.eye(3), atol=1e-15)
    # var(p_x) = P_p + dt^2 P_v + (dt^2/2)^2 (P_ba + g^2 P_theta_y)
    assert abs(f.P[3, 3] - (1 + 0.01 + 0.005**2 * (1 + vio.GW[2]**2))) < 1e-12
    f.propagate(np.array([0, 0, np.pi / 2 / 0.1]), np.zeros(3), 0.1)
    assert np.abs(f.R - [[0, -1, 0], [1, 0, 0], [0, 0, 1]]).max() < 1e-14


def test_triangulate_finds_the_simulated_landmarks():
    sim = vio.simulate(2.0, noise=None, sigma_px=0.0, n_landmarks=200)
    k0, k1 = sim.frames[0], sim.frames[8]
    both_see = np.intersect1d(k0[1], k1[1])
    assert len(both_see) > 5
    for i in both_see:
        z = np.array([k[2][k[1] == i][0] for k in (k0, k1)])
        X = vio.triangulate(sim.cam, sim.R[[k0[0], k1[0]]], sim.p[[k0[0], k1[0]]], z, sim.L[i] + [0.1, -0.1, 0.1])
        assert np.abs(X - sim.L[i]).max() < 1e-8


# ---------------------------------------------------------------- the NumPy twins
@pytest.mark.parametrize("mono", [(), (1, 4), (1, 2, 3, 4, 5)])
@pytest.mark.parametrize("m", [6, 11])
def test_triangulate_equals_numpy(m, mono):
    for seed in range(20):
        cam, R, p, z, X = views(seed, m, mono)
        for iters in (0, 1, 8):
            close(*both(lambda: vio.triangulate(cam, R, p, z, X + 0.3, iters)))
    close(*both(lambda: vio.triangulate(cam, list(R), list(p), z, list(X))))
    cam_f = cam._replace(K=np.asfortranarray(cam.K), T_BC=np.asfortranarray(cam.T_BC))       # strides and orders
    close(*both(lambda: vio.triangulate(cam_f, R[::-2], p[::-2], z[::-2], X)))


@pytest.mark.parametrize("fej", [False, True])
@pytest.mark.parametrize("mono", [(), (1, 4)])
def test_feature_rows_equal_numpy(fej, mono):
    """Every quantity the filter reads, and the per-clone blocks of the observability matrix."""
    for seed in range(10):
        cam, R, p, z, X = views(seed, 6, mono)
        f = vio.Filter(vio.State(np.eye(3), *np.zeros((4, 3))), np.eye(15 + 36), cam=cam._replace(sigma=1.7), fej=fej)
        rng = np.random.default_rng(seed)
        f.clones = [[R[k], p[k], R[k] @ exp_so3(rng.normal(0, 0.01, 3)), p[k] + rng.normal(0, 0.01, 3), k, 20 * k]
                    for k in range(6)]
        obs = [(9, z[0])] + [(k, z[k]) for k in (0, 1, 3, 4, 5)]                 # frame 9 is not a clone any more
        for keep in (False, True):
            (Ho, ro, Xa, ba), (Ho_, ro_, Xb, bb) = both(lambda: f._feature_rows(obs, keep))
            close(Ho, Ho_, 1e-11); close(ro, ro_, 1e-11); close(Xa, Xb)          # after the QR, 1e-11
            assert len(ba) == len(bb) == (5 if keep else 0)
            for a, b in zip(ba, bb):
                assert a[0] == b[0]
                for x, y in zip(a[1:], b[1:]):
                    close(x, y)


@pytest.mark.parametrize("fej", [False, True])
@pytest.mark.parametrize("to_stamp", [False, True])
@pytest.mark.parametrize("clones", [0, 3])
def test_propagate_equals_numpy(fej, to_stamp, clones):
    """Rotations from 0 to 3 rad in one step, through the switch from the series to the closed forms at 0.2 rad."""
    rng = np.random.default_rng(3)
    n = 15 + 6 * clones
    for angle in (0, 1e-12, 1e-9, 1e-7, 1e-4, 0.01, 0.19999999, 0.2, 0.20000001, 1.0, 3.0):
        A, x, dt = rng.normal(size=(n, n)), rng.normal(size=(6, 3)), 0.0025
        w = rng.normal(size=3)
        w *= angle / dt / np.linalg.norm(w)

        def run(order="C"):
            f = vio.Filter(vio.State(exp_so3(x[0]), *x[1:3], np.zeros(3), x[3]), np.array(A @ A.T, order=order), fej=fej)
            f.p_fe, f.v_fe = x[4].copy(), x[5].copy()
            F = f.propagate(w, 5 * x[3], dt, to_stamp)
            assert np.array_equal(f.P, f.P.T) and f.p_fe is not f.p and np.array_equal(f.p_fe, f.p)
            return F, f.R, f.v, f.p, f.P, f.p_fe, f.v_fe
        for a, b in zip(*both(run)):
            close(a, b)
        for a, b in zip(run(), run("F")):                                # a column-major covariance is written back too
            assert np.array_equal(a, b)


@pytest.mark.parametrize("fej", [False, True])
def test_filter_run_equals_numpy_and_follows_the_truth(fej):
    sim = vio.simulate(5.0, seed=1)
    fr = [(k * sim.dt, i, np.where([[False, False, j % 5 == 0] for j in i], np.nan, z)) for k, i, z in sim.frames]
    x, imu = vio.sim_state(sim, 0), (sim.t, sim.gyro, sim.acc)
    (_, a, Pa, _), (_, b, Pb, _) = both(lambda: vio.run_msckf(fr, sim.cam, x, np.eye(15) * 1e-6, imu, fej=fej))
    pa, pb = np.array([s.p for s in a]), np.array([s.p for s in b])
    assert 0 < np.abs(pa - pb).max() < 1e-9 and np.abs(Pa - Pb).max() < 1e-9 * np.abs(Pb).max()
    assert np.abs(pa - sim.p[[k for k, *_ in sim.frames]]).max() < 0.1                          # the simulator's truth


# ---------------------------------------------------------------- edges
def test_edges_of_triangulate():
    cam, R, p, z, X = views(0)
    for a in both(lambda: vio.triangulate(cam, [], [], np.zeros((0, 3)), X)):
        assert np.array_equal(a, X)                                      # no views: the start comes back
    a, b = both(lambda: vio.triangulate(cam, R, p, np.full((6, 3), np.nan), X))
    assert np.isnan(a).all() and np.isnan(b).all()
    # one view of (1, 0, 1), f = 2^20, no baseline: H = f^2 [[2, 0, -2], [0, 1, 0], [-2, 0, 2]] absorbs the 1e-9, and its
    # third pivot is exactly zero
    cam1 = vio.Cam(np.diag([2.0**20, 2.0**20, 1]), 0.0, np.eye(4))

    def singular():
        with pytest.raises(np.linalg.LinAlgError):
            vio.triangulate(cam1, [np.eye(3)], [np.zeros(3)], np.zeros((1, 3)), [1.0, 0, 1])
    both(singular)


def test_wrong_shapes_and_columns_are_refused():
    cam, R, p, z, X = views(0)
    c = (cam.K, cam.b, cam.T_BC)
    for bad in ((R[:5], p, z, X), (R, p[:, :2], z, X), (R, p, z[:, :2], X), (R, p, z[0], X), (R, p, z, X[:2]),
                (R, p[:0], z, X), (R[0], p, z, X)):
        with pytest.raises(ValueError):
            K.triangulate(*c, *bad, 8)
    with pytest.raises(ValueError):
        K.triangulate(cam.K[:2], cam.b, cam.T_BC, R, p, z, X, 8)
    col = np.arange(6) * 6
    r, Hx, Hf = K.rows(*c, R, p, R, p, z, X, 1.0, col, 36)
    assert r.shape == (18,) and Hx.shape == (18, 36) and Hf.shape == (18, 3)
    assert K.rows(*c, R[:0], p[:0], R[:0], p[:0], z[:0], X, 1.0, col[:0], 36)[1].shape == (0, 36)
    for col_, n in ((col, 35), (col - 1, 36), (col[:5], 36), (col[:, None], 36), (col, -1), (col, 0)):
        with pytest.raises(ValueError):
            K.rows(*c, R, p, R, p, z, X, 1.0, col_, n)
    with pytest.raises(ValueError):
        K.rows(*c, R, p, R[:3], p, z, X, 1.0, col, 36)
    with pytest.raises(TypeError):
        K.rows(*c, R, p, R, p, z, X, 1.0, col + 0.5, 36)
    v = np.zeros(3)
    good = [np.eye(3), v, v, v, v, v, v, v, np.zeros(15), np.eye(15), 0.1, False, False]
    K.propagate(*good)
    for i, x in ((0, np.eye(4)), (1, np.zeros(2)), (8, np.zeros(14)), (9, np.eye(14)), (9, np.zeros((15, 21))), (9, v)):
        with pytest.raises(ValueError):
            K.propagate(*good[:i], x, *good[i + 1:])


@pytest.mark.parametrize("n", [2**31, 2**63 - 1])
def test_a_state_too_large_is_refused_before_a_size_is_computed_from_it(n):
    """8 n bytes per row of Hx: beyond 2**60 columns that no longer fits the integer that pybind11 computes the strides in."""
    none = np.zeros((0, 3))
    with pytest.raises(ValueError, match="msckf: n"):
        K.rows(np.eye(3), 0.1, np.eye(4), np.zeros((0, 3, 3)), none, np.zeros((0, 3, 3)), none, none, np.ones(3), 1.0, np.zeros(0, np.int64), n)
