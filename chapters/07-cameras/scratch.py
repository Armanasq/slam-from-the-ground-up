"""Chapter 07 from scratch: a lens model and its inverse, then camera
calibration from views of a board. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # only to check our answers
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# EuRoC cam0: fx, fy, cx, cy and k1, k2, p1, p2
TRUE = np.array([458.654, 457.296, 367.215, 248.375,
                 -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05])


def distort(x, d):
    """Rays (n, 2) through the lens d = (k1, k2, p1, p2), and the (2, 2)
    derivative of every point."""
    (a, b), (k1, k2, p1, p2) = x.T, d
    q = a * a + b * b
    s, ds = 1 + k1 * q + k2 * q * q, k1 + 2 * k2 * q  # ds = d s / d q
    y = np.c_[a * s + 2 * p1 * a * b + p2 * (q + 2 * a * a),
              b * s + p1 * (q + 2 * b * b) + 2 * p2 * a * b]
    J = np.empty((len(x), 2, 2))
    J[:, 0, 0] = s + 2 * a * a * ds + 2 * p1 * b + 6 * p2 * a
    J[:, 1, 1] = s + 2 * b * b * ds + 6 * p1 * b + 2 * p2 * a
    J[:, 0, 1] = J[:, 1, 0] = 2 * a * b * ds + 2 * p1 * a + 2 * p2 * b
    return y, J


def undistort(y, d, iters=20):
    """The rays that distort to y, by Newton. nan where there is none, or
    where Newton ended beyond the fold of the lens."""
    x = y.copy()
    for _ in range(iters):
        f, J = distort(x, d)
        x = x - np.linalg.solve(J, (f - y)[..., None])[..., 0]
    f, J = distort(x, d)
    good = np.abs(f - y).max(1) < 1e-9
    good &= (np.linalg.det(J) > 0) & (np.trace(J, axis1=1, axis2=2) > 0)
    return np.where(good[:, None], x, np.nan)


def fold(d):
    """The radius beyond which the lens turns back: the smallest q = r^2
    where the derivative of r (1 + k1 r^2 + k2 r^4) is zero."""
    q = np.roots([5 * d[1], 3 * d[0], 1])
    q = q[np.isreal(q) & (q.real > 0)].real
    return np.sqrt(q.min()) if len(q) else np.inf


def homography(P, m):
    """The 3 x 3 H with m ~ H (P, 1), from n >= 4 pairs of (n, 2)."""
    def norm(p):
        c, s = p.mean(0), np.sqrt(2) / p.std(0).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    A, B = norm(P), norm(m)
    p, q = np.c_[P, np.ones(len(P))] @ A.T, np.c_[m, np.ones(len(m))] @ B.T
    zero = np.zeros_like(p)
    M = np.r_[np.c_[p, zero, -q[:, :1] * p], np.c_[zero, p, -q[:, 1:2] * p]]
    H = np.linalg.svd(M)[2][-1].reshape(3, 3)
    return np.linalg.inv(B) @ H @ A


def closed_form(Hs):
    """K (3, 3) from three or more homographies of a plane."""
    def v(H, i, j):
        g, h = H[:, i], H[:, j]
        return [g[0] * h[0], g[0] * h[1] + g[1] * h[0], g[1] * h[1],
                g[2] * h[0] + g[0] * h[2], g[2] * h[1] + g[1] * h[2],
                g[2] * h[2]]

    V = np.array([row for H in Hs for row in
                  (v(H, 0, 1), np.subtract(v(H, 0, 0), v(H, 1, 1)))])
    scale = np.linalg.norm(V, axis=0)
    a, b, c, d, e, f = np.linalg.svd(V / scale)[2][-1] / scale
    B = np.array([[a, b, d], [b, c, e], [d, e, f]])
    # B is K^-T K^-1 up to scale, and its Cholesky factor is K^-T
    K = np.linalg.inv(np.linalg.cholesky(B * np.sign(a))).T
    return K / K[2, 2]


def board_pose(K, H):
    """Rotation vector and translation (6,) of the board of H."""
    M = np.linalg.solve(K, H)
    M = M / np.linalg.norm(M[:, 0]) * np.sign(M[2, 2])  # in front of us
    R = np.c_[M[:, :2], np.cross(M[:, 0], M[:, 1])]
    U, _, Vt = np.linalg.svd(R)
    return np.r_[Rotation.from_matrix(U @ Vt).as_rotvec(), M[:, 2]]


def project(c, poses, P):
    """Pixels (views, n, 2) of the board points P (n, 2). c holds the
    eight camera numbers, poses is (views, 6)."""
    R = Rotation.from_rotvec(poses[:, :3]).as_matrix()
    X = np.einsum("vij,nj->vni", R[:, :, :2], P) + poses[:, None, 3:]
    y = distort((X[..., :2] / X[..., 2:]).reshape(-1, 2), c[4:])[0]
    return (y * c[:2] + c[2:4]).reshape(len(poses), -1, 2)


def refine(c, poses, P, m):
    """Minimise the reprojection error over camera and poses. Returns the
    camera, its standard deviations and the RMS error."""
    def r(v):
        return (project(v[:8], v[8:].reshape(-1, 6), P) - m).ravel()

    out = least_squares(r, np.r_[c, poses.ravel()], method="lm",
                        x_scale="jac", xtol=1e-12, ftol=1e-12)
    size = np.linalg.norm(out.jac, axis=0)
    _, s, Vt = np.linalg.svd(out.jac / size, full_matrices=False)
    var = 2 * out.cost / (m.size - len(size))
    sd = np.sqrt(var * ((Vt / s[:, None]) ** 2).sum(0)) / size
    return out.x[:8], sd[:8], np.sqrt(2 * out.cost / m.size)


def calibrate(P, m, size=None):
    """All of it: homographies, K, one pose per view, refinement. With the
    image size (w, h), the first K is a guess: focal length w, centre."""
    Hs = [homography(P, v) for v in m]
    if size:
        w, h = size
        K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]])
    else:
        K = closed_form(Hs)
    start = np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.zeros(4)]
    return start, *refine(start, np.array([board_pose(K, H) for H in Hs]),
                          P, m)


def views(n=8, tilt=35, seed=0):
    """A 9 x 6 board of 40 mm squares, and n poses of it, tilted by tilt
    degrees about an axis that goes round with the views."""
    rng = np.random.default_rng(seed)
    P = 0.04 * (np.mgrid[:9, :6].reshape(2, -1).T - [4, 2.5])
    a = np.arange(n) * 2 * np.pi / n
    tilts = np.radians(tilt) * np.c_[np.cos(a), np.sin(a), 0 * a]
    t = np.c_[rng.uniform(-0.1, 0.1, (n, 2)), rng.uniform(0.5, 0.8, n)]
    return P, np.c_[tilts, t]


def test_lens_by_hand():
    y, _ = distort(np.array([[0.366891, 0.012753]]), TRUE[4:])
    uv = y * TRUE[:2] + TRUE[2:4]
    np.testing.assert_allclose(uv, [[529.294, 254.004]], atol=1e-3)


def test_undistort():
    x = np.random.default_rng(0).uniform(-0.8, 0.8, (500, 2))
    d = np.array([-0.28, 0.07, 0.01, -0.02])
    y, J = distort(x, d)
    np.testing.assert_allclose(undistort(y, d), x, atol=1e-10)
    N = [(distort(x + h, d)[0] - distort(x - h, d)[0]) / 2e-6
         for h in np.eye(2) * 1e-6]
    np.testing.assert_allclose(J, np.stack(N, -1), atol=1e-8)
    ref = cv2.projectPoints(np.c_[x, np.ones(500)], np.zeros(3),
                            np.zeros(3), np.eye(3), d)[0][:, 0]
    np.testing.assert_allclose(y, ref, atol=1e-12)


def test_undistort_at_the_fold():
    # r + k1 r^3 is largest, 2 r / 3, where its derivative is zero
    d = np.array([-0.28, 0, 0, 0])
    top = 2 / 3 / np.sqrt(3 * 0.28)
    a = np.linspace(0, 1, 9)[:, None] * np.pi / 4
    ring = top * np.c_[np.cos(a), np.sin(a)]
    x = undistort(0.99 * ring, d)
    assert (np.linalg.norm(x, axis=1) < 1.5 * top).all()
    for beyond in np.linspace(1.01, 1.4, 50):
        assert np.isnan(undistort(beyond * ring, d)).all()


def test_fold():
    assert np.isclose(fold([-0.28, 0]), 1 / np.sqrt(3 * 0.28))
    assert fold(TRUE[4:]) == np.inf  # k2 of this lens removes the fold
    r = np.linspace(0, 1.5, 150001)
    y = distort(np.c_[r, 0 * r], np.array([-0.28, 0.03, 0, 0]))[0][:, 0]
    assert abs(fold([-0.28, 0.03]) - r[y.argmax()]) < 1e-4


def test_closed_form_without_noise():
    P, poses = views()
    c = np.r_[TRUE[:4], np.zeros(4)]
    m = project(c, poses, P)
    Hs = [homography(P, v) for v in m]
    K = closed_form(Hs)
    want = [[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1]]
    np.testing.assert_allclose(K, want, atol=1e-6)
    got = np.array([board_pose(K, H) for H in Hs])
    np.testing.assert_allclose(got, poses, atol=1e-8)


def test_against_opencv():
    P, poses = views()
    m = project(TRUE, poses, P)
    m += np.random.default_rng(1).normal(0, 0.3, m.shape)
    _, c, sd, rms = calibrate(P, m)
    P3 = np.c_[P, np.zeros(len(P))].astype(np.float32)
    ref = cv2.calibrateCameraExtended(
        [P3] * len(m), list(m.astype(np.float32)), (752, 480), None, None,
        flags=cv2.CALIB_FIX_K3)
    K, d = ref[1], ref[2].ravel()
    want = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *d[:4]]
    np.testing.assert_allclose(c, want, atol=1e-2)
    np.testing.assert_allclose(sd, ref[5].ravel()[:8], rtol=0.02)
    assert abs(rms * np.sqrt(2) - ref[0]) < 1e-4


def main():
    rng = np.random.default_rng(2)

    def look(tilt, more=0):
        P, poses = views(tilt=tilt)
        poses = np.r_[poses, views(more, 35)[1]]
        m = project(TRUE, poses, P)
        return P, poses, m + rng.normal(0, 0.3, m.shape)

    P, _, m = look(35)
    start, c, sd, _ = calibrate(P, m)
    print(f"focal length: true {TRUE[0]:.1f}, closed form {start[0]:.1f}, "
          f"refined {c[0]:.1f} +- {sd[0]:.1f} px")
    many = [calibrate(P, look(35)[2])[1][0] for _ in range(30)]
    print(f"spread of 30 calibrations {np.std(many, ddof=1):.1f} px")
    print("tilt of 8 views  closed form   refined focal length   RMS")
    for tilt, more in ((35, 0), (10, 0), (5, 0), (1, 0), (0, 0), (0, 2),
                       (0, 4)):
        P, _, m = look(tilt, more)
        try:
            f = f"{closed_form([homography(P, v) for v in m])[0, 0]:.0f} px"
        except np.linalg.LinAlgError:
            f = "fails"
        _, c, sd, rms = calibrate(P, m, (752, 480))
        print(f"{tilt:3} {f'+ {more} at 35' if more else '':9} {f:>13}"
              f"{c[0]:10.0f} +- {sd[0]:4.0f} px{rms:8.2f}  "
              f"{'use' if sd[0] < 0.01 * c[0] else 'refuse'}")
    d = np.array([TRUE[4], 0, 0, 0])
    print(f"with k1 alone the lens turns back at radius {fold(d):.2f}")
    corner = np.linalg.norm(TRUE[2:4] / TRUE[:2])
    print(f"image corner, radius {corner:.2f}:",
          undistort(np.array([[corner, 0]]), d)[0])
    for x in (0.9, 1.3):
        y = distort(np.array([[x, 0]]), d)[0]
        back = undistort(y, d)
        off = np.abs(distort(back, d)[0] - y).max()
        print(f"ray {x} -> lens {y[0, 0]:.3f} -> ray {back[0, 0]:.3f}, "
              f"round trip off by {off:.0e}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
