"""Chapter 11 from scratch: a pyramidal Lucas-Kanade tracker, then the
camera pose from grey levels and depth. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import expm
from scipy.ndimage import correlate1d

K = np.array([[240.0, 0, 127.5], [0, 240, 127.5], [0, 0, 1]])


def sample(img, uv):
    """Grey levels at (n, 2) points (u to the right, v down), bilinear,
    and a mask of the points that lie inside the image."""
    h, w = img.shape
    ok = ((uv >= 0) & (uv <= [w - 1, h - 1])).all(1)
    uv = np.where(ok[:, None], uv, 0.0)
    j, i = np.minimum(uv.astype(int), [w - 2, h - 2]).T
    a, b = uv[:, 0] - j, uv[:, 1] - i
    top = (1 - a) * img[i, j] + a * img[i, j + 1]
    low = (1 - a) * img[i + 1, j] + a * img[i + 1, j + 1]
    return (1 - b) * top + b * low, ok


def gradient(img, uv):
    """(n, 2) central differences along u and v."""
    d = [sample(img, uv + e)[0] - sample(img, uv - e)[0] for e in np.eye(2)]
    return np.stack(d, 1) / 2


def pyramid(img, levels=4):
    """Smooth, then keep every second pixel: u becomes u / 2."""
    out, k = [img], np.array([1, 4, 6, 4, 1]) / 16
    for _ in range(levels - 1):
        img = correlate1d(correlate1d(img, k, 0), k, 1)[::2, ::2]
        out.append(img)
    return out


def matrix(p):
    """The affine warp of six numbers as a 3 x 3 matrix."""
    return np.array([[1 + p[0], p[2], p[4]], [p[1], 1 + p[3], p[5]],
                     [0, 0, 1.0]])


def compose(A, dp):
    """Undo the step dp of the template, then apply the old warp."""
    return A @ np.linalg.inv(matrix(dp))


def ic_step(J, r):
    return np.linalg.solve(J.T @ J, J.T @ r)


def search(P1, P2, c, half=12, reach=6):
    """The whole-pixel shift at the top of the pyramids, up to reach in u
    and v, where the patch looks most alike, as a warp to start from."""
    s = 2 ** (len(P1) - 1)
    x, best, A = pixels(2 * half + 1) - half, np.inf, np.eye(3)
    T = sample(P1[-1], c / s + x)[0]
    for shift in pixels(2 * reach + 1) - reach:
        I, ok = sample(P2[-1], c / s + x + shift)
        # the variance ignores a change of the mean brightness
        if ok.mean() > 0.5 and np.var((I - T)[ok]) < best:
            best, A[:2, 2] = np.var((I - T)[ok]), s * shift
    return A


def track(P1, P2, c, A=np.eye(3), half=12, free=range(6), iters=60):
    """Follow the patch around pixel c of image 1 into image 2, from the
    top of the pyramids down. Returns the warp of offsets from c; A is
    where to start, free lists the parameters to estimate."""
    s, free, A = np.arange(-half, half + 1.0), list(free), A.copy()
    x = np.stack(np.meshgrid(s, s), -1).reshape(-1, 2)
    x1 = np.column_stack([x, np.ones(len(x))])
    for L in reversed(range(len(P1))):
        u = c / 2**L + x
        T, g = sample(P1[L], u)[0], gradient(P1[L], u)
        # columns gu x, gv x, gu y, gv y, gu, gv
        J = np.einsum("nk,ng->nkg", x1, g).reshape(-1, 6)[:, free]
        A[:2, 2] /= 2**L
        for _ in range(iters):
            I, ok = sample(P2[L], c / 2**L + x1 @ A[:2].T)
            if ok.mean() < 0.5:
                break
            dp = np.zeros(6)
            dp[free] = ic_step(J[ok], (I - T)[ok])
            A = compose(A, dp)
            if np.abs(dp).max() < 1e-5:
                break
        A[:2, 2] *= 2**L
    return A


def project(X, K):
    return X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]


def lift(uv, z):
    """Points of camera 1 from pixels and depths."""
    x = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]]
    return np.column_stack([x, np.ones(len(x))]) * z[:, None]


def exp(xi):
    """A 4 x 4 pose from (translation, rotation vector)."""
    x, y, z, a, b, c = xi
    return expm(np.array([[0, -c, b, x], [c, 0, -a, y], [-b, a, 0, z],
                          [0, 0, 0, 0.0]]))


def pose_rows(g, X, K):
    """(n, 6): how the grey level at the pixel of Exp(xi) X changes with
    xi, from the image gradients g."""
    x, y, z = X.T
    gx, gy = g[:, 0] * K[0, 0] / z, g[:, 1] * K[1, 1] / z
    G = np.stack([gx, gy, -(gx * x + gy * y) / z], 1)
    return np.hstack([G, np.cross(X, G)])


def align(P1, P2, uv, z, light=True, iters=60):
    """Pose T of camera 1 in camera 2 from the grey levels at pixels uv
    of image 1 with depth z. Returns T, (a, b) and the RMS residual."""
    X, T, ab = lift(uv, z), np.eye(4), np.zeros(2)
    for L in reversed(range(len(P1))):
        KL = np.diag([1 / 2**L, 1 / 2**L, 1]) @ K
        I1 = sample(P1[L], uv / 2**L)[0]
        Jp = pose_rows(gradient(P1[L], uv / 2**L), X, KL)

        def residual(T, ab):
            Y = X @ T[:3, :3].T + T[:3, 3]
            I2, ok = sample(P2[L], project(Y, KL))
            ok &= Y[:, 2] > 0
            r = (I2 - np.exp(ab[0]) * I1 - ab[1])[ok]
            # a pose that shows half of the points or fewer is no answer
            return r, ok, r @ r / len(r) if ok.mean() > 0.5 else np.inf

        (r, ok, cost), mu = residual(T, ab), 1e-3
        for _ in range(iters):
            s = np.exp(ab[0]) * np.column_stack([Jp, -I1])
            J = np.column_stack([s, -np.ones(len(s))])[ok]
            J = J if light else J[:, :6]
            H, d = J.T @ J, np.zeros(8)
            H += mu * np.diag(np.diag(H))
            d[: J.shape[1]] = np.linalg.solve(H, -J.T @ r)
            new = T @ exp(d[:6]), ab + d[6:]
            trial = residual(*new)
            mu = mu / 10 if trial[2] < cost else mu * 10
            if trial[2] < cost:
                (T, ab), (r, ok, cost) = new, trial
            if np.abs(d[:6]).max() < 1e-6 or mu > 1e8:
                break
    return T, ab, np.sqrt(cost)


def texture(seed, waves=40):
    """A pattern as a function of position, so that any camera can see it
    without resampling an image. Equal contrast in every octave of size,
    from 8 to 120 pixels, as natural images have roughly."""
    rng = np.random.default_rng(seed)
    length = np.exp(rng.uniform(np.log(8), np.log(120), waves))
    turn, phase = rng.uniform(0, 2 * np.pi, (2, waves))
    k = 2 * np.pi / length * np.stack([np.cos(turn), np.sin(turn)])
    return lambda uv: 128 + 4 * np.sin(uv @ k + phase).sum(-1)


def pixels(n, step=1, edge=0):
    s = np.arange(edge, n - edge, step, dtype=float)
    return np.stack(np.meshgrid(s, s), -1).reshape(-1, 2)


def scene(xi, seed=0, n=256, normal=np.array([0.3, 0.1, 1]), h=4.0):
    """Two cameras see the textured wall normal . X = h (in camera 1).
    Returns both images, chosen pixels of image 1, their depth, T."""
    T, f, uv = exp(xi), texture(seed), pixels(n)
    Ti = np.linalg.inv(T)
    d = lift(uv, np.ones(len(uv))) @ Ti[:3, :3].T
    s = (h - normal @ Ti[:3, 3]) / (d @ normal)
    seen = project(s[:, None] * d + Ti[:3, 3], K)
    at = pixels(n, 4, 16)
    z = h / (lift(at, np.ones(len(at))) @ normal)
    return f(uv).reshape(n, n), f(seen).reshape(n, n), at, z, T


def test_sample_and_gradient_by_hand():
    v, u = np.mgrid[0:5, 0:6].astype(float)
    img = 2 * u + 3 * v + u * v
    grey, ok = sample(img, np.array([[2.5, 1.25], [5, 4], [5.1, 0]]))
    np.testing.assert_allclose(grey[:2], [11.875, 42])
    assert ok.tolist() == [True, True, False]
    np.testing.assert_allclose(gradient(img, np.array([[2.5, 1.25]])),
                               [[3.25, 5.5]])


def test_step_by_hand():
    row = np.array([35, 41, 45, 55, 67, 72, 77, 88, 105.0])
    img, x = np.tile(row, (3, 1)), np.c_[np.arange(5.0), np.ones(5)]
    J, T = gradient(img, x + [2, 0])[:, :1], sample(img, x + [2, 0])[0]
    A = np.eye(3)
    for want in (0.9208, 0.9937, 0.9995):
        r = sample(img, x + A[:2, 2] + [1, 0])[0] - T
        A = compose(A, np.r_[0, 0, 0, 0, ic_step(J, r), 0])
        assert abs(A[0, 2] - want) < 5e-5


def test_compose_by_hand():
    # undo x -> 2 x + 1, then move by 3: x -> x / 2 + 2.5
    A = compose(matrix([0, 0, 0, 0, 3, 0]), [1, 0, 0, 1, 1, 0])
    np.testing.assert_allclose(A, [[0.5, 0, 2.5], [0, 0.5, 0], [0, 0, 1]])


def test_pyramid_keeps_positions():
    v, u = np.mgrid[0:64, 0:64].astype(float)
    top = pyramid(2 * u + 3 * v, 3)[2]
    # pixel (8, 5) two levels up is pixel (32, 20)
    assert top.shape == (16, 16) and abs(top[5, 8] - 124) < 1e-9


def test_basin_of_a_sine_is_half_its_wavelength():
    def image(shift):
        uv = pixels(128) - [shift, 0]
        return [np.sin(uv * 2 * np.pi / 25).sum(1).reshape(128, 128)]

    for shift, ends in ((11.5, 11.5), (13.5, 13.5 - 25)):
        A = track(image(0), image(shift), np.array([64, 64]), free=[4, 5])
        assert np.abs(A[:2, 2] - [ends, 0]).max() < 0.02


def test_track_finds_a_known_warp():
    f, c, uv = texture(0), np.array([120.0, 130]), pixels(256)
    W = matrix([0.05, -0.04, 0.06, -0.03, 15.3, -9.6])
    back = np.linalg.inv(W)
    warped = f(c + (uv - c) @ back[:2, :2].T + back[:2, 2])
    P1, P2 = (pyramid(i.reshape(256, 256)) for i in (f(uv), warped))
    corner = np.array([[12, 12, 1], [-12, 12, 1], [12, -12, 1.0]])
    assert np.abs(corner @ (track(P1, P2, c) - W).T).max() < 0.05


def test_search_finds_a_far_patch():
    f, uv, c = texture(2), pixels(256), np.array([128.0, 128])
    P1, P2 = (pyramid(f(uv - d).reshape(256, 256))
              for d in ([0, 0], [40, -24]))
    np.testing.assert_allclose(search(P1, P2, c)[:2, 2], [40, -24])


def test_pose_rows_numerically():
    uv, g = pixels(256, 50, 20), np.array([2.0, 3.0])
    X = lift(uv, 3 + uv[:, 0] / 100)
    J = pose_rows(np.tile(g, (len(X), 1)), X, K)
    # on a ramp of slope g the grey level is g . pixel, without an image
    for k, d in enumerate(1e-6 * np.eye(6)):
        up, down = (project(X @ E[:3, :3].T + E[:3, 3], K) @ g
                    for E in (exp(d), exp(-d)))
        np.testing.assert_allclose(J[:, k], (up - down) / 2e-6, atol=1e-5)


def error(T, truth):
    return 1e3 * np.linalg.norm((np.linalg.inv(truth) @ T)[:3, 3])


def test_align_finds_pose_and_light():
    I1, I2, uv, z, T = scene([0.3, -0.05, 0.1, 0.02, 0.06, -0.03])
    out, (a, b), _ = align(pyramid(I1), pyramid(0.6 * I2 + 15), uv, z)
    assert error(out, T) < 2 and np.abs((out - T)[:3, :3]).max() < 5e-4
    # reading between pixels costs about 1 % of the contrast
    assert abs(np.exp(a) / 0.6 - 1) < 0.02
    assert abs(np.exp(a) * 128 + b - (0.6 * 128 + 15)) < 0.3


def main():
    f, uv, turn = texture(1), pixels(256), np.arange(8) * np.pi / 4
    P1 = pyramid(f(uv).reshape(256, 256))
    print("patches within 0.1 px     1 level   4 levels   search first")
    for size in (8, 16, 32, 40):
        ok = np.zeros(3, int)
        for shift in size * np.stack([np.cos(turn), np.sin(turn)], 1):
            P2 = pyramid(f(uv - shift).reshape(256, 256))
            for c in pixels(256, 35, 110):
                for k, n in enumerate((1, 4, 4)):
                    A = search(P1, P2, c) if k == 2 else np.eye(3)
                    A = track(P1[:n], P2[:n], c, A, free=[4, 5])
                    ok[k] += np.hypot(*(A[:2, 2] - shift)) < 0.1
        print(f"  shift {size:2d} px {ok[0]:15d}/32{ok[1]:8d}/32"
              f"{ok[2]:12d}/32")

    scenes = [scene([0.4, 0, 0, 0, 0, 0], seed) for seed in range(6)]
    print("camera moved 0.4 m, 6 walls  within 2 mm   median  residual")
    for what, levels, gain, bias, light in (
            ("4 levels", 4, 1, 0, True), ("1 level", 1, 1, 0, True),
            ("4 levels, 0.95 I", 4, 0.95, 0, True),
            ("  without a and b", 4, 0.95, 0, False),
            ("4 levels, 0.6 I + 15", 4, 0.6, 15, True),
            ("  without a and b", 4, 0.6, 15, False)):
        out = []
        for I1, I2, uv, z, T in scenes:
            P2 = pyramid(gain * I2 + bias, levels)
            Te, _, rms = align(pyramid(I1, levels), P2, uv, z, light)
            out.append((error(Te, T), rms))
        mm, rms = np.median(out, 0)
        found = sum(e < 2 for e, _ in out)
        print(f"  {what:22}{found:12d}/6{mm:9.1f} mm{rms:7.1f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
