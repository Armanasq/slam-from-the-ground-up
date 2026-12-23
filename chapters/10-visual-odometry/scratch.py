"""Chapter 10 from scratch: visual odometry on a synthetic road, with two
cameras and with one. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.spatial.transform import Rotation

F, B = 718.856, 0.537  # KITTI 00: focal length (px), baseline (m)
C = np.array([607.193, 185.216])  # principal point, half the image (px)
NOISE = 0.5  # px, on every coordinate


def project(T, X):
    """Pixels (n, 2) and camera points (n, 3) of world points X, for the
    world-to-camera pose T (4, 4)."""
    p = X @ T[:3, :3].T + T[:3, 3]
    return F * p[:, :2] / p[:, 2:] + C, p


def hat(v):
    """(n, 3) vectors to (n, 3, 3) matrices with hat(v) w = v x w."""
    x, y, z = v.T
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 3, 3)


def linear(T, X, u):
    """Residuals (n, 2) and their derivative (n, 2, 6) in the step d of
    T Exp(d), d = (translation, rotation)."""
    v, p = project(T, X)
    J = np.zeros((len(X), 2, 3))
    J[:, 0, 0] = J[:, 1, 1] = F / p[:, 2]
    J[:, :, 2] = -(v - C) / p[:, 2:]
    R = np.tile(T[:3, :3], (len(X), 1, 1))
    return v - u, J @ np.concatenate([R, -R @ hat(X)], 2)


def refine(T, X, u, S=None, iters=20, k=2.0):
    """Robust Gauss-Newton: a point more than k sigma off counts less.
    S (n, 3): one sigma of each map point, along the ray that measured it.
    Returns the pose and the covariance (6, 6) of d."""
    for _ in range(iters):
        r, J = linear(T, X, u)
        A = np.concatenate([J, r[:, :, None]], 2) / NOISE  # J and r
        if S is not None:  # moving the point or the camera: the same J
            g = np.einsum("nki,ni->nk", A[:, :, :3], S)
            q = np.sqrt(1 + (g**2).sum(1))
            # A becomes (I + g g')^(-1/2) A, whitening both noises
            along = np.einsum("nk,nkj->nj", g, A) / (q * (q + 1))[:, None]
            A = A - g[:, :, None] * along[:, None]
        w = 1 / np.maximum(1, np.linalg.norm(A[:, :, 6], axis=1) / k)
        A = (A * np.sqrt(w)[:, None, None]).reshape(-1, 7)
        H = A.T @ A
        H, d = H[:6, :6], np.linalg.solve(H[:6, :6], -H[:6, 6])
        step = np.eye(4)
        step[:3, :3] = Rotation.from_rotvec(d[3:]).as_matrix()
        step[:3, 3] = d[:3]  # equals Exp to first order, and d goes to 0
        T = T @ step
        if np.abs(d).max() < 1e-5:
            break
    return T, np.linalg.inv(H)


def from_stereo(T, u, right):
    """World points and depths from left pixels and right columns (n,)."""
    z = F * B / (u[:, 0] - right)
    p = np.c_[(u - C) / F * z[:, None], z]
    return (p - T[:3, 3]) @ T[:3, :3], z


def from_two_views(Ta, ua, T, u):
    """World points seen at ua from the poses Ta (n, 3, 4), one for each
    point, and at u from the one pose T; and the angle between the rays."""
    Tb = np.tile(T[:3], (len(u), 1, 1))
    A = np.stack([(q[:, i, None] - C[i]) / F * P[:, 2] - P[:, i]
                  for P, q in ((Ta, ua), (Tb, u)) for i in (0, 1)], 1)
    X = np.linalg.svd(A)[2][:, -1]
    X = X[:, :3] / X[:, 3:]
    a, b = (X + np.einsum("nji,nj->ni", P[:, :, :3], P[:, :, 3])
            for P in (Ta, Tb))
    side = np.linalg.norm(np.cross(a, b), axis=1)
    return X, np.degrees(np.arctan2(side, (a * b).sum(1)))


def road(seed, length=100, far=40, near=3, noise=NOISE):
    """A camera moves 1 m per frame along z. Returns the landmarks, and
    per frame the ids, left pixels and right columns of what it sees."""
    rng = np.random.default_rng(seed)
    n = 4 * (length + far)
    X = np.c_[rng.uniform(4, 15, n) * rng.choice([-1, 1], n),
              rng.uniform(-6, 2, n), rng.uniform(0, length + far, n)]
    frames = []
    for k in range(length + 1):
        T = np.eye(4)
        T[2, 3] = -k
        u, p = project(T, X)
        ok = (p[:, 2] > near) & (p[:, 2] < far) & (np.abs(u - C) < C).all(1)
        u, z = u[ok], p[ok, 2]
        right = u[:, 0] - F * B / z + rng.normal(0, noise, len(z))
        u = u + rng.normal(0, noise, u.shape)
        frames.append((np.flatnonzero(ok), u, right))
    return X, frames


def odometry(frames, n, depth="fresh", gate=0.0, weigh=False):
    """Poses (frames, 4, 4) and the map M (n, 3). Every frame is placed
    against M and then changes it. fresh: only what this frame measures.
    first: each point keeps its first depth. mean: the weighted mean of
    all its depths. filter: the same, corrected in pixels of disparity.
    mono: no right image, each point from its first view and this one, if
    the rays are more than `gate` degrees apart. weigh, for mono: tell the
    pose solver how uncertain every point is."""
    M, W, seen = np.full((n, 3), np.nan), np.zeros(n), np.zeros(n, bool)
    Ta, ua = np.zeros((n, 3, 4)), np.zeros((n, 2))
    S, T, poses = np.zeros((n, 3)), np.eye(4), []
    for k, (ids, u, right) in enumerate(frames):
        old = ~np.isnan(M[ids, 0])
        if k == 1 and depth == "mono":
            T = T.copy()
            T[2, 3] = -1  # the first step is 1 m because we say so
        elif k:
            guess = T @ np.linalg.inv(poses[-2]) @ T if k > 1 else T
            i = ids[old]
            T, _ = refine(guess, M[i], u[old], S[i] if weigh else None)
        poses.append(T)
        here = -T[:3, :3].T @ T[:3, 3]
        if depth == "mono":
            i, v = ids[seen[ids]], u[seen[ids]]
            if k:
                X, turn = from_two_views(Ta[i], ua[i], T, v)
                ok = (turn > gate) & (X @ T[2, :3] + T[2, 3] > 0)
                M[i[ok]] = X[ok]
                # depth over angle, times the noise of the angle
                far = 2**0.5 * NOISE / F / np.radians(turn[ok])
                S[i[ok]] = (X[ok] - here) * far[:, None]
            i, v = ids[~seen[ids]], u[~seen[ids]]
            Ta[i], ua[i], seen[i] = T[:3], v, True
        else:
            X, z = from_stereo(T, u, right)
            if depth == "fresh":
                M[:] = np.nan
            elif depth == "first":
                X[old] = M[ids[old]]
            elif depth == "mean":  # sigma of a depth grows with z^2
                w = 1 / z**4
                X = np.nan_to_num(M[ids]) * W[ids, None] + X * w[:, None]
                W[ids] += w
                X = X / W[ids, None]
            else:  # "filter": correct each depth in pixels of disparity
                i, X0, z0 = ids[old], M[ids[old]], z.copy()
                z0[old] = X0 @ T[2, :3] + T[2, 3]
                w = 1 / z0**4
                W[ids] += w
                gain = (w / W[ids])[old]
                miss = u[old, 0] - right[old] - F * B / z0[old]
                step = -gain * miss * z0[old] ** 2 / F / B
                X[old] = X0 + (X0 - here) / z0[old, None] * step[:, None]
            M[ids] = X
    return np.array(poses), M


def centres(poses):
    """Camera positions (k, 3) in the world."""
    return np.array([-T[:3, :3].T @ T[:3, 3] for T in poses])


def turned():
    """A pose away from the origin and turned, and 60 points it sees."""
    T, rng = np.eye(4), np.random.default_rng(0)
    T[:3, :3] = Rotation.from_rotvec([0.3, 2.0, -0.4]).as_matrix()
    T[:3, 3] = [40, -3, 75]
    p = rng.uniform([-6, -2, 5], [6, 2, 20], (60, 3))
    return T, (p - T[:3, 3]) @ T[:3, :3]


def test_one_point_by_hand():
    X, u = np.array([[4.703, -0.748, 10.505]]), np.array([[959.0, 131]])
    r, J = linear(np.eye(4), X, u)
    np.testing.assert_allclose(r, [[-30, 3]], atol=0.05)
    want = [[68.43, 0, -30.64, 22.93, 862.92, 51.22],
            [0, 68.43, 4.88, -722.51, -22.93, 321.81]]
    # X is rounded to 1 mm, which moves an entry by up to 0.04
    np.testing.assert_allclose(J[0], want, atol=0.04)


def test_pose_from_a_poor_start():
    T, X = turned()
    u = project(T, X)[0]
    start = T.copy()
    start[:3, :3] = Rotation.from_rotvec([0, 0.05, 0.05]).as_matrix()
    start[:3, :3] = T[:3, :3] @ start[:3, :3]
    start[:3, 3] += [0.5, 0.2, -1]
    np.testing.assert_allclose(refine(start, X, u)[0], T, atol=1e-8)
    u[:6] += 80  # one match in ten is wrong
    out = refine(start, X, u)[0]
    assert np.linalg.norm(centres([out]) - centres([T])) < 0.05


def test_covariance_against_many_runs():
    T, X = turned()
    u, rng = project(T, X)[0], np.random.default_rng(1)
    rays = 0.02 * (X - centres([T]) + [3, 1, 2])
    # exact points, then 2 % of error in the depth from another camera
    for S in (None, rays):
        d = []
        for _ in range(200):
            Y = X if S is None else X + S * rng.normal(size=(60, 1))
            v = u + rng.normal(0, NOISE, u.shape)
            E, P = refine(T, Y, v, S, k=9)
            E = np.linalg.inv(T) @ E
            turn = Rotation.from_matrix(E[:3, :3]).as_rotvec()
            d.append(np.r_[E[:3, 3], turn])
        ratio = np.std(d, 0) / np.sqrt(np.diag(P))
        np.testing.assert_allclose(ratio, 1, atol=0.15)


def test_filter_equals_the_mean_disparity():
    # a camera that stands still sees 30 points 40 m away 100 times
    rng = np.random.default_rng(2)
    u = rng.uniform(0, 2 * C, (30, 2))
    d = F * B / 40 + rng.normal(0, 2**0.5 * NOISE, (100, 30))
    frames = [(np.arange(30), u, u[:, 0] - e) for e in d]
    z = {k: odometry(frames, 30, k)[1][:, 2] for k in ("mean", "filter")}
    want = F * B / d.mean(0)
    np.testing.assert_allclose(z["filter"], want, rtol=0.01)
    assert np.median(z["mean"] / want) < 0.99


def test_two_rays_by_hand():
    # cameras 2 m apart, a point 1 m ahead of their middle: 90 degrees
    Ta, Tb = np.eye(4), np.eye(4)
    Tb[0, 3] = -2
    X = np.array([[1.0, 0, 1]])
    ua, ub = project(Ta, X)[0], project(Tb, X)[0]
    got, turn = from_two_views(Ta[None, :3], ua, Tb, ub)
    np.testing.assert_allclose(got, X, atol=1e-12)
    np.testing.assert_allclose(turn, 90)


def test_no_noise_no_drift():
    X, frames = road(0, 60, noise=0)
    for depth in ("fresh", "first", "mean", "filter", "mono"):
        c = centres(odometry(frames, len(X), depth)[0])
        want = np.arange(61)[:, None] * [0, 0, 1]
        np.testing.assert_allclose(c, want, atol=1e-6)


def main():
    runs = [road(seed) for seed in range(10)]
    print("position error (m) after        12     25     50    100 m")
    for name, kw in (("fresh map every frame", {}),
                     ("first depth kept", {"depth": "first"}),
                     ("mean of all depths", {"depth": "mean"}),
                     ("filtered in disparity", {"depth": "filter"})):
        e = [centres(odometry(f, len(X), **kw)[0]) for X, f in runs]
        e = np.array(e) - np.arange(101)[:, None] * [0, 0, 1]
        e = np.sqrt((e**2).sum(2).mean(0))
        print(f"{name:<25}", *(f"{e[k]:6.2f}" for k in (12, 25, 50, 100)))
    rng = np.random.default_rng(0)
    for near, far in ((5, 15), (60, 180)):
        u, z = rng.uniform(0, 2 * C, (100, 2)), rng.uniform(near, far, 100)
        X = np.c_[(u - C) / F * z[:, None], z]
        s = np.sqrt(np.diag(refine(np.eye(4), X, u)[1]))
        print(f"100 points at {near:2} to {far:3} m: sigma of the position "
              f"{100 * s[:3].max():4.1f} cm, of the angles "
              f"{np.degrees(s[3:].max()):.3f} deg")
    print("one camera: estimated length of the 10 m after 30, 50 and 70 m,"
          "\nmedian (least to most) of 10 runs")
    for name, kw in (("every point", {}), ("rays over 1 deg", {"gate": 1}),
                     ("points weighted", {"weigh": True})):
        c = [centres(odometry(f[:81], len(X), "mono", **kw)[0])
             for X, f in runs]
        m = np.linalg.norm(np.diff(np.array(c)[:, ::10], axis=1), axis=2)
        cells = (f"{np.median(m[:, i]):5.2f} ({m[:, i].min():.1f} to "
                 f"{m[:, i].max():.1f})" for i in (3, 5, 7))
        print(f"{name:<15}", *cells)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
