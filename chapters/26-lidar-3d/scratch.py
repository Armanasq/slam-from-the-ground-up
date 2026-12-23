"""Chapter 26 from scratch: LiDAR odometry in the style of KISS-ICP, on
sweeps of a synthetic street. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

DT = 0.1  # one sweep, and one frame, in seconds
RANGE = 30.0  # the sensor sees no farther, in metres


def exp(phi):
    """Rotation vectors, (3,) or (n, 3), to rotation matrices."""
    return Rotation.from_rotvec(phi).as_matrix()


def apply(T, P):
    """The points P (n, 3) moved by the pose T (4, 4)."""
    return P @ T[:3, :3].T + T[:3, 3]


def drive(turn, seconds=5, speed=lambda t: 8 * np.clip(t / 2, 0, 1)):
    """A car that turns with turn(t) rad/s, at first from rest to 8 m/s
    in 2 s. Returns a function from times (n,) to the sensor's poses."""
    t = np.arange(-DT, seconds, 1e-3)
    yaw = np.cumsum(turn(t)) * 1e-3
    step = speed(t) * 1e-3 * np.array([np.cos(yaw), np.sin(yaw)])
    x, y = np.cumsum(step, axis=1)

    def pose(at):
        a = np.interp(at, t, yaw)
        p = np.c_[np.interp(at, t, x), np.interp(at, t, y), 0 * a + 1.8]
        return exp(np.c_[0 * a, 0 * a, a]), p

    return pose


def cast(O, D, boxes):
    """Distance along the rays O + d D, both (n, 3), to the first of the
    boxes (m, 2, 3), given by lowest and highest corner; inf if none."""
    D = np.where(D == 0, 1e-12, D)[:, None]
    a, b = ((boxes[:, i] - O[:, None]) / D for i in (0, 1))
    enter, leave = np.minimum(a, b).max(2), np.maximum(a, b).min(2)
    hit = (enter < leave) & (enter > 0)
    return np.where(hit, enter, np.inf).min(1)


def sweep(pose, k, boxes, rng, noise=0.0, rings=False):
    """Sweep k, centred on time k DT. Every point is in the frame of the
    sensor at its own time. Returns points and sweep fractions. The beams
    look up or down at random, or always at the same 16 angles."""
    s = np.linspace(0, 1, 240, endpoint=False).repeat(16)
    up = np.radians(rng.uniform(-15, 15, len(s)))
    if rings:
        up = np.tile(np.radians(np.linspace(-15, 15, 16)), 240)
    az = 2 * np.pi * s
    D = np.c_[np.cos(up) * np.cos(az), np.cos(up) * np.sin(az), np.sin(up)]
    R, p = pose((k + s - 0.5) * DT)
    d = cast(p, np.einsum("nij,nj->ni", R, D), boxes)
    ok = d < RANGE
    d = d[ok] + rng.normal(0, noise, ok.sum())
    return D[ok] * d[:, None], s[ok]


def deskew(P, s, motion, s_ref=0.5):
    """Points at sweep fractions s, moved to the sensor frame at s_ref, if
    the sensor repeats the last frame's motion (4, 4)."""
    a = (s - s_ref)[:, None]
    phi = Rotation.from_matrix(motion[:3, :3]).as_rotvec()
    return np.einsum("nij,nj->ni", exp(a * phi), P) + a * motion[:3, 3]


def thin(P, size):
    """The first point in every cube of the given size."""
    key = np.floor(P / size).astype(int)
    return P[np.sort(np.unique(key, axis=0, return_index=True)[1])]


class VoxelMap:
    """At most `most` points per 1 m cube. A dict takes a cube to its row
    in one big array. Row 0 stays empty: it answers for unknown cubes."""

    def __init__(self, most=8, rows=30000):
        self.most, self.row = most, {}
        self.P = np.full((rows, most, 3), np.inf)
        self.count = np.zeros(rows, int)

    def key(self, P):
        """One integer per cube, 21 bits for each axis."""
        x, y, z = np.moveaxis(np.floor(P).astype(np.int64) + 2**20, -1, 0)
        return (x << 42) | (y << 21) | z

    def add(self, P):
        for k, p in zip(self.key(P).tolist(), P):
            r = self.row.setdefault(k, len(self.row) + 1)
            if self.count[r] < self.most:
                self.P[r, self.count[r]] = p
                self.count[r] += 1

    def nearest(self, X, k=1):
        """Distances (n, k) and places (n, k, 3) of the k map points nearest
        to each x, searched in the 27 cubes around it."""
        g = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
        cube = self.key(X[:, None] + g)
        rows = [self.row.get(i, 0) for i in cube.ravel().tolist()]
        C = self.P[np.reshape(rows, cube.shape)].reshape(len(X), -1, 3)
        d = ((C - X[:, None]) ** 2).sum(2)
        j, n = np.argpartition(d, k)[:, :k], np.arange(len(X))[:, None]
        return np.sqrt(d[n, j]), C[n, j]


def step(X, Q, w, o, N=None):
    """Gauss-Newton step (rho, phi) that takes the points X to Q with the
    weights w, turning about o. Returns it with H (6, 6). With normals N
    (n, 3) only the distance along the normal counts."""
    J = np.zeros((len(X), 3, 6))
    J[:, :, :3] = np.eye(3)
    # a column is e_k x (x - o): where a small turn about axis k moves x
    J[:, :, 3:] = np.cross(np.eye(3), (X - o)[:, None]).swapaxes(1, 2)
    r = X - Q
    if N is not None:
        J, r = np.einsum("nk,nkj->nj", N, J), (N * r).sum(1)
    J, r = J.reshape(-1, 6), r.ravel()
    W = w.repeat(len(r) // len(w))[:, None]
    H = J.T @ (W * J)
    return np.linalg.solve(H, -J.T @ (W[:, 0] * r)), H


def planes(world, X, sigma):
    """The plane through the five map points nearest to each x: which x
    have one, its centre and its normal."""
    d, C = world.nearest(X, 5)
    ok = d.max(1) < 3 * sigma
    m = C[ok].mean(1)
    C = C[ok] - m[:, None]
    lam, V = np.linalg.eigh(np.einsum("nki,nkj->nij", C, C))
    flat = (lam[:, 0] < 0.1 * lam[:, 1]) & (lam[:, 1] > 0.05 * lam[:, 2])
    ok[ok] = flat
    return ok, m[flat], V[flat, :, 0]


def register(P, world, T, sigma, flat=False, iters=10):
    """Scan P to the map from the guess T, to points or, with flat, to
    planes. Pairs farther apart than 3 sigma are dropped, the rest get
    Geman-McClure weights. Returns the pose and H."""
    for _ in range(iters):
        X, N = apply(T, P), None
        if flat:
            ok, Q, N = planes(world, X, sigma)
            d = ((X[ok] - Q) * N).sum(1)
        else:
            d, Q = (a[:, 0] for a in world.nearest(X))
            ok = d < 3 * sigma
            d, Q = d[ok], Q[ok]
        w = (sigma**2 / (sigma**2 + d**2)) ** 2
        xi, H = step(X[ok], Q, w, T[:3, 3], N)
        T = T.copy()
        # from_matrix gives back a true rotation, so T stays on SO(3)
        R = Rotation.from_matrix(exp(xi[3:]) @ T[:3, :3])
        T[:3, :3] = R.as_matrix()
        T[:3, 3] += xi[:3]
        if np.abs(xi).max() < 1e-4:
            break
    return T, H


def surprise(E):
    """How far a wrong prediction E (4, 4) can move a point at RANGE."""
    a = Rotation.from_matrix(E[:3, :3]).magnitude()
    return np.linalg.norm(E[:3, 3]) + 2 * RANGE * np.sin(a / 2)


def odometry(scans, correct=True, first=2.0, flat=False):
    """Poses (n, 4, 4) of the sweeps, in the frame of the first. sigma
    starts at first and follows the errors of the prediction. Returns
    also how much of H, at worst, speaks for a direction of motion."""
    world, motion, seen = VoxelMap(), np.eye(4), [first]
    poses, weak = [np.eye(4)], []
    for k, (P, s) in enumerate(scans):
        P = thin(deskew(P, s, motion) if correct else P, 0.5)
        if k:
            guess = poses[-1] @ motion
            sigma = np.sqrt(np.mean(np.square(seen)))
            T, H = register(thin(P, 3.0), world, guess, sigma, flat)
            e = surprise(np.linalg.inv(guess) @ T)
            if e > 0.1:  # a good guess teaches nothing about bad ones
                seen.append(e)
            motion = np.linalg.inv(poses[-1]) @ T
            poses.append(T)
            lam = np.linalg.eigvalsh(H[:3, :3])
            weak.append(lam[0] / lam.sum())
        world.add(apply(poses[-1], P))
    return np.array(poses), np.mean(weak)


def street():
    """The ground and 40 buildings on both sides of the x axis."""
    rng = np.random.default_rng(0)
    c = np.c_[np.arange(40) // 2 * 12.0 - 20, np.tile([16, -16], 20)]
    c = np.c_[c + rng.uniform(-3, 3, (40, 2)), np.zeros(40)]
    h = rng.uniform([2, 2, 3], [5, 5, 12], (40, 3))
    ground = [[[-500, -500, -1], [500, 500, 0]]]
    return np.concatenate([ground, np.stack([c - h, c + h], 1)])


def tunnel():
    """Ground, two walls and a roof, 1 km long and with no feature."""
    lo = [[-500, -9, -1], [-500, -9, 0], [-500, 5, 0], [-500, -9, 6]]
    hi = [[500, 9, 0], [500, -5, 9], [500, 9, 9], [500, 9, 9]]
    return np.stack([lo, hi], 1).astype(float)


def truth(pose, n):
    """The first n poses, seen from the first one."""
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = pose(np.arange(n) * DT)
    return np.linalg.inv(T[0]) @ T


def test_deskew_by_hand():
    motion = np.eye(4)
    motion[:3, :3], motion[0, 3] = exp([0, 0, 0.02]), 0.8
    P = deskew(np.array([[10.0, 5, 0]]), np.array([0.9]), motion)
    np.testing.assert_allclose(P, [[10.27968, 5.07984, 0]], atol=1e-5)
    # as a surprise: 0.8 m, and 30 m times 0.02 rad
    np.testing.assert_allclose(surprise(motion), 1.4, atol=1e-4)


def test_deskew_of_a_steady_turn():
    pose = drive(lambda t: 0 * t + 1, 1, lambda t: 0 * t + 8)
    P, s = sweep(pose, 5, street(), np.random.default_rng(0))
    R, p = pose((5 + s - 0.5) * DT)
    exact = np.einsum("nij,nj->ni", R, P) + p
    T = truth(pose, 6)
    motion = np.linalg.inv(T[4]) @ T[5]
    R, p = pose(np.array([5 * DT]))
    off = [np.linalg.norm(X @ R[0].T + p - exact, axis=1).max()
           for X in (deskew(P, s, motion), P)]
    # 1.5 |omega x v| tau^2, with 1 rad/s, 8 m/s and 0.05 s
    assert off[0] < 0.031 and off[1] > 1


def test_map_against_kdtree():
    M, X = np.random.default_rng(0).uniform(-5, 5, (2, 3000, 3))
    world = VoxelMap(most=50)
    world.add(M)
    d, Q = (a[:, 0] for a in world.nearest(X))
    ref, j = cKDTree(M).query(X)
    near = ref < 1  # one cube: farther neighbours may be missed
    assert near.sum() > 2500
    np.testing.assert_allclose(d[near], ref[near])
    np.testing.assert_allclose(Q[near], M[j[near]])


def test_step_finds_a_tiny_motion():
    # 500 m from where the drive began, as in a real map
    P = np.random.default_rng(0).normal(0, 10, (50, 3)) + [500, 0, 0]
    o, phi, rho = P[0], np.array([1e-4, 2e-4, 3e-4]), np.array([1, 2, 3])
    Q = (P - o) @ exp(phi).T + o + rho
    xi, H = step(P, Q, np.ones(50), o)
    np.testing.assert_allclose(xi, np.r_[rho, phi], atol=1e-5)
    N = np.random.default_rng(1).normal(size=(50, 3))
    N /= np.linalg.norm(N, axis=1)[:, None]
    np.testing.assert_allclose(step(P, Q, np.ones(50), o, N)[0],
                               np.r_[rho, phi], atol=1e-5)
    # to points, the translation part of H is the same in every place
    np.testing.assert_allclose(H[:3, :3], 50 * np.eye(3))


def test_planes_of_a_slope():
    M = np.random.default_rng(0).uniform(0, 5, (4000, 3))
    M[:, 2] = 0.5 * M[:, 0]
    world = VoxelMap(most=50)
    world.add(M)
    ok, C, N = planes(world, M[::50] + [0, 0, 0.1], 0.2)
    assert ok.mean() > 0.8 and np.abs(C[:, 2] - 0.5 * C[:, 0]).max() < 1e-9
    n = np.array([-0.5, 0, 1]) / 1.25**0.5
    np.testing.assert_allclose(np.abs(N @ n), 1)


def test_register_past_outliers():
    g = np.arange(-10, 11, 2.0)
    M = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3)
    W, guess, T = VoxelMap(), np.eye(4), np.eye(4)
    W.add(M)
    guess[:3, :3] = exp([0, 0, 2.0])
    T[:3, :3] = exp([0.02, 0, 0]) @ guess[:3, :3]
    T[:3, 3] = [0.1, -0.2, 0.1]
    P = M.copy()
    P[::10] += [0.6, 0, 0]  # 0.6 m off: weight 0.04 for sigma 0.3
    P[5::10] += [0, 40, 0]  # nothing there: no pair
    out = register(apply(np.linalg.inv(T), P), W, guess, 0.3, iters=30)[0]
    np.testing.assert_allclose(out, T, atol=0.005)


def main():
    def report(name, world, turn, rings=False, n=30, **options):
        pose, rng = drive(turn), np.random.default_rng(0)
        scans = [sweep(pose, k, world, rng, 0.02, rings) for k in range(n)]
        G = truth(pose, n)
        line = f"{name:20} {G[-1, 0, 3]:5.1f}"
        for flat in (False, True):
            E, weak = odometry(scans, flat=flat, **options)
            d = np.linalg.norm((E - G)[:, :3, 3], axis=1)
            line += f" | {E[-1, 0, 3]:5.1f} {np.sqrt((d**2).mean()):6.2f}"
        print(f"{line} {weak:8.3f}")

    def bends(t):
        # left and right, up to 1 rad/s, and not turning while at rest
        return np.clip(t / 2, 0, 1) * np.cos(2 * t)

    print("metres forward, rms:  true |  to points   |  to planes  weakest")
    report("bends", street(), bends)
    report("bends, no de-skew", street(), bends, correct=False)
    report("straight, sigma 2", street(), np.zeros_like)
    report("straight, sigma 0.5", street(), np.zeros_like, first=0.5)
    report("straight, 16 rings", street(), np.zeros_like, rings=True)
    report("tunnel", tunnel(), np.zeros_like)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
