"""Chapter 24 from scratch: neighbours in a grid, normals, and ICP with
two costs, on scenes made of planes. Run it: python scratch.py"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

NOISE = 0.01  # m, on every coordinate of every point


def box(lo, hi):
    """The six faces of a box as (corner, edge, edge)."""
    lo, d = np.array(lo, float), np.diag(np.subtract(hi, lo))
    return [(c, d[i], d[j]) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
            for c in (lo, lo + d[k])]


def room():
    return (box([-5, -3, -1], [5, 3, 2]) + box([-3, -3, -1], [-2, -2, 1])
            + box([1, 1, -1], [3, 2, 0]))


def tube():
    """A corridor along x: floor, ceiling, two walls and no ends."""
    f = box([-20, -2, -1], [20, 2, 2])
    return f[:2] + f[4:]


def scan(faces, n, rng, noise=NOISE):
    """n points spread evenly over the faces, and their true normals."""
    N = np.array([np.cross(a, b) for _, a, b in faces])
    area = np.linalg.norm(N, axis=1)
    k = rng.choice(len(faces), n, p=area / area.sum())
    C, A, B = (np.array(x)[k] for x in zip(*faces))
    u, v = rng.uniform(size=(2, n, 1))
    P = C + u * A + v * B + noise * rng.normal(size=(n, 3))
    return P, (N / area[:, None])[k]


def pairs(P, Q, r):
    """All pairs (i, j) with |P[i] - Q[j]| < r, and their distances,
    sorted by i and then by distance."""
    # half a cell to spare, or rounding puts the first point in cell 0
    lo = np.minimum(P.min(0), Q.min(0)) - 1.5 * r
    cp, cq = (np.floor((X - lo) / r).astype(int) for X in (P, Q))
    size = np.maximum(cp.max(0), cq.max(0)) + 2
    kq = np.ravel_multi_index(cq.T, size)
    # points of cell k are order[first[k] : first[k + 1]]
    order, out = np.argsort(kq), []
    first = np.r_[0, np.cumsum(np.bincount(kq, minlength=np.prod(size)))]
    # a point closer than r is in the same cell or in one next to it
    for step in np.ndindex(3, 3, 3):
        kp = np.ravel_multi_index((cp + step - 1).T, size)
        a, b = first[kp], first[kp + 1]
        i = np.repeat(np.arange(len(P)), b - a)
        j = np.arange(len(i)) - np.repeat(np.cumsum(b - a) - b, b - a)
        d = np.linalg.norm(P[i] - Q[order[j]], axis=1)
        out.append(np.array([i, order[j], d])[:, d < r])
    i, j, d = np.hstack(out)
    s = np.lexsort((d, i))
    return i[s].astype(int), j[s].astype(int), d[s]


def nearest(P, Q, r):
    """(i, j): Q[j] is the nearest point to P[i], if closer than r."""
    i, j, _ = pairs(P, Q, r)
    i, first = np.unique(i, return_index=True)
    return i, j[first]


def normals(Q, r):
    """Unit normals: the direction in which the neighbours within r
    spread least. Also that spread as a standard deviation."""
    i, j, _ = pairs(Q, Q, r)
    n = np.bincount(i)[:, None]

    def mean(X):
        return np.stack([np.bincount(i, x) for x in X.T], 1) / n

    M = mean(Q[j])
    D = Q[j] - M[i]
    C = mean((D[:, :, None] * D[:, None]).reshape(-1, 9)).reshape(-1, 3, 3)
    w, V = np.linalg.eigh(C)
    return V[:, :, 0], np.sqrt(np.maximum(w[:, 0], 0))


def closed_form(P, Q):
    """R, t that minimise the sum of |Q - R P - t|^2."""
    p, q = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - q).T @ (P - p))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return R, q - R @ p


def plane_terms(P, Q, N):
    """Distances of P to the planes (Q, N), and their derivatives (n, 6)
    in a shift and a small turn of P about the origin."""
    return ((P - Q) * N).sum(1), np.hstack([N, np.cross(P, N)])


def icp(P, Q, N=None, R=np.eye(3), t=np.zeros(3), r=1.0, floor=0.0,
        rounds=60):
    """Moves P onto Q. With normals N of Q it minimises the distance to
    planes, else to points. Directions with less information per point
    than floor keep the start. Returns R, t, H, the distances left."""
    # turns are measured at arm's length, so that H has one unit
    L = np.linalg.norm(P - P.mean(0), axis=1).mean()
    H = np.zeros((6, 6))
    for _ in range(rounds):
        X, r = P @ R.T + t, max(0.8 * r, 0.3)
        i, j = nearest(X, Q, r)
        if N is None:
            dR, dt = closed_form(X[i], Q[j])
            e = np.linalg.norm(X[i] - Q[j], axis=1)
        else:
            e, J = plane_terms(X[i], Q[j], N[j])
            H = J.T @ J
            S = np.r_[np.ones(3), np.full(3, 1 / L)]
            w, V = np.linalg.eigh(H * S * S[:, None])
            V = V[:, w > max(floor, 1e-12) * len(i)]
            x = S * (V @ np.linalg.solve(V.T @ (H * S * S[:, None]) @ V,
                                         -V.T @ (S * (J.T @ e))))
            dR, dt = Rot.from_rotvec(x[3:]).as_matrix(), x[:3]
        R, t = dR @ R, dR @ t + dt
        if np.abs(dt).max() + np.abs(dR - np.eye(3)).max() < 1e-7:
            break
    return R, t, H, e


def translation_information(H):
    """Eigenvalues and vectors of the information about the shift when
    the turn is unknown."""
    A, B, D = H[:3, :3], H[:3, 3:], H[3:, 3:]
    return np.linalg.eigh(A - B @ np.linalg.solve(D, B.T))


def test_closed_form_by_hand():
    # the three pairs of the chapter, one of them moved by 0.3 m
    P = np.array([[2, 0, 0], [-1, 2, 0], [-1, -2, 0.0]])
    R, t = closed_form(P, np.array([[1, 4, 0], [-1, 1, 0], [3, 1.3, 0]]))
    angle = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    np.testing.assert_allclose([angle, *t], [92.507702, 1, 2.1, 0],
                               atol=1e-6)
    # opposite faces of a box 6 x 4 x 2: turn it about its short axis
    P = np.vstack([np.diag([3, 2, 1.0]), -np.diag([3, 2, 1.0])])
    np.testing.assert_allclose(closed_form(P, -P)[0], np.diag([-1, -1, 1]),
                               atol=1e-12)


def test_neighbours_against_scipy():
    from scipy.spatial import cKDTree

    P, Q = np.random.default_rng(0).uniform(0, 5, (2, 400, 3))
    i, j = nearest(P, Q, 0.7)
    d, k = cKDTree(Q).query(P, distance_upper_bound=0.7)
    np.testing.assert_array_equal(i, np.flatnonzero(d < 0.7))
    np.testing.assert_array_equal(j, k[i])


def test_normals_of_planes():
    Q, N = scan(room()[:6], 4000, np.random.default_rng(0))
    est, _ = normals(Q, 0.5)
    inner = ((Q > [-4.4, -2.4, -0.4]) & (Q < [4.4, 2.4, 1.4])).sum(1) == 2
    tilt = np.linalg.norm(np.cross(est, N), axis=1)[inner]
    # a disc of radius r with n points: noise / (r / 2 sqrt(n)) per axis
    n = 4000 / 216 * np.pi * 0.5**2
    by_hand = 1.18 * NOISE / (0.5 / 2 * np.sqrt(n))
    assert 0.7 < np.median(tilt) / by_hand < 1.4


def test_plane_derivative():
    P, Q, N = np.random.default_rng(0).normal(size=(3, 7, 3))
    J, h = [], 1e-6
    for x in np.eye(6) * h:
        T = Rot.from_rotvec(x[3:])
        a = plane_terms(T.apply(P) + x[:3], Q, N)[0]
        b = plane_terms(T.inv().apply(P) - x[:3], Q, N)[0]
        J.append((a - b) / (2 * h))
    J = np.array(J).T
    np.testing.assert_allclose(J, plane_terms(P, Q, N)[1], atol=1e-8)
    # information without the turn is the inverse of a covariance block
    C = np.linalg.inv(J.T @ J)[:3, :3]
    np.testing.assert_allclose(translation_information(J.T @ J)[0],
                               np.linalg.eigvalsh(np.linalg.inv(C)))


def test_same_points_come_back():
    # start 14 cm and 6 degrees off, far from the origin
    Q, _ = scan(room(), 2000, np.random.default_rng(0))
    T, s = Rot.from_rotvec([0.1, 0.2, 1]), np.array([30, -20, 5.0])
    R0 = (Rot.from_rotvec([0.02, 0.05, 0.1]) * T).as_matrix()
    P, Q = T.inv().apply(Q), Q + s
    for N, rounds in (None, 60), (normals(Q, 0.6)[0], 10):
        R, t, _, _ = icp(P, Q, N, R0, s + [0.1, -0.1, 0],
                         rounds=rounds)
        np.testing.assert_allclose(R, T.as_matrix(), atol=1e-6)
        np.testing.assert_allclose(t, s, atol=1e-6)


def two_scans(faces, rng):
    """Two scans of the same faces from the same place. Of the second,
    points whose neighbours do not lie in a plane are left out."""
    Q, _ = scan(faces, 6000, rng)
    N, spread = normals(Q, 0.5)
    return scan(faces, 1500, rng)[0], Q[spread < 0.02], N[spread < 0.02]


def yaw(a):
    return Rot.from_euler("z", a, degrees=True).as_matrix()


def many_starts(P, Q, N, R, t, count=12):
    """ICP from `count` headings all round, first on few points. Of the
    ends that keep nine tenths of the pairs it takes the one with the
    smallest rms. Returns it, and the rms of all of these ends."""
    out = []
    for k in range(count):
        A, b, _, _ = icp(P[:300], Q, N, yaw(360 * k / count) @ R, t)
        out.append(icp(P, Q, N, A, b, r=0.3))
    most = max(len(x[3]) for x in out)
    out = [x for x in out if len(x[3]) > 0.9 * most]
    rms = [np.sqrt((x[3] ** 2).mean()) for x in out]
    return out[np.argmin(rms)], rms


def tell(H, n, floor=0.02):
    """The information H from n pairs without the directions of the shift
    that the points do not hold. The rest allows for not knowing them."""
    w, V = translation_information(H)
    for u in V.T[w < floor * n]:
        a = H[:, :3] @ u
        H = H - np.outer(a, a) / (u @ a[:3])
    return H


def test_starts_find_the_right_side():
    # the scanner stands turned by 170 degrees and nobody says so
    P, Q, N = two_scans(room(), np.random.default_rng(0))
    T = yaw(170)
    (R, t, _, e), rms = many_starts(P @ T, Q, N, np.eye(3), np.zeros(3))
    np.testing.assert_allclose(R, T, atol=0.002)
    np.testing.assert_allclose(t, 0, atol=0.01)
    np.testing.assert_allclose(min(rms), 2**0.5 * NOISE, rtol=0.1)


def test_tell_against_the_covariance():
    # weak along x, and coupled with everything else
    J = np.random.default_rng(0).normal(size=(50, 6))
    J[:, 0] = 0.05 * J[:, 0] + 0.02 * J[:, 4]
    H = J.T @ J
    out = tell(H, 50, 0.1)
    u = translation_information(H)[1][:, 0]
    np.testing.assert_allclose(out[:, :3] @ u, 0, atol=1e-9)
    # turn x into the weak direction, then drop it from the covariance
    B = np.eye(6)
    B[:3, :3] = translation_information(H)[1]
    C = np.linalg.inv(B.T @ H @ B)[1:, 1:]
    np.testing.assert_allclose(np.linalg.inv((B.T @ out @ B)[1:, 1:]), C,
                               atol=1e-12)


def main():
    rng = np.random.default_rng(1)

    def report(name, R, t, _, e):
        turn = np.degrees(Rot.from_matrix(R).magnitude())
        print(f"{name:12s}" + "%7.1f" * 3 % tuple(1e3 * t)
              + f" mm {turn:7.2f} deg {len(e):6d} pairs, rms "
              f"{1e3 * np.sqrt((e**2).mean()):.0f} mm")

    print("room, 1500 points, error of the result")
    P, Q, N = two_scans(room(), rng)
    report("points, 5", *icp(P, Q, None, yaw(5)))
    for a in 5, 20, 40, 180:
        report(f"planes, {a}", *icp(P, Q, N, yaw(a)))
    for a in 40, 180:
        out, e = many_starts(P, Q, N, yaw(a), np.zeros(3))
        report(f"starts, {a}", *out)
        print(f"    {len(e)} of 12 starts keep the pairs, rms "
              f"{1e3 * min(e):.0f} to {1e3 * max(e):.0f} mm")
    T, sd = [], []
    for _ in range(12):
        P, Q, N = two_scans(room(), rng)
        _, t, H, _ = icp(P, Q, N)
        T.append(t)
        # a distance has the noise of a point and the noise of a plane
        sd.append(np.sqrt(2 * NOISE**2 * np.diag(np.linalg.inv(H))[:3]))
    for name, x in ("spread of 12 results", T), ("predicted from H", None):
        x = np.mean(sd, 0) if x is None else np.std(x, 0)
        print(f"{name:21s}" + "%5.2f" * 3 % tuple(1e3 * x) + " mm")
    print("corridor along x, start 1 m along it and 0.3 m across")
    start = np.array([1.0, 0.3, 0])
    P, Q, N = two_scans(tube(), np.random.default_rng(2))
    for name, floor in (("solve all", 0), ("held", 0.02),
                        ("held, told", 0.02)):
        R, t, H, e = icp(P, Q, N, t=start, floor=floor)
        report(name, R, t, H, e)
        w = translation_information(H)[0]
        H = tell(H, len(e)) if name == "held, told" else H
        # joined with a start that is known to 1 m and 1 rad
        C = np.linalg.inv(H / (2 * NOISE**2) + np.eye(6))
        print(f"    lambda/n {w[0] / len(e):.4f}, it claims "
              f"{1e3 * np.sqrt(C[0, 0]):.0f} mm along the corridor")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
