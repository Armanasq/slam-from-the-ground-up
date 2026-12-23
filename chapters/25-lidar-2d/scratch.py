"""Chapter 25 from scratch: occupancy grid, correlative scan matching and
a small 2-D LiDAR SLAM in a simulated building. Run: python scratch.py"""

import os
from itertools import accumulate

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

HIT, MISS, LOW, HIGH = 0.85, -0.4, -2.0, 3.5  # log-odds
REACH, NOISE = 8.0, 0.02  # of the scanner, m
CELL, SIGMA, FAR = 0.05, 0.1, 0.3  # of the score table, m
ROW = np.full(2, -0.5), 1.0, np.zeros(3)  # cells of 1 m, seen from cell 0


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    """Pose b, given in the frame of pose a, in the frame of a."""
    return np.r_[a[:2] + rot(a[2]) @ b[:2], wrap(a[2] + b[2])]


def between(a, b):
    """Pose b seen from pose a."""
    return np.r_[rot(a[2]).T @ (b[:2] - a[:2]), wrap(b[2] - a[2])]


def rectangle(x0, y0, x1, y1):
    c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return np.stack([c, np.roll(c, -1, 0)], 1)


def building():
    """A corridor 3 m wide around a block, with cupboards along it."""
    return np.concatenate([rectangle(*r) for r in (
        (0, 0, 24, 16), (3, 3, 21, 13), (6, 0, 7, 0.6), (14, 2.6, 15, 3),
        (23.3, 6, 24, 8), (20, 15.5, 21, 16), (10, 13, 11, 13.7),
        (2.5, 9, 3, 10), (0, 4, 0.5, 5))])


def scan(pose, walls, rng, n=360, noise=NOISE):
    """End points (m, 2) in the frame of the scanner, of the n beams that
    meet a wall within REACH."""
    a = np.arange(n) * 2 * np.pi / n
    u = np.c_[np.cos(a + pose[2]), np.sin(a + pose[2])]
    p, e = walls[:, 0] - np.array(pose[:2]), walls[:, 1] - walls[:, 0]
    # r u = p + s e, solved for every beam (row) and every wall (column)
    D = np.outer(u[:, 0], e[:, 1]) - np.outer(u[:, 1], e[:, 0])
    D[np.abs(D) < 1e-12] = np.nan
    r = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) / D
    s = (np.outer(u[:, 1], p[:, 0]) - np.outer(u[:, 0], p[:, 1])) / D
    r = np.where((r > 0) & (s >= 0) & (s <= 1), r, np.inf).min(1)
    seen, r = r < REACH, r + rng.normal(0, noise, n)
    return (r[:, None] * np.c_[np.cos(a), np.sin(a)])[seen]


def ray(a, b):
    """Cells from cell a to cell b, both included: one per step along the
    longer axis (Bresenham's line)."""
    d = np.subtract(b, a)
    n = max(np.abs(d).max(), 1)
    k = np.arange(n + 1)[:, None]
    # integers only: (2 k d + n) // 2 n is k d / n, rounded
    return np.asarray(a) + (2 * k * d + n) // (2 * n)


def add_scan(L, lo, cell, pose, P, clamp=True):
    """Update the log-odds grid L with one scan taken from pose."""
    here = np.floor((pose[:2] - lo) / cell).astype(int)
    ends = np.floor((pose[:2] + P @ rot(pose[2]).T - lo) / cell).astype(int)
    seen = np.zeros(L.shape, int)
    for e in np.unique(ends, axis=0):
        c = ray(here, e)
        seen[c[:, 0], c[:, 1]] = 1
    seen[ends[:, 0], ends[:, 1]] = 2  # an end wins over a passing beam
    L += np.array([0, MISS, HIT])[seen]
    if clamp:
        np.clip(L, LOW, HIGH, out=L)


def table(ref, f, gap=1.0):
    """Score of a point in every cell around the points ref: L, and the
    best score M that it can reach if it moves up to f - 1 cells on.
    Points of neighbouring beams that are closer than gap are joined."""
    lo = ref.min(0) - 2 * FAR - f * CELL
    c = np.floor((ref - lo) / CELL).astype(int)
    hit = np.zeros(c.max(0) + 1 + int(2 * FAR / CELL) + f, bool)
    hit[c[:, 0], c[:, 1]] = True
    for k in np.flatnonzero(np.hypot(*np.diff(ref, axis=0).T) < gap):
        line = ray(c[k], c[k + 1])
        hit[line[:, 0], line[:, 1]] = True
    d = np.minimum(ndimage.distance_transform_edt(~hit) * CELL, FAR)
    L = -(d**2) / (2 * SIGMA**2)
    return lo, L, ndimage.maximum_filter(L, f, origin=-(f // 2))


def match(ref, new, guess, half=0.4, turn=0.12, f=8, gap=1.0):
    """Pose of scan new seen from scan ref, the best of all poses within
    half metres and turn radians of guess. Returns the pose, W (it whitens
    an error of the pose), score per point, and number of sums taken."""
    lo, L, M = table(ref, f, gap)
    step = np.array([CELL, CELL, CELL / REACH])
    na, nb = int(turn / step[2]), int(np.ceil(half / CELL / f)) * 2

    def cells(k):  # of the points, at the corner of the window
        P = new @ rot(guess[2] + (k - na) * step[2]).T + guess[:2] - lo
        return np.floor(P / CELL).astype(int) - nb // 2 * f

    def score(T, c, shifts):
        i = np.clip(c[None] + shifts[:, None], 0, np.array(L.shape) - 1)
        return T[i[..., 0], i[..., 1]].sum(1)

    C = [cells(k) for k in range(-1, 2 * na + 2)]  # C[k + 1] is angle k
    corner = np.array(list(np.ndindex(nb, nb))) * f
    inside = np.array(list(np.ndindex(f, f)))
    bound = np.array([score(M, c, corner) for c in C[1:-1]])
    best, tried = (-np.inf,), bound.size
    for b in np.argsort(-bound, axis=None):
        k, j = np.unravel_index(b, bound.shape)
        if bound[k, j] <= best[0]:
            break  # no block that is left can hold a better pose
        s, tried = score(L, C[k + 1], corner[j] + inside), tried + f * f
        if s.max() > best[0]:
            best = s.max(), k, corner[j] + inside[s.argmax()]
    s0, k, shift = best
    # a parabola through the 27 poses around the best one
    d = np.array(list(np.ndindex(3, 3, 3))) - 1
    S = [score(L, C[k + 1 + q], shift[None] + [a, b])[0] for a, b, q in d]
    (i, j), H = np.triu_indices(3), np.zeros((3, 3))
    A = np.c_[np.ones(27), d, d[:, i] * d[:, j]]
    c = np.linalg.lstsq(A, S, rcond=None)[0]
    H[i, j] = -c[4:]
    w, V = np.linalg.eigh(H + H.T)
    # the error of a lattice, step^2 / 12, and no trust in a flat curve
    fine = V[:, w > 1] @ (V[:, w > 1].T @ c[1:4] / w[w > 1])
    w = np.maximum(w, 0) / (1 + np.maximum(w, 0) / 12)
    moved = np.r_[shift - nb // 2 * f, k - na] + np.clip(fine, -1, 1)
    pose = guess + moved * step
    return pose, np.sqrt(w)[:, None] * V.T / step, s0 / len(new), tried


def facing(P, m=11):
    """Mean of n n^T over the walls that a scan sees, n their normals
    from m beams each, and the part of it that noise alone would give."""
    Q = np.stack([P[i : len(P) - m + 1 + i] for i in range(m)], 1)
    Q = Q - Q.mean(1, keepdims=True)
    w, V = np.linalg.eigh(np.einsum("kmi,kmj->kij", Q, Q) / m)
    flat = w[:, 0] < (2 * NOISE) ** 2  # not across a corner
    N = V[flat, :, 0]
    return N.T @ N / len(N), (NOISE**2 / (m * w[flat, 1])).mean()


def checked(m, W, new):
    """W without the direction in which no wall seen in new stops us."""
    A, noise = facing(new)
    w, U = np.linalg.eigh(A)
    if w[0] > 3 * noise:
        return W
    u = np.r_[rot(m[2]) @ U[:, 0], 0]
    return W - np.outer(W @ u, u)


def optimise(X, edges):
    """Pose graph with pose 0 held. An edge is (i, j, pose of j seen from
    i, W), and W whitens its residual."""
    I, J, Z, W = (np.array(x) for x in zip(*edges))

    def res(x):
        Y = np.vstack([X[:1], x.reshape(-1, 3)])
        d, c, s = Y[J] - Y[I], np.cos(Y[I, 2]), np.sin(Y[I, 2])
        r = np.c_[c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0],
                  d[:, 2]] - Z
        r[:, 2] = wrap(r[:, 2])
        return np.einsum("kij,kj->ki", W, r).ravel()

    out = least_squares(res, X[1:].ravel(), loss="cauchy", f_scale=3.0)
    return np.vstack([X[:1], out.x.reshape(-1, 3)])


def path():
    """Once round the block and 8 m on, in steps of 1 m or 15 degrees."""
    move, turn = np.array([1.0, 0, 0]), np.array([0, 0, np.pi / 12])
    legs = [[move] * n + [turn] * 6 for n in (21, 13, 21, 13)]
    steps = [np.array([1.5, 1.5, 0])] + sum(legs, []) + [move] * 8
    return np.array(list(accumulate(steps, compose)))


def test_cells_by_hand():
    # heights along the line are 0, 0.4, 0.8, 1.2, 1.6, 2, all negative
    c = ray((0, 0), (-5, -2))
    np.testing.assert_array_equal(-c[:, 1], [0, 0, 1, 1, 2, 2])
    # the chapter's cell: hit, passed through to 8.6 m, hit
    L = np.zeros((11, 1))
    for end, value in ((5.2, 0.85), (8.6, 0.45), (5.4, 1.3), (5, 2.15),
                       (5, 3), (5, HIGH)):
        add_scan(L, *ROW, [[end, 0]])
        np.testing.assert_allclose(L[5, 0], value)


def test_search_finds_the_best_of_all_poses():
    a, b = np.array([4, 1.6, 0.3]), np.array([4.3, 1.4, 0.38])
    rng, W = np.random.default_rng(0), building()
    A, B = scan(a, W, rng), scan(b, W, rng)[::7]
    np.testing.assert_allclose(compose(a, between(a, b)), b)
    lo, L, M = table(A, 8)
    boxes = np.lib.stride_tricks.sliding_window_view(L, (8, 8))
    np.testing.assert_array_equal(M[:-7, :-7], boxes.max((2, 3)))
    best, dth = -np.inf, CELL / REACH
    for k in range(-19, 20):
        P = B @ rot(k * dth).T
        for t in np.ndindex(32, 32):
            c = np.floor((P + (np.array(t) - 16) * CELL - lo) / CELL)
            i, j = np.clip(c.astype(int), 0, np.array(L.shape) - 1).T
            best = max(best, L[i, j].sum())
    m, _, s, _ = match(A, B, np.zeros(3), 0.8)
    np.testing.assert_allclose(s * len(B), best)
    assert np.abs(m - between(a, b)).max() < 0.02


def test_corridor_is_free_along_its_axis():
    rng, W = np.random.default_rng(0), rectangle(0, 0, 60, 3)
    P = scan([30, 1.5, 0.4], W, rng)
    A = np.array([[1.0, 2, 3], [0, 1, 4], [0, 0, 1]])
    out = checked(np.array([0, 0, 0.4]), A, P)
    np.testing.assert_allclose(out, A * [0, 1, 1], atol=0.05)
    out = match(P, scan([30.3, 1.5, 0.4], W, rng), np.zeros(3))[1]
    along, across = np.linalg.norm(out[:, :2] @ rot(-0.4), axis=0)
    assert along < across / 2
    # a square room, seen from its middle, stops both directions alike
    W = np.vstack([rectangle(-1, -1, 5, 5), rectangle(0, 0, 4, 4)])
    P = scan([2, 2, 0], W, rng, noise=0)
    np.testing.assert_allclose(np.hypot(*P[[0, 45]].T), [2, 8**0.5])
    np.testing.assert_allclose(facing(P)[0], np.eye(2) / 2, atol=0.02)


def test_graph_returns_the_truth():
    rng = np.random.default_rng(0)
    X = np.c_[path()[:30, :2], rng.uniform(-3, 3, 30)]
    E = [(i, j, between(X[i], X[j]), np.eye(3))
         for i in range(29) for j in (i + 1, 29)]
    start = np.vstack([X[:1], X[1:] + rng.normal(0, 0.1, (29, 3))])
    np.testing.assert_allclose(optimise(start, E), X, atol=1e-6)


def draw(X, S):
    """The occupied cells of 0.1 m in the map of the scans S at X."""
    L = np.zeros((420, 340))
    for x, P in zip(X, S):
        add_scan(L, np.full(2, -9.0), 0.1, x, P)
    return L > 0


def odometry(S, Z, start, keep):
    """Poses and graph edges from matching every scan to the last keep
    scans, put together at their poses. Z are the steps by the wheels."""
    Y, edges = [start], []
    for k, z in enumerate(Z):
        old = [(between(Y[k], Y[i]), S[i]) for i in range(k + 1)[-keep:]]
        ref = [P @ rot(q[2]).T + q[:2] for q, P in old]
        m, W = match(np.concatenate(ref), S[k + 1], z)[:2]
        edges.append((k, k + 1, m, checked(m, W, S[k + 1])))
        Y.append(compose(Y[k], m))
    return np.array(Y), edges


def main():
    W, rng, X = building(), np.random.default_rng(0), path()
    S = [scan(x, W, rng) for x in X]
    n, sd = len(X), np.array([0.05, 0.05, 0.03])
    Z = [between(X[k], X[k + 1]) + rng.normal(0, sd) for k in range(n - 1)]
    D, loops = np.array(list(accumulate([X[0]] + Z, compose))), []
    one, _ = odometry(S, Z, X[0], 1)
    Y, edges = odometry(S, Z, X[0], 5)
    wheels = [(k, k + 1, z, np.diag(1 / sd)) for k, z in enumerate(Z)]
    G = optimise(Y, wheels + edges)
    for j in range(60, n, 3):
        i = np.hypot(*(G[: j - 50] - G[j])[:, :2].T).argmin()
        guess = between(G[i], G[j])
        if np.hypot(*guess[:2]) < 3:
            m, W, s, sums = match(S[i], S[j], guess, 1.6, 0.3)
            if s > -0.5:
                loops.append((i, j, m, checked(m, W, S[j])))
    print(f"{len(loops)} loops, {sums} sums for the last")
    H = optimise(G, wheels + edges + loops)
    ideal = draw(X, S)
    print("                rms error  at the end  map overlap")
    for name, Z in (("wheels", D), ("scan to scan", one), ("to 5 scans", Y),
                    ("with wheels", G), ("and loops", H)):
        e, L = np.hypot(*(Z - X)[:, :2].T), draw(Z, S)
        print(f"{name:13s} {np.sqrt((e**2).mean()):9.2f} m {e[-1]:9.2f} m"
              f"{(L & ideal).sum() / (L | ideal).sum():12.2f}")
    # a corridor without an end in sight; the robot moves by 0.5 m
    T, guess = rectangle(0, 0, 60, 3), np.array([0.2, 0, 0])
    wheel = (0, 1, np.array([0.46, 0.02, 0.01]), np.diag(1 / sd))
    print("corridor, 10 scan pairs   match   weight   with wheels")
    for name, gap in ("points", 0), ("joined", 1), ("checked", 1):
        out = []
        for _ in range(10):
            A, B = (scan([x, 1.5, 0], T, rng) for x in (30, 30.5))
            m, W, _, _ = match(A, B, guess, gap=gap)
            W = checked(m, W, B) if name == "checked" else W
            x = optimise(np.zeros((2, 3)), [wheel, (0, 1, m, W)])[1, 0]
            out.append((m[0], np.linalg.norm(W[:, 0]), x))
        print("{:22s}{:8.2f} m {:6.0f} {:10.2f} m".format(
            name, *np.mean(out, 0)))
    for clamp in False, True:  # 40 scans hit a parked car, then it leaves
        L, count = np.zeros((11, 1)), 0
        for _ in range(40):
            add_scan(L, *ROW, [[5, 0]], clamp)
        while L[5, 0] >= 0:
            add_scan(L, *ROW, [[9, 0]], clamp)
            count += 1
        print(f"clamp {clamp}: free again after {count} scans")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
