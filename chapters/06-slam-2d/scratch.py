"""Chapter 06 from scratch: EKF-SLAM with its full covariance, and
nearest neighbour association. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2

R = np.diag([0.1, np.radians(1)]) ** 2  # range (m) and bearing (rad)
GATE = chi2.ppf(0.99, 2)  # 9.21


def wrap(a):
    """An angle, or many, to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def move(x, u):
    """Pose x followed by odometry u, and its derivatives in x and u."""
    c, s = np.cos(x[2]), np.sin(x[2])
    dx, dy = c * u[0] - s * u[1], s * u[0] + c * u[1]
    F = np.array([[1, 0, -dy], [0, 1, dx], [0, 0, 1]])
    G = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([x[0] + dx, x[1] + dy, wrap(x[2] + u[2])]), F, G


def observe(x, l):
    """Range and bearing of landmark l from pose x, and the derivatives
    in the five numbers (x, l)."""
    dx, dy = l - x[:2]
    q = dx**2 + dy**2
    r = np.sqrt(q)
    H = np.array([[-dx / r, -dy / r, 0, dx / r, dy / r],
                  [dy / q, -dx / q, -1, -dy / q, dx / q]])
    return np.array([r, wrap(np.arctan2(dy, dx) - x[2])]), H


def place(x, z):
    """The landmark seen at z from x, and its derivatives in x and z."""
    c, s = np.cos(x[2] + z[1]), np.sin(x[2] + z[1])
    dx, dy = z[0] * c, z[0] * s
    Gx = np.array([[1, 0, -dy], [0, 1, dx]])
    return x[:2] + [dx, dy], Gx, np.array([[c, -dy], [s, dx]])


def predict(mu, P, u, Q):
    """Only the robot moves: three rows and three columns of P change."""
    mu, P = mu.copy(), P.copy()
    mu[:3], F, G = move(mu[:3], u)
    P[:3] = F @ P[:3]
    P[:, :3] = P[:, :3] @ F.T
    P[:3, :3] += G @ Q @ G.T
    return mu, P


def add(mu, P, z):
    """Append the landmark seen at z to the state."""
    l, Gx, Gz = place(mu[:3], z)
    row = Gx @ P[:3]
    corner = row[:, :3] @ Gx.T + Gz @ R @ Gz.T
    return np.r_[mu, l], np.block([[P, row.T], [row, corner]])


def innovation(mu, P, z, j, at=None):
    """z minus what slot j predicts, its covariance S, and P H'.
    at: take the derivatives at these (x, l), not at the estimate."""
    c = np.r_[0:3, 3 + 2 * j, 4 + 2 * j]
    zhat, H = observe(mu[:3], mu[c[3:]])
    if at is not None:
        H = observe(at[:3], at[3:])[1]
    PH = P[:, c] @ H.T
    nu = z - zhat
    nu[1] = wrap(nu[1])
    return nu, H @ PH[c] + R, PH


def update(mu, P, z, j, at=None):
    """Measure slot j again. Every number in the state may move."""
    nu, S, PH = innovation(mu, P, z, j, at)
    K = np.linalg.solve(S, PH.T).T
    mu = mu + K @ nu
    mu[2] = wrap(mu[2])
    P = P - K @ PH.T
    return mu, (P + P.T) / 2


def distance(mu, P, z, j):
    """Squared Mahalanobis distance of z from what slot j predicts."""
    nu, S, _ = innovation(mu, P, z, j)
    return nu @ np.linalg.solve(S, nu)


def joint(mu, P, zs):
    """For all measurements of one pose: the largest set of pairs that is
    likely as a whole. Returns {measurement: slot}."""
    slots, best = range(len(mu) // 2 - 1), [{}, 0.0]
    fits = [[(j, *innovation(mu, P, z, j)) for j in slots
             if distance(mu, P, z, j) < GATE] for z in zs]

    def search(i, pairs, nu, PH):
        if len(pairs) + len(zs) - i < len(best[0]):
            return  # cannot become the largest any more
        if i == len(zs):
            d2 = nu @ np.linalg.solve(spread(pairs, PH), nu) if pairs else 0
            if len(pairs) > len(best[0]) or d2 < best[1]:
                best[:] = pairs, d2
            return
        for j, n, _, ph in fits[i]:
            if j not in pairs.values():
                p, a, b = {**pairs, i: j}, np.r_[nu, n], np.c_[PH, ph]
                d2 = a @ np.linalg.solve(spread(p, b), a)
                if d2 < chi2.ppf(0.99, len(a)):
                    search(i + 1, p, a, b)
        search(i + 1, pairs, nu, PH)

    def spread(pairs, PH):
        """H P H' + R of all pairs together."""
        rows = []
        for j in pairs.values():
            c = np.r_[0:3, 3 + 2 * j, 4 + 2 * j]
            rows.append(observe(mu[:3], mu[c[3:]])[1] @ PH[c])
        return np.concatenate(rows) + np.kron(np.eye(len(pairs)), R)

    search(0, {}, np.zeros(0), np.zeros((len(mu), 0)))
    return best[0]


def slam(U, Q, Z, pairing="known", new=GATE):
    """known: trust the landmark ids. nearest: the nearest slot, if inside
    the gate. joint: all measurements of a pose together. A new slot is
    opened only beyond `new`. Returns the state after every pose, and the
    ids that went into every slot."""
    mu, P, slots, history = np.zeros(3), np.eye(3) * 1e-6, [], []
    for k, seen in enumerate(Z):
        if k:
            mu, P = predict(mu, P, U[k - 1], Q)
        pairs = (joint(mu, P, [z for _, z in seen])
                 if pairing == "joint" else {})
        for m, (i, z) in enumerate(seen):
            if pairing == "known":
                j = next((j for j, s in enumerate(slots) if i in s), -1)
                d2 = np.inf if j < 0 else 0
            else:
                ds = [distance(mu, P, z, j) for j in range(len(slots))]
                j, d2 = np.argmin(ds + [1e9]), min(ds + [1e9])
                if m in pairs:
                    j, d2 = pairs[m], 0
                elif pairing == "joint":  # refused: new, or ignored
                    d2 = max(d2, GATE)
            if d2 < GATE:
                mu, P = update(mu, P, z, j)
                slots[j].append(i)
            elif d2 > new:
                mu, P = add(mu, P, z)
                slots.append([i])
        history.append((mu, P))
    return history, slots


def world(seed, deg=0.4, noise=1.0, steps=75, n=20):
    """A circle among n landmarks, 60 poses to the lap: true poses and
    landmarks, odometry, its covariance, and per pose [(id, z), ...]."""
    rng = np.random.default_rng(seed)
    a = np.arange(n) * 2 * np.pi / n
    far = 10 + rng.uniform(1.5, 4, n) * rng.choice([-1, 1], n)
    L = np.c_[far * np.sin(a), 10 - far * np.cos(a)]
    sigma = np.array([0.04, 0.02, np.radians(deg)])
    step, X = np.array([1, 0, 2 * np.pi / 60]), [np.zeros(3)]
    for _ in range(steps):
        X.append(move(X[-1], step)[0])
    U = step + noise * sigma * rng.normal(size=(steps, 3))
    Z = []
    for x in X:
        z = np.array([observe(x, l)[0] for l in L])
        near = np.flatnonzero(z[:, 0] < 5)
        z += noise * rng.normal(size=z.shape) @ np.sqrt(R)
        Z.append([(j, z[j]) for j in near])
    return np.array(X), L, U, np.diag(sigma**2), Z


def parked(seed, where, n=300):
    """A robot that never moves measures one landmark n times. where: take
    the derivatives at the estimate, at the truth, or at the first
    estimate for ever. Returns heading variance over prior, and NEES."""
    rng = np.random.default_rng(seed)
    P0 = np.diag([0.5, 0.5, np.radians(5)]) ** 2
    x, l = rng.normal(size=3) @ np.sqrt(P0), np.array([30.0, 20.0])
    zs = observe(x, l)[0] + rng.normal(size=(n, 2)) @ np.sqrt(R)
    mu, P = add(np.zeros(3), P0, zs[0])
    at = {"estimate": None, "truth": np.r_[x, l], "first": mu}[where]
    if where == "truth":
        Gx, Gz = place(x, observe(x, l)[0])[1:]
        P[3:, :3], P[:3, 3:] = Gx @ P0, P0 @ Gx.T
        P[3:, 3:] = Gx @ P0 @ Gx.T + Gz @ R @ Gz.T
    for z in zs[1:]:
        mu, P = update(mu, P, z, 0, at)
    return P[2, 2] / P0[2, 2], wrap(mu[2] - x[2]) ** 2 / P[2, 2]


def test_landmark_by_hand():
    mu, P = add(np.zeros(3), np.diag([0.01, 0.01, 0.0025]), np.r_[4.0, 0])
    np.testing.assert_allclose(mu, [0, 0, 0, 4, 0])
    np.testing.assert_allclose(np.diag(P)[3:], [0.02, 0.05487], atol=1e-5)
    np.testing.assert_allclose(P[4, :3], [0, 0.01, 0.01])
    z = np.array([4.1, 0.08])
    assert abs(distance(mu, P, z, 0) - 11.005) < 1e-3
    P[3:, :3] = P[:3, 3:] = 0  # forget what robot and landmark share
    assert abs(distance(mu, P, z, 0) - 1.183) < 1e-3


def test_landmark_behind():
    # expected 0.005 rad short of +180 degrees, measured 0.005 past it
    mu, P = np.r_[0, 0, 0, -4, 4 * np.tan(0.005)], np.eye(5) * 0.01
    nu = innovation(mu, P, np.array([4, 0.005 - np.pi]), 0)[0]
    np.testing.assert_allclose(nu, [0, 0.01], atol=1e-4)


def test_joint_where_nearest_fails():
    # posts on an arc of 5 m; the heading is known to 0.2 rad
    P = np.diag(np.r_[1e-6, 1e-6, 0.04, np.full(6, 1e-6)])
    posts = lambda b: 5 * np.c_[np.cos(b), np.sin(b)].ravel()
    # three posts 0.2 rad apart, and a robot that is turned by 0.2 rad:
    # each post appears where the next one should be
    mu = np.r_[0, 0, 0, posts(np.array([0.2, 0, -0.2]))]
    zs = np.array([[5, 0], [5, 0.2], [5, 0.4]])
    near = [np.argmin([distance(mu, P, z, j) for j in range(3)])
            for z in zs]
    assert near == [1, 0, 0]
    assert joint(mu, P, zs) == {0: 2, 1: 1, 2: 0}
    # no turn of the robot moves one post left and another one right
    mu = np.r_[0, 0, 0, posts(np.array([1.5, 0, -1.5]))]
    assert len(joint(mu, P, np.array([[5, 1.8], [5, -1.8]]))) == 1
    # one post cannot be measured twice in one scan
    assert len(joint(mu, P, np.array([[5, 0], [5, 0.01]]))) == 1


def test_covariance_against_batch():
    X, L, U, Q, Z = world(1, noise=0, steps=12)
    history, slots = slam(U, Q, Z)
    mu, P = history[-1]
    ids = [s[0] for s in slots]
    np.testing.assert_allclose(mu, np.r_[X[-1], L[ids].ravel()], atol=1e-9)

    def residuals(v):
        x, l = v[: X.size].reshape(-1, 3), v[X.size :].reshape(-1, 2)
        out = [x[0] / 1e-3]
        for k, u in enumerate(U):
            back = np.r_[0, 0, -x[k, 2]]
            d = move(back, x[k + 1] - x[k])[0] - back - u
            out.append(np.r_[d[:2], wrap(d[2])] / np.sqrt(np.diag(Q)))
        for k, seen in enumerate(Z):
            for i, z in seen:
                d = observe(x[k], l[ids.index(i)])[0] - z
                out.append(np.r_[d[0], wrap(d[1])] / np.sqrt(np.diag(R)))
        return np.concatenate(out)

    v = np.r_[X.ravel(), L[ids].ravel()]
    J = [(residuals(v + d) - residuals(v - d)) / 2e-5
         for d in np.eye(len(v)) * 1e-5]
    C = np.linalg.inv(np.array(J) @ np.array(J).T)
    keep = np.r_[X.size - 3 : len(v)]  # last pose and all landmarks
    np.testing.assert_allclose(P, C[np.ix_(keep, keep)], atol=1e-7)


def main():
    X, L, U, Q, Z = world(0)
    history, slots = slam(U, Q, Z)
    ids = [s[0] for s in slots]
    c = 3 + 2 * ids.index(10)  # landmark 10, across the circle
    d = 3 + 2 * ids.index(11)  # and its neighbour
    k = next(k for k in range(30, 75) if dict(Z[k]).keys() & dict(Z[0]))
    print(f"a landmark of pose 0 is seen again at pose {k}")
    for i, when in ((k - 1, "before"), (k, "after ")):
        mu, P = history[i]
        off = np.linalg.norm(mu[c : c + 2] - L[10])
        sigma = np.sqrt(P[c, c] + P[c + 1, c + 1])
        both = P[c, d] / np.sqrt(P[c, c] * P[d, d])
        print(f"{when}: landmark 10 is {off:.2f} m off, sigma "
              f"{sigma:.2f} m, correlation with 11 {both:.2f}")
    print("parked robot, 300 looks, 50 runs   sigma left   NEES (is 1)")
    for where in ("estimate", "truth", "first"):
        out = np.array([parked(s, where) for s in range(50)])
        left, nees = np.sqrt(np.median(out[:, 0])), out[:, 1].mean()
        print(f"derivatives at the {where:<8} {left:17.2f} {nees:12.1f}")
    print("40 landmarks, 8 runs    duplicates  wrong pairs  worst error")
    for name, known, new in (("known ids", "known", GATE),
                             ("one gate", "nearest", GATE),
                             ("new only beyond 20", "nearest", 20),
                             ("the same, joint", "joint", 20)):
        extra, wrong, off = 0, 0, []
        for s in range(8):
            X, L, U, Q, Z = world(s, deg=2, n=40)
            history, slots = slam(U, Q, Z, known, new)
            extra += len(slots) - len({i for seen in Z for i, _ in seen})
            wrong += sum(i != s[0] for s in slots for i in s)
            off.append(np.linalg.norm(history[-1][0][:2] - X[-1, :2]))
        print(f"{name:<24} {extra:9} {wrong:12} {max(off):10.2f} m")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
