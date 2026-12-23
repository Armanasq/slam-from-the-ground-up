"""Chapter 16 from scratch: the map of a keyframe SLAM system in the plane,
what it keeps, what it forgets, and how a lost robot finds itself in it.
Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

# range of the sensor (m), bits of a descriptor, fewest inliers to believe
RANGE, BITS, FEWEST = 8.0, 64, 10


def pose(x, y, a):
    """T_WC of a robot at (x, y) that looks along the angle a."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]])


def act(T, z):
    return z @ T[:2, :2].T + T[:2, 2]


def fit(z, X):
    """The pose that best maps the points z (n, 2) onto X (n, 2)."""
    a, b = z - z.mean(0), X - X.mean(0)
    cross = a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0]
    T = pose(0, 0, np.arctan2(cross, (a * b).sum()))
    T[:2, 2] = X.mean(0) - act(T, z.mean(0))
    return T


def match(da, db, allowed=True):
    """Pairs of rows that are each other's nearest descriptor."""
    if len(da) == 0:
        return np.zeros((2, 0), int)
    a, b = 2.0 * da - 1, 2.0 * db - 1
    D = np.where(allowed, (BITS - a @ b.T) / 2, np.inf)
    j = D.argmin(1)
    good = (D.argmin(0)[j] == np.arange(len(da))) & (D.min(1) <= BITS / 4)
    return np.flatnonzero(good), j[good]


def distance(T, z, X):
    return np.linalg.norm(act(T, z) - X, axis=1)


class Map:
    """Keyframe k: its pose T[k] and obs[k] = {point: where it was seen}.
    Point p: position X[p], descriptor d[p], and life[p] = the keyframe
    that made it, how many frames should have seen it, how many did."""

    def __init__(self):
        self.T, self.obs, self.parent = [], [], {}
        self.X, self.d = np.zeros((0, 2)), np.zeros((0, BITS), bool)
        self.life = np.zeros((0, 3), int)

    def incidence(self):
        """A[k, p] = 1 when keyframe k observes point p."""
        A = np.zeros((len(self.obs), len(self.X)))
        for k, seen in enumerate(self.obs):
            A[k, list(seen)] = 1
        return A

    def add_keyframe(self, T, z, d, ids):
        """ids[i] is the point of detection i, or -1 for a new point."""
        k, new, n = len(self.T), ids < 0, len(self.X)
        ids = np.where(new, n + np.cumsum(new) - 1, ids)
        self.X = np.r_[self.X, np.zeros((new.sum(), 2))]
        self.d = np.r_[self.d, d[new]]
        self.life = np.r_[self.life, np.tile([k, 1, 1], (new.sum(), 1))]
        self.T.append(T)
        self.obs.append(dict(zip(ids.tolist(), z)))
        # a running mean over the keyframes that see the point
        count = self.incidence()[:, ids].sum(0)[:, None]
        self.X[ids] += (act(T, z) - self.X[ids]) / count

    def local_points(self, tracked, size=10):
        """Points of the best keyframe and of its covisible neighbours."""
        A = self.incidence()
        w = A @ A[A[:, tracked].sum(1).argmax()]
        near = np.argsort(-w, kind="stable")[:size]
        return np.flatnonzero(A[near[w[near] > 0]].any(0))

    def cull_points(self):
        """Forget points on trial that are rarely found or seen once."""
        born, visible, found = self.life.T
        age = len(self.T) - 1 - born
        alone = (age >= 2) & (self.incidence().sum(0) < 2)
        bad = (age <= 3) & (alone | (found < 0.25 * visible))
        for k, seen in enumerate(self.obs):
            self.obs[k] = {p: z for p, z in seen.items() if not bad[p]}

    def cull_keyframes(self):
        """Drop keyframes that see little which others do not see."""
        A = self.incidence()
        for k in range(1, len(self.T) - 1):
            others = A[:, A[k] > 0].sum(0) - 1
            if len(others) == 0 or (others > 3).mean() <= 0.9:
                continue
            w = A @ A[k]
            w[k] = 0
            p = int(w.argmax())
            rel = np.linalg.inv(self.pose(p)) @ self.T[k]
            self.parent[k], self.obs[k] = (p, rel), {}
            A[k] = 0  # it no longer vouches for the next one

    def pose(self, k):
        """T_WC of any keyframe, also of a culled one."""
        if k not in self.parent:
            return self.T[k]
        p, rel = self.parent[k]
        return self.pose(p) @ rel

    def relocalise(self, z, d, rng, need=15):
        """The pose of a frame from its descriptors alone, or None."""
        A = self.incidence()
        i, p = match(d, self.d, A.any(0))
        for k in np.argsort(-A[:, p].sum(1))[:3]:
            a, b = z[i[A[k, p] > 0]], self.X[p[A[k, p] > 0]]
            for _ in range(50 if len(a) >= need else 0):
                two = rng.choice(len(a), 2, replace=False)
                ok = distance(fit(a[two], b[two]), a, b) < 0.3
                if ok.sum() >= need:
                    return fit(a[ok], b[ok])
        return None


class Slam:
    def __init__(self, T, ratio=0.7, floor=0, second=False, off=()):
        self.m, self.T, self.V, self.off = Map(), T, np.eye(3), off
        self.ratio, self.floor, self.second = ratio, floor, second
        self.n_ref, self.lost, self.old = 0, 0, None
        self.ids, self.log, self.searched = [], [], []
        self.rng = np.random.default_rng(1)

    def track(self, T, z, d):
        """The pose near T, and the point of each detection, or -1."""
        m, out = self.m, np.full(len(z), -1)
        ids = m.local_points(self.ids)
        if "covisibility" in self.off:  # those of the last ten keyframes
            ids = np.flatnonzero(m.incidence()[-10:].any(0))
        self.searched.append(len(ids))
        P = m.X[ids]
        near = np.linalg.norm(act(T, z)[:, None] - P, axis=2) < 1
        i, j = match(d, m.d[ids], near)
        ok = np.ones(len(i), bool)
        for _ in range(3):
            if ok.sum() < FEWEST:
                return T, out
            T = fit(z[i[ok]], P[j[ok]])
            ok = distance(T, z[i], P[j]) < 0.3
        out[i[ok]] = ids[j[ok]]
        inside = np.linalg.norm(P - T[:2, 2], axis=1) < 0.9 * RANGE
        m.life[ids[inside], 1] += 1
        m.life[ids[inside & np.isin(ids, out)], 2] += 1
        return T, out

    def join(self, z, d):
        """When the old map knows this frame, it takes over the new one."""
        (old, since), new = self.old, self.m
        T = old.relocalise(z, d, self.rng)
        if T is None:
            return
        self.ids = match(d, old.d, old.incidence().any(0))[1]  # go on there
        D, n, k = T @ np.linalg.inv(self.T), len(old.X), len(old.T)
        old.T += [D @ T_new for T_new in new.T]
        old.obs += [{p + n: z for p, z in o.items()} for o in new.obs]
        for i, (p, rel) in new.parent.items():
            old.parent[i + k] = p + k, rel
        old.X = np.r_[old.X, act(D, new.X)]
        old.d = np.r_[old.d, new.d]
        old.life = np.r_[old.life, new.life + [k, 0, 0]]
        self.log[since:] = [(i + k, r) for i, r in self.log[since:]]
        self.m, self.T, self.old = old, T, None

    def step(self, z, d):
        m, T, out = self.m, self.T @ self.V, np.full(len(z), -1)
        if m.T:
            T, out = self.track(T, z, d)
            if sum(out >= 0) < FEWEST and "relocalisation" not in self.off:
                T_map = m.relocalise(z, d, self.rng)
                if T_map is not None:
                    self.ids = match(d, m.d, m.incidence().any(0))[1]
                    T, out = self.track(T_map, z, d)
        n = sum(out >= 0)
        if self.second and not self.old and m.T and n < FEWEST <= len(z):
            self.old, self.m = (m, len(self.log)), Map()
            m = self.m
        if m.T and n < FEWEST:
            self.lost += 1  # coast, and write nothing into the map
        else:
            self.ids, self.n_ref = out[out >= 0], self.n_ref or n
            if not m.T or n < max(self.ratio * self.n_ref, self.floor):
                m.add_keyframe(T, z, d, out)
                self.ids, self.n_ref = list(m.obs[-1]), 0
                if "point culling" not in self.off:
                    m.cull_points()
                m.cull_keyframes()
        self.V, self.T = np.linalg.inv(self.T) @ T, T
        self.log.append((len(m.T) - 1, np.linalg.inv(m.T[-1]) @ T))
        if self.old and len(z):
            self.join(z, d)


def alley(n=400, length=80.0, noise=0.05, flips=0.05, seed=0,
          dark=()):
    """A robot drives down a winding alley and reverses out of it. A frame
    sees 8 of 10 landmarks in range and 10 false ones, unless it is dark."""
    rng = np.random.default_rng(seed)
    x = length / 2 * (1 - np.cos(2 * np.pi * np.arange(n) / n))
    truth = [pose(s, 5 * np.sin(s / 8), np.cos(s / 8) / 2) for s in x]
    L = rng.uniform([-8, -10], [length + 8, 10], (500, 2))
    D = rng.random((500, BITS)) < 0.5
    frames = []
    for T in truth:
        z = act(np.linalg.inv(T), L)
        see = np.linalg.norm(z, axis=1) < RANGE
        see &= rng.random(500) < 0.8
        z = z[see] + rng.normal(0, noise, (see.sum(), 2))
        d = D[see] ^ (rng.random((len(z), BITS)) < flips)
        z = np.r_[z, rng.uniform(-6, 6, (10, 2))]
        d = np.r_[d, rng.random((10, BITS)) < 0.5]
        k = 0 if len(frames) in dark else len(z)
        frames.append((z[:k], d[:k]))
    return truth, frames


def drive(truth, frames, **options):
    s = Slam(truth[0], **options)
    for z, d in frames:
        s.step(z, d)
    T = np.array([s.m.pose(k) @ rel for k, rel in s.log])
    return s, np.linalg.norm((T - truth)[:, :2, 2], axis=1)


def hand_map(rows, poses=None):
    """A map with given keyframe rows, without positions."""
    m = Map()
    m.obs = [dict.fromkeys(r, 0) for r in rows]
    m.T = poses or [np.eye(3)] * len(rows)
    n = 1 + max(max(r) for r in rows)
    m.X, m.life = np.zeros((n, 2)), np.tile([0, 1, 1], (n, 1))
    return m


def test_pose_by_hand():
    # from (1, 0) looking along +y: 2 m ahead and 1 m left is (0, 2)
    z, X = np.array([[[2.0, 1], [0, 0], [1, 0]], [[0, 2], [1, 0], [1, 1]]])
    T = pose(1, 0, np.pi / 2)
    np.testing.assert_allclose(act(T, z), X, atol=1e-12)
    np.testing.assert_allclose(fit(z, X), T, atol=1e-12)


def test_covisibility_by_hand():
    m = hand_map([range(1, 7), range(4, 10), range(6, 11), [30]])
    W = m.incidence() @ m.incidence().T
    assert (W[0, 1], W[0, 2], W[1, 2]) == (3, 1, 4)
    # keyframe 2 owns point 10, and its best neighbour is keyframe 1
    assert list(m.local_points([10], size=2)) == list(range(4, 11))
    # keyframe 3 shares nothing, so it is nobody's neighbour
    assert list(m.local_points([10], size=9)) == list(range(1, 11))


def test_which_keyframes_go():
    own = [range(20 + 9 * k, 29 + 9 * k) for k in range(5)]

    def goes(n_points, n_others):
        rows = [[*range(n_points), *own[k]] for k in range(n_others)]
        m = hand_map([rows[0], range(10), *rows[1:], own[4]])
        m.cull_keyframes()
        return list(m.parent) == [1]

    assert goes(10, 4) and not goes(9, 4) and not goes(10, 3)


def test_culled_keyframes_one_by_one():
    # six that see the same: when two are gone, the rest have only three
    T = [pose(0, 2 * k, np.pi / 2) for k in range(6)]
    m = hand_map([range(10)] * 6, T)
    m.cull_keyframes()
    assert list(m.parent) == [1, 2]
    # keyframe 0 turns left and moves: number 1 is still 2 m ahead of it
    m.T[0] = pose(1, 0, np.pi)
    np.testing.assert_allclose(m.pose(1), pose(-1, 0, np.pi), atol=1e-12)


def test_which_points_go():
    m = hand_map([[0, 1, 2], [1, 2], [2]])
    m.life[1, 1:] = 9, 2  # found in 2 of 9 frames
    m.cull_points()
    assert [list(r) for r in m.obs] == [[2], [2], [2]]


def test_perfect_detections_give_the_truth():
    truth, frames = alley(noise=0, flips=0)
    s, e = drive(truth, frames)
    assert e.max() < 1e-9 and s.lost == 0
    # a landmark is detected 8 times in 10, and the map has noticed
    _, visible, found = s.m.life[s.m.incidence().sum(0) > 2].T
    assert abs(found.sum() / visible.sum() - 0.8) < 0.05
    T = s.m.relocalise(*frames[150], s.rng)
    np.testing.assert_allclose(T, truth[150], atol=1e-9)
    np.testing.assert_allclose(truth[-2] @ s.V, truth[-1], atol=1e-9)
    # the right descriptors in the wrong places are no place at all
    z, d = frames[150]
    assert s.m.relocalise(s.rng.permutation(z), d, s.rng) is None


def test_joined_map_gives_the_truth():
    truth, frames = alley(noise=0, flips=0, dark=range(90, 120))
    s, e = drive(truth, frames, ratio=0.9, second=True)
    assert s.old is None and s.lost == 30 and e[110] > 1
    assert e[:90].max() < 1e-9 and e[120:].max() < 1e-9
    for T, seen in zip(s.m.T, s.m.obs):  # every point where it was seen
        for p, z in seen.items():
            np.testing.assert_allclose(act(T, z), s.m.X[p], atol=1e-9)


def main():
    truth, frames = alley()
    home, out = (alley(dark=range(a, a + 30))[1] for a in (280, 90))
    print(f"{'':25} keyframes points searched lost  off   end")
    for name, data, options in (
        ("full system", frames, {}),
        ("window, not covisibility", frames, {"off": ["covisibility"]}),
        ("no point culling", frames, {"off": ["point culling"]}),
        ("ratio 0.9", frames, {"ratio": 0.9}),
        ("ratio 0.4", frames, {"ratio": 0.4}),
        ("  at least 20 points", frames, {"ratio": 0.4, "floor": 20}),
        ("dark on the way back", home, {}),
        ("  no relocalisation", home, {"off": ["relocalisation"]}),
        ("dark on the way out", out, {}),
        ("  a second map", out, {"second": True}),
    ):
        s, e = drive(truth, data, **options)
        made, gone = len(s.m.T), len(s.m.parent)
        points = s.m.incidence().any(0).sum()
        print(f"{name:25} {made - gone:3} of {made:2} {points:6} "
              f"{np.mean(s.searched):8.0f} {s.lost:4} {(e > 1).sum():4} "
              f"{e[-1]:5.2f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
