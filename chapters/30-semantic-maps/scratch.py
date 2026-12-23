"""Chapter 30 from scratch: fuse labels, decide which detection belongs to
which object, and ask the resulting map. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS = ["car", "van", "bicycle"]
# row: what it is, column: what the network says
CONFUSION = np.array([[0.8, 0.15, 0.05],
                      [0.35, 0.6, 0.05],
                      [0.1, 0.1, 0.8]])
LIMIT = -2 * np.log(0.01)  # chi-square, 2 degrees of freedom, 1 percent


def normalise(L):
    """Log-probabilities up to a constant (..., K) to probabilities."""
    p = np.exp(L - L.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def evidence(label, last, M, repeat=0.0):
    """log p(label | class, last label), a vector over the classes. With
    chance repeat the network says again what it said last."""
    if last is None:
        return np.log(M[:, label])
    return np.log(repeat * (label == last) + (1 - repeat) * M[:, label])


def fuse(labels, M, repeat=0.0):
    """Class probabilities after a sequence of labels, flat prior."""
    before = [None, *labels[:-1]]
    return normalise(sum(evidence(y, b, M, repeat)
                         for y, b in zip(labels, before)))


def say(kind, n, rng, repeat=0.0, last=None):
    """n labels that the network gives to an object of this kind."""
    out = []
    for _ in range(n):
        if last is None or rng.random() > repeat:
            last = rng.choice(len(KINDS), p=CONFUSION[kind])
        out.append(int(last))
    return out


def repeat_rate(kinds, runs):
    """The chance of a repeat, from label sequences of known objects: the
    share of equal neighbours, less what equals by accident."""
    same = np.mean([np.mean(np.diff(r) == 0) for r in runs])
    luck = np.mean((CONFUSION[kinds] ** 2).sum(1))
    return max(0.0, (same - luck) / (1 - luck))


def noise(z, eye):
    """Covariance (2, 2) of a position measured from eye: the depth, along
    the line of sight, is worse than the direction."""
    u = (z - eye) / np.linalg.norm(z - eye)
    return 0.5**2 * np.outer(u, u) + 0.1**2 * (np.eye(2) - np.outer(u, u))


def distance(d, S):
    """Squared Mahalanobis distance of a difference d with covariance S."""
    return d @ np.linalg.solve(S, d)


def pair(D, exclusive=True):
    """Which detection (column) goes to which object (row), from squared
    Mahalanobis distances. Returns (object, detection) pairs."""
    if exclusive:
        # leaving a pair out costs LIMIT, so a bad pair is never forced
        i, j = linear_sum_assignment(np.minimum(D, LIMIT))
    else:
        i, j = D.argmin(0), np.arange(D.shape[1])
    return [(a, b) for a, b in zip(i, j) if D[a, b] < LIMIT]


def merge(o, x, P, log, frames):
    """Fold another estimate of the same object into o."""
    K = o["P"] @ np.linalg.inv(o["P"] + P)
    o["x"] = o["x"] + K @ (x - o["x"])
    o["P"] = o["P"] - K @ o["P"]
    o["log"] = o["log"] + log
    o["frames"] = o["frames"] | frames


def observe(objects, Z, labels, eye, frame, exclusive=True):
    """Put one frame of detections Z (n, 2) into the list of objects."""
    R = [noise(z, eye) for z in Z]
    pairs = []
    if objects and len(Z):
        D = np.array([[distance(z - o["x"], o["P"] + r)
                       for z, r in zip(Z, R)] for o in objects])
        pairs = pair(D, exclusive)
    for i, j in pairs:
        merge(objects[i], Z[j], R[j], np.log(CONFUSION[:, labels[j]]),
              {frame})
    for j in set(range(len(Z))) - {j for _, j in pairs}:
        objects.append({"x": Z[j], "P": R[j], "frames": {frame},
                        "log": np.log(CONFUSION[:, labels[j]])})


def tidy(objects, fewest=3):
    """Join objects that lie on each other and were never seen in the
    same frame, then drop those seen in fewer than `fewest` frames."""
    out = []
    for o in sorted(objects, key=lambda o: -len(o["frames"])):
        for a in out:
            if (distance(o["x"] - a["x"], o["P"] + a["P"]) < LIMIT
                    and not o["frames"] & a["frames"]):
                merge(a, o["x"], o["P"], o["log"], o["frames"])
                break
        else:
            out.append(dict(o))
    return [o for o in out if len(o["frames"]) >= fewest]


def street(rng, gap, n=12):
    """Parked things on both sides of the x axis, in groups of three with
    gap metres between neighbours: positions and kinds."""
    x = 3 + 10 * (np.arange(n) // 6) + gap * (np.arange(n) % 3)
    y = np.where(np.arange(n) % 6 < 3, 4.0, -4.0)
    return np.c_[x, y], rng.integers(0, 3, n)


def drive(rng, gap, exclusive=True, steps=60):
    """Drive along the street and map it. Returns truth and objects."""
    X, kinds = street(rng, gap)
    objects = []
    for k in range(steps):
        eye = np.array([0.35 * k - 2, 0])
        ahead = X[:, 0] - eye[0]
        ids = np.flatnonzero((ahead > 0.5) & (ahead < 9)
                             & (rng.random(len(X)) < 0.9))
        Z = np.array([X[i] + np.linalg.cholesky(noise(X[i], eye))
                      @ rng.normal(size=2) for i in ids])
        labels = [say(kinds[i], 1, rng)[0] for i in ids]
        observe(objects, Z, labels, eye, k, exclusive)
    return X, kinds, objects


def scene_graph(places, objects):
    """Nodes 0, 1, ... are the places in driving order, the rest objects.
    Each object hangs on its nearest place. Returns kinds and links."""
    kinds = ["place"] * len(places)
    links = {i: {i - 1, i + 1} & set(range(len(places)))
             for i in range(len(places))}
    for o in objects:
        near = int(np.linalg.norm(places - o["x"], axis=1).argmin())
        links[len(kinds)] = {near}
        links[near].add(len(kinds))
        kinds.append(KINDS[o["log"].argmax()])
    return kinds, links


def owned(X, objects):
    """How many of the true positions X have an object of their own within
    0.2 m."""
    D = np.array([[np.linalg.norm(x - o["x"]) for o in objects] for x in X])
    D = np.minimum(D, 0.2)
    return int((D[linear_sum_assignment(D)] < 0.2).sum())


def find(graph, start, wanted):
    """The nodes of the wanted kind that are fewest links from start, and
    how many links away they are."""
    kinds, links = graph
    ring, seen, far = {start}, {start}, 0
    while ring:
        found = sorted(i for i in ring if kinds[i] == wanted)
        if found:
            return found, far
        ring = set().union(*(links[i] for i in ring)) - seen
        seen, far = seen | ring, far + 1
    return [], None


def test_fusion_by_hand():
    # five classes, right with 0.9: two votes against one
    M = np.full((5, 5), 0.025) + 0.875 * np.eye(5)
    p = fuse([0, 0, 1], M)
    np.testing.assert_allclose(p, np.array([1296, 36, 1, 1, 1]) / 1335)


def test_fusion_against_counting():
    # among many objects with the same labels, how many are of each kind?
    rng = np.random.default_rng(0)
    kinds = rng.integers(0, 3, 60000)
    runs = np.array([say(k, 3, rng, repeat=0.5) for k in kinds])
    for labels in ([0, 0, 0], [1, 1, 0], [2, 0, 0]):
        k = kinds[(runs == labels).all(1)]
        share = np.bincount(k, minlength=3) / len(k)
        p = fuse(labels, CONFUSION, repeat=0.5)
        np.testing.assert_allclose(p, share, atol=4 * 0.5 / len(k) ** 0.5)


def test_pairs_against_all_permutations():
    from itertools import permutations

    rng = np.random.default_rng(0)
    for _ in range(50):
        D = rng.uniform(0, 15, (4, 4))
        best = min(sum(min(D[i, j], LIMIT) for i, j in enumerate(p))
                   for p in permutations(range(4)))
        got = pair(D)
        ours = sum(D[i, j] for i, j in got) + LIMIT * (4 - len(got))
        np.testing.assert_allclose(ours, best)


def test_merge_against_least_squares():
    rng = np.random.default_rng(0)
    Z = rng.normal([4, 3], 0.3, (5, 2))
    R = np.array([noise(z, np.array([k, 0])) for k, z in enumerate(Z)])
    o = {"x": Z[0], "P": R[0], "log": 0, "frames": {0}}
    for k in range(1, 5):
        merge(o, Z[k], R[k], 0, {k})
    W = np.linalg.inv(R)
    P = np.linalg.inv(W.sum(0))
    np.testing.assert_allclose(o["P"], P)
    np.testing.assert_allclose(o["x"], P @ np.einsum("nij,nj->i", W, Z))


def test_noise_by_hand():
    # seen from the left, the depth is along x
    R = noise(np.array([5.0, 1]), np.array([2.0, 1]))
    np.testing.assert_allclose(R, [[0.25, 0], [0, 0.01]])


def test_find_by_hand():
    places = np.array([[0, 0], [5, 0], [10, 0]])
    objects = [{"x": np.array(x), "log": np.eye(3)[k]}
               for x, k in (([4, 3], 0), ([9, 3], 2), ([11, 3], 2))]
    graph = scene_graph(places, objects)
    assert graph[1][1] == {0, 2, 3}
    assert find(graph, 0, "bicycle") == ([4, 5], 3)
    assert find(graph, 0, "van") == ([], None)


def main():
    rng = np.random.default_rng(0)
    print("20 labels per object    stated   right")
    for repeat in (0, 0.8):
        kinds = rng.integers(0, 3, 2000)
        runs = [say(k, 20, rng, repeat) for k in kinds]
        # the first 300 objects are known and teach the rate of repeats
        rate = repeat_rate(kinds[:300], runs[:300])
        print(f"true rate of repeats {repeat}, estimated {rate:.3f}")
        for name, q in (("independent", 0), ("with repeats", rate)):
            p = np.array([fuse(r, CONFUSION, q) for r in runs[300:]])
            right = (p.argmax(1) == kinds[300:]).mean()
            print(f"  model {name:12} {p.max(1).mean():8.3f} {right:7.3f}")

    print("20 streets of 12 things     objects  things with their own")
    for gap in (1.2, 0.5):
        for name, exclusive in (("nearest", False), ("one to one", True)):
            rows = np.zeros((2, 2), int)
            for seed in range(20):
                X, _, o = drive(np.random.default_rng(seed), gap, exclusive)
                rows += [(len(m), owned(X, m)) for m in (o, tidy(o))]
            for (a, b), more in zip(rows, ("", ", tidied")):
                print(f"{gap} m, {name + more:20} {a:6} {b:9}")

    places = np.c_[np.arange(0, 21, 5), np.zeros(5)]
    X, kinds, o = drive(np.random.default_rng(3), 0.5)
    real = [{"x": x, "log": np.eye(3)[k]} for x, k in zip(X, kinds)]
    for name, m in (("truth", real), ("map", o), ("tidied", tidy(o))):
        graph = scene_graph(places, m)
        found, far = find(graph, 0, "bicycle")
        print(f"{name:7} nearest bicycles: {len(found)}, {far} links away; "
              f"things at place 1: {len(graph[1][1]) - 2}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
