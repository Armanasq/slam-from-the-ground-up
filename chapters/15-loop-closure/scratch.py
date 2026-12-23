import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

BITS = 256
KINDS = 1000      # kinds of corner that exist in all towns
FLIP = 0.08       # share of bits that change between two views
WORDS = 400
LAP = 118         # frames in the first lap
GAP = 20          # the last frames are never loop candidates
NEAR = 10.0       # m, closer than this two views overlap
ENOUGH = 8        # matches that must agree on one motion
DRIFT = 12.0      # m, odometry after the first lap, one sigma
F, W, H = 500.0, 640, 480


def hamming(A, B):
    """Distances (n, m) between descriptors (n, BITS) and (m, BITS)."""
    a, b = 1 - 2 * A.astype(np.float32), 1 - 2 * B.astype(np.float32)
    return (BITS - a @ b.T) / 2


def vocabulary(D, k, rng, rounds=8):
    words = D[rng.choice(len(D), k, replace=False)]
    for _ in range(rounds):
        w = hamming(D, words).argmin(1)
        for i in np.unique(w):
            words[i] = D[w == i].mean(0) > 0.5
    return words


def rarity(w, k):
    n = np.bincount(w, minlength=k)
    return np.log(len(w) / np.maximum(n, 1))


def bow(w, idf):
    v = np.bincount(w, minlength=len(idf)) / len(w) * idf
    return v / v.sum()


class Index:
    def __init__(self, k):
        self.rows = [[] for _ in range(k)]
        self.n = self.touched = 0

    def add(self, v):
        for i in np.flatnonzero(v):
            self.rows[i].append((self.n, v[i]))
        self.n += 1

    def scores(self, v):
        s = np.zeros(self.n)
        for i in np.flatnonzero(v):
            for image, value in self.rows[i]:
                s[image] += min(value, v[i])
            self.touched += len(self.rows[i])
        return s


def precision_recall(score, right, n_pos):
    order = np.argsort(-score)
    s, tp = score[order], np.cumsum(right[order])
    last = np.append(s[1:] != s[:-1], True)
    return s[last], (tp / np.arange(1, len(s) + 1))[last], tp[last] / n_pos


def match(a, b):
    d = hamming(a, b)
    i, j = np.arange(len(a)), d.argmin(1)
    ok = (d.argmin(0)[j] == i) & (d[i, j] < BITS / 4)
    return i[ok], j[ok]


def agreeing(p, q, rng, tries=300, tol=5.0):
    """Most matches (n, 2) that one shift, turn and scale explains."""
    p, q, n = p @ [1, 1j], q @ [1, 1j], len(p)
    if n < 2:
        return n
    i = rng.integers(n, size=(tries, 1))
    j = (i + rng.integers(1, n, size=(tries, 1))) % n    # never i again
    a = (q[i] - q[j]) / (p[i] - p[j])
    return int((abs(a * (p - p[i]) + q[i] - q) < tol).sum(1).max())


def steady(best, k=3, near=3):
    """True where the last k queries point to neighbouring frames."""
    ok = np.zeros(len(best), bool)
    for q in range(k - 1, len(best)):
        ok[q] = np.ptp(best[q - k + 1:q + 1]) <= near
    return ok


def street(rng, copied=None, n=60):
    """n houses of 10 m: kinds (n, 40) and places (n, 40, 2) in m."""
    p = 1 / (np.arange(KINDS) + 20)
    kind = np.array([rng.choice(KINDS, 40, p=p / p.sum())
                     for _ in range(n)])
    xy = rng.uniform((0, -4), (10, 4), (n, 40, 2))
    if copied:
        kind[n // 2:] = kind[:n // 2]
    if copied == "houses":
        xy[n // 2:] = xy[:n // 2]
    xy[..., 0] += 10 * np.arange(n)[:, None]
    return kind.ravel(), xy.reshape(-1, 2)


def drive(rng, kind, xy):
    """Down the street, then the first 200 m again. Places (m,), images."""
    s = np.r_[np.arange(5, 595, 5.0), np.arange(5, 200, 5.0)]
    s = s + rng.uniform(-1, 1, len(s))
    looks = np.random.default_rng(0).random((KINDS, BITS)) < 0.5
    images = []
    for x in s:
        t = rng.normal(0, 0.03)
        p = (xy - (x, 0)) @ [1, 1j] * np.exp(1j * t)
        p = F * p / rng.uniform(9, 11)
        see = (abs(p.real) < W / 2) & (abs(p.imag) < H / 2)
        see &= rng.random(len(p)) < 0.7
        uv = np.c_[p.real, p.imag][see] + rng.normal(size=(see.sum(), 2))
        cars = rng.uniform((-W / 2, -H / 2), (W / 2, H / 2), (20, 2))
        k = np.r_[kind[see], rng.integers(KINDS, size=20)]
        flip = rng.random((len(k), BITS)) < FLIP
        images.append((np.r_[uv, cars], looks[k] ^ flip))
    return s, images


def recognise(s, images, words, idf, rng, top=1, odo=None):
    """For each query: best score, its frame, is it right, how many
    matches agree, was there anything to find."""
    index, out = Index(len(words)), []
    for q, (uv, d) in enumerate(images):
        v = bow(hamming(d, words).argmin(1), idf)
        if q > GAP:
            r = index.scores(v)[:q - GAP]
            if odo is not None:
                r[abs(odo[:q - GAP] - odo[q]) > 3 * DRIFT] = 0
            j, n = int(r.argmax()), 0
            for c in np.argsort(-r)[:top]:
                a, b = match(d, images[c][1])
                m = agreeing(uv[a], images[c][0][b], rng)
                if r[c] > 0 and m > n:
                    j, n = c, m
            away = abs(s[:q - GAP] - s[q])
            out.append((r[j], j, away[j] < NEAR, n, away.min() < NEAR))
        index.add(v)
    return [np.array(c) for c in zip(*out)] + [index]


def test_words_are_majorities():
    rng = np.random.default_rng(0)
    A, B = rng.random((2, 9, BITS)) < 0.5
    np.testing.assert_array_equal(
        hamming(A, B), (A[:, None] != B[None]).sum(2))
    D = np.zeros((3, BITS), bool)
    D[0, :3], D[1, :2], D[2, :1] = True, True, True
    word = vocabulary(D, 1, rng)[0]
    assert word[:2].all() and not word[2:].any()    # 3, 2, 1 of 3 votes
    noisy = np.repeat(A, 200, 0) ^ (rng.random((1800, BITS)) < FLIP)
    words = vocabulary(noisy, 60, rng)
    assert (hamming(A, words).min(1) == 0).all()


def test_two_documents_by_hand():
    train = np.repeat(np.arange(5), (40, 20, 20, 10, 10))
    idf, index = rarity(train, 5), Index(5)
    index.add(bow(np.array([0, 0, 1, 3]), idf))
    s = index.scores(bow(np.array([0, 1, 2, 4]), idf))
    np.testing.assert_allclose(s, 0.3923, atol=1e-4)


def test_index_equals_l1_distance():
    rng = np.random.default_rng(0)
    idf, index = rng.uniform(1, 5, 50), Index(50)
    V = [bow(rng.integers(50, size=30), idf) for _ in range(20)]
    for v in V:
        index.add(v)
    want = [1 - abs(v - V[3]).sum() / 2 for v in V]
    np.testing.assert_allclose(index.scores(V[3]), want, atol=1e-12)


def test_precision_recall_by_hand():
    score = np.array([0.5, 0.8, 0.9, 0.8])
    right = np.array([True, False, True, True])
    t, p, r = precision_recall(score, right, n_pos=4)
    np.testing.assert_allclose(t, [0.9, 0.8, 0.5])
    np.testing.assert_allclose(p, [1, 2 / 3, 3 / 4])
    np.testing.assert_allclose(r, [1 / 4, 2 / 4, 3 / 4])


def test_matches_and_motion():
    rng = np.random.default_rng(0)
    a = rng.random((40, BITS)) < 0.5
    order = rng.permutation(40)
    b = a[order] ^ (rng.random(a.shape) < FLIP)
    c, d = rng.random((2, *a.shape)) < 0.5          # without a partner
    i, j = match(np.r_[a, a[:5], c], np.r_[b, d])
    assert len(i) == 40                             # copies: only once
    np.testing.assert_array_equal(order[j], i)
    p, q = rng.uniform(-300, 300, (2, 40, 2))
    c, z = 1.1 * np.cos(0.3), 1.1 * np.sin(0.3)
    q[:12] = p[:12] @ [[c, z], [-z, c]] + (40, -20)
    assert agreeing(p, q, rng) == 12
    assert agreeing(p[12:], q[12:], rng) < ENOUGH
    q[:12, 0] *= -1                                 # a mirror is no motion
    assert agreeing(p, q, rng) < ENOUGH


def test_steady_by_hand():
    best = np.array([4, 5, 6, 90, 7, 8, 6])
    np.testing.assert_array_equal(
        steady(best), [False, False, True, False, False, False, True])


def test_known_position_finds_the_right_copy():
    rng = np.random.default_rng(0)
    s, images = drive(rng, *street(rng, "houses"))
    D = np.vstack([d for _, d in images])
    words = vocabulary(D, WORDS, rng)
    idf = rarity(hamming(D, words).argmin(1), WORDS)
    _, _, right, n, there, _ = recognise(
        s, images, words, idf, rng, odo=s)
    np.testing.assert_array_equal(n >= ENOUGH, there)
    assert right[there].all() and there.sum() == len(s) - LAP


def main():
    rng = np.random.default_rng(1)
    s, images = drive(rng, *street(rng))
    D = np.vstack([d for _, d in images])
    words = vocabulary(D, WORDS, rng)
    idf = rarity(hamming(D, words).argmin(1), WORDS)

    seen = [recognise(*drive(rng, *street(rng)), words, idf, rng)
            for _ in range(21)]
    limit = [score[~right].max() for score, _, right, *_ in seen]
    fooled = sum((score[~right] > t).any()
                 for t, (score, _, right, *_) in zip(limit, seen[1:]))
    index = seen[0][-1]
    print(f"the index reads {2 * index.touched / WORDS / index.n**2:.1%}"
          " of all entries")
    print(f"best threshold of one street, {min(limit):.2f} to "
          f"{max(limit):.2f}, used in the next: false loops in "
          f"{fooled} of 20")
    print("39 to find: right/false  best   score  in a row  geometry"
          "  5 tried  odometry")
    for name, copied in (("ordinary", None), ("same parts", "parts"),
                         ("same houses", "houses")):
        s, images = drive(rng, *street(rng, copied))
        odo = s + (np.arange(len(s)) >= LAP) * rng.normal(0, DRIFT)
        score, best, right, n, there, _ = recognise(
            s, images, words, idf, rng)
        high = score > max(limit)
        pick = [(right, high), (right, high & steady(best)),
                (right, n >= ENOUGH)]
        for top, near in ((5, None), (1, odo)):
            _, _, ok, m, *_ = recognise(
                s, images, words, idf, rng, top, near)
            pick.append((ok, m >= ENOUGH))
        _, p, r = precision_recall(score, right, there.sum())
        print(f"  {name:20}{r[p == 1].max(initial=0):7.2f}", *(
            f"{f'{(ok & y).sum()}/{(~ok & y).sum()}':>8}"
            for ok, y in pick))


if __name__ == "__main__":
    main()
