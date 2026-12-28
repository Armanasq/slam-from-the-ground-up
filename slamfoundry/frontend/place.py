"""Place recognition (chapter 15): revisit labels from ground-truth positions, a vocabulary of binary words built by
k-medians on ORB descriptors, tf-idf bag-of-words vectors and the L1 score, the normalised score with islands and
temporal consistency, Scan Context for LiDAR, precision-recall curves, and anchoring a second session.

Conventions: descriptors are uint8 arrays (N, 32), 256 bits, as cv2.ORB returns them. A bag-of-words vector is a dense
float array over the W words, L1-normalised. Frames are indices into one sequence; a query i only searches frames
j <= i - gap. Scan Context rows are rings (near to far), columns are sectors counter-clockwise from the sensor's +x axis.
"""
import os
from functools import cached_property

import numpy as np
from scipy import sparse

from .. import _native
from . import twoview, vo
from .features import POPCOUNT, _popcount64, hamming

# ---------------------------------------------------------------- labels


def revisit_labels(p, radius=4.0, gap=100):
    """Ground-truth revisits: has[i] is True when some frame j <= i - gap lies within `radius` m of frame i.
    p: (N, 3) positions. Returns has (N,) and the nearest such distance (inf when none)."""
    n = len(p)
    dmin = np.full(n, np.inf)
    for i in range(gap, n):
        dmin[i] = np.min(np.linalg.norm(p[: i - gap + 1] - p[i], axis=1))
    return dmin <= radius, dmin


# ---------------------------------------------------------------- vocabulary of binary words


def _words64(D):
    """Descriptors (N, bytes) as 64-bit words, filled up with zeros."""
    return np.pad(D, ((0, 0), (0, -D.shape[1] % 8))).view(np.uint64)


def _majority(D):
    """Bitwise median of binary descriptors: a bit is 1 when more than half of them have it (a tie gives 0)."""
    bits = np.unpackbits(D, axis=1)
    return np.packbits(2 * bits.sum(0, dtype=np.int64) > len(D))


def kmedians(D, k, rng, iters=10):
    """k-medians in Hamming space with k-means++ seeding, as DBoW2 clusters binary descriptors. Returns centres (k', 32)
    and the label of every descriptor; k' < k when D has fewer than k distinct rows."""
    U = np.unique(D, axis=0)
    if len(U) <= k:
        return U, np.argmin(hamming(D, U), 1)
    C = [D[rng.integers(len(D))]]
    d2 = hamming(D, C[0][None])[:, 0].astype(float) ** 2
    for _ in range(k - 1):                                       # k-means++: next seed with probability ~ d^2
        C.append(D[rng.choice(len(D), p=d2 / d2.sum())] if d2.sum() > 0 else D[rng.integers(len(D))])
        d2 = np.minimum(d2, hamming(D, C[-1][None])[:, 0].astype(float) ** 2)
    C = np.array(C)
    lab = np.argmin(hamming(D, C), 1)
    for _ in range(iters):
        C = np.array([_majority(D[lab == c]) if np.any(lab == c) else C[c] for c in range(len(C))])
        new = np.argmin(hamming(D, C), 1)
        if np.array_equal(new, lab):
            break
        lab = new
    return C, lab


class Vocabulary:
    """A tree of k branches and L levels built by k-medians, node by node (DBoW2); its leaves are the words. idf of a
    word is log(n / n_i) with n training descriptors in all and n_i in the word (Gao's eq. 10.5). # eq-bow-idf
    For system.KeyframeSLAM it is a place recogniser. Any object with W, describe and scores can take its place there."""

    def __init__(self, D, k=10, L=4, rng=None, iters=10):
        rng = np.random.default_rng(0) if rng is None else rng
        self.k, self.L = k, L
        centres, children, word = [np.zeros(32, np.uint8)], [[]], [-1]
        todo = [(0, np.arange(len(D)), 0)]
        while todo:
            node, idx, level = todo.pop()
            if level == L or len(idx) <= k:
                continue
            C, lab = kmedians(D[idx], k, rng, iters)
            for c in range(len(C)):
                centres.append(C[c]); children.append([]); word.append(-1)
                children[node].append(len(centres) - 1)
                todo.append((len(centres) - 1, idx[lab == c], level + 1))
        self.centres = np.array(centres)
        self.children = [np.array(c, int) for c in children]
        leaves = [i for i in range(len(centres)) if len(self.children[i]) == 0]
        self.word = np.full(len(centres), -1)
        self.word[leaves] = np.arange(len(leaves))
        self.W = len(leaves)
        counts = np.bincount(self.transform(D), minlength=self.W)
        self.idf = np.log(len(D) / np.maximum(counts, 1))

    @cached_property
    def _table(self):
        """The children of every node as one array, filled up with -1, and the centres as 64-bit words."""
        n = np.array([len(c) for c in self.children])
        table = np.full((len(n), max(n.max(), 1)), -1)
        table[np.arange(table.shape[1]) < n[:, None]] = np.concatenate(self.children)
        return table, _words64(self.centres)

    def transform(self, D):
        """Word id of every descriptor: from the root, the child with the smallest Hamming distance, down to a leaf."""
        table, centres = self._table
        node = np.zeros(len(D), int)
        for s in range(0, len(D), 1024):                                   # small enough for the cache
            d, at = _words64(D[s:s + 1024])[:, None], node[s:s + 1024]
            for _ in range(self.L):
                ch = table[at]
                dist = _popcount64(d ^ centres[ch]).sum(-1).astype(int)
                dist[ch < 0] = 1 << 30
                best = ch[np.arange(len(at)), np.argmin(dist, 1)]
                at[:] = np.where(best < 0, at, best)
        return self.word[node]

    def describe(self, image, desc):
        """The vector (W,) that stands for an image: here the bag of words of its descriptors. The image itself is not used."""
        return bow(self.transform(desc), self.idf)

    def scores(self, v, V):
        """How alike v (W,) is to every row of V (n, W), larger is more: DBoW2's L1 score, as a sum of minima (eq-bow-min)."""
        part = np.empty((32, V.shape[1]), np.float32)                          # 32 rows at a time stay in the cache
        return np.concatenate([np.zeros(0, np.float32)] + [np.minimum(x, v, out=part[:len(x)]).sum(1) for x in (V[i:i + 32] for i in range(0, len(V), 32))])

    def _arrays(self):
        """The tree as arrays, in a file of its own or in that of a map."""
        edge = np.array([(i, c) for i, ch in enumerate(self.children) for c in ch], np.int64).reshape(-1, 2)
        return dict(voc_centre=self.centres, voc_word=self.word, voc_edge=edge, voc_idf=self.idf)

    @classmethod
    def _of(cls, k, L, voc_centre, voc_word, voc_edge, voc_idf):
        """The vocabulary of _arrays(), or ValueError: a wrong index would be followed without a word."""
        n, W = len(voc_centre), len(voc_idf)
        for x, name, kind, shape in ((voc_centre, "voc_centre", "u", (n, 32)), (voc_word, "voc_word", "i", (n,)),
                                     (voc_edge, "voc_edge", "i", (n - 1, 2)), (voc_idf, "voc_idf", "f", (W,))):
            if x.dtype.kind != kind or x.shape != shape:
                raise ValueError(f"{name} is {x.dtype} {x.shape}, not {shape}")
        (up, down), leaf, level = voc_edge.T, np.ones(n, bool), np.zeros(n, int)
        if np.any(up < 0) or np.any(down <= up) or np.any(np.diff(up) < 0) or not np.array_equal(np.sort(down), np.arange(1, n)):
            raise ValueError("voc_edge is not a tree")
        leaf[up] = False
        for i, j in voc_edge:
            level[j] = level[i] + 1
        if level.max() > L or np.any(voc_word[leaf] < 0) or np.any(voc_word >= W) or not np.isfinite(voc_idf).all():
            raise ValueError("voc_word does not name a word at every leaf")
        v = cls.__new__(cls)
        v.k, v.L, v.centres, v.word, v.idf, v.W = k, L, voc_centre, voc_word, voc_idf, W
        cut = np.searchsorted(up, np.arange(n + 1))
        v.children = [down[i:j] for i, j in zip(cut, cut[1:])]
        return v

    def save(self, path):
        """Write the vocabulary to one .npz file: numbers only, no pickle, under exactly this name. A file already there is replaced only
        once the new one is complete."""
        part = f"{path}.part"
        with open(part, "wb") as f:
            np.savez_compressed(f, voc_shape=[self.k, self.L], **self._arrays())
        os.replace(part, path)

    @classmethod
    def load(cls, path):
        """The vocabulary that save() wrote. A file that is damaged or is no vocabulary raises ValueError with its name. Loading runs no code
        from the file."""
        with open(path, "rb") as f:
            try:
                z = np.load(f, allow_pickle=False)
                a = {s: z[s] for s in z.files}
                k, L = a.pop("voc_shape").tolist()
                return cls._of(k, L, **a)
            except Exception as e:                                       # zipfile, zlib and NumPy raise a dozen kinds for a damaged file
                raise ValueError(f"{path} is not a vocabulary, or is damaged: {e}") from e


def bow(words, idf):
    """tf-idf vector of one image from the word ids of its descriptors, L1-normalised. tf = n_iA / n_A (Gao's eq.
    10.6), weight = tf idf (eq. 10.7). # eq-bow-tfidf"""
    tf = np.bincount(words, minlength=len(idf)) / max(len(words), 1)
    v = tf * idf
    s = v.sum()
    return v / s if s > 0 else v


def l1_score(a, b):
    """DBoW2's score s = 1 - |a/|a| - b/|b||_1 / 2, in [0, 1]. # eq-bow-l1"""
    a, b = a / np.abs(a).sum(), b / np.abs(b).sum()
    return 1.0 - 0.5 * np.abs(a - b).sum()


def similarity_matrix(V):
    """All pairwise L1 scores of the L1-normalised rows of V (n, W), through the inverted index: for non-negative
    vectors of unit L1 norm, 1 - |a - b|_1 / 2 = sum_i min(a_i, b_i), so only words two images share contribute.
    # eq-bow-min"""
    kernel = _native.load("place") if V.dtype == np.float32 else None
    if kernel:
        return kernel.similarity(np.ascontiguousarray(V))
    M = sparse.csc_matrix(V)
    S = np.zeros((len(V), len(V)), np.float32)
    for w in range(M.shape[1]):
        r = M.indices[M.indptr[w]:M.indptr[w + 1]]
        if len(r):
            x = M.data[M.indptr[w]:M.indptr[w + 1]]
            S[np.ix_(r, r)] += np.minimum.outer(x, x)
    return S


# ---------------------------------------------------------------- retrieval with temporal consistency


def best_match(S, gap, higher=True):
    """For each query i the best database frame j <= i - gap and its score; j = -1 for queries with no database."""
    n = len(S)
    j = np.full(n, -1)
    s = np.full(n, -np.inf if higher else np.inf)
    for i in range(gap, n):
        row = S[i, : i - gap + 1]
        j[i] = int(np.argmax(row) if higher else np.argmin(row))
        s[i] = row[j[i]]
    return j, s


def temporal_detector(S, gap, alpha, k=3, island_gap=3, min_prev=0.01):
    """Gálvez-López and Tardós's detector on a similarity matrix of keyframes taken in order: normalised score
    eta = s(t, j) / s(t, t - 1) (# eq-bow-eta), matches with eta >= alpha grouped into islands of database frames
    at most island_gap apart and ranked by the sum of eta, and a loop accepted when the best island of k previous
    queries in a row overlaps (within island_gap) the one before it. Returns the accepted database frame per query
    (-1 if none) and the best island's frame per query before the temporal test."""
    n = len(S)
    acc, cand = np.full(n, -1), np.full(n, -1)
    prev, run = None, 0
    for t in range(max(gap, 1), n):
        ref = S[t, t - 1]
        if ref < min_prev:
            prev, run = None, 0
            continue
        eta = S[t, : t - gap + 1] / ref
        m = np.flatnonzero(eta >= alpha)
        if len(m) == 0:
            prev, run = None, 0
            continue
        cut = np.flatnonzero(np.diff(m) > island_gap) + 1
        isl = np.split(m, cut)
        best = isl[int(np.argmax([eta[g].sum() for g in isl]))]
        cand[t] = best[np.argmax(eta[best])]
        lo, hi = best[0], best[-1]
        run = run + 1 if prev is not None and lo <= prev[1] + island_gap and prev[0] <= hi + island_gap else 0
        prev = (lo, hi)
        if run >= k:
            acc[t] = cand[t]
    return acc, cand


def pr_curve(score, correct, n_pos, higher=True):
    """Precision and recall of 'accept the best match when its score passes the threshold', for every threshold.
    score, correct: one entry per query (its best match); n_pos: queries that have a true revisit. Returns thresholds,
    precision, recall, sorted from strict to loose."""
    ok = np.isfinite(score)
    s, c = score[ok], correct[ok]
    o = np.argsort(-s if higher else s, kind="stable")
    tp = np.cumsum(c[o])
    k = np.arange(1, len(o) + 1)
    return s[o], tp / k, tp / n_pos


def recall_at_full_precision(precision, recall):
    """Largest recall reached before the first false positive (0 when the strictest match is already wrong)."""
    bad = np.flatnonzero(precision < 1.0)
    return float(recall[bad[0] - 1]) if len(bad) and bad[0] > 0 else (0.0 if len(bad) else float(recall[-1]))


# ---------------------------------------------------------------- Scan Context


def scan_context(P, nr=20, ns=60, lmax=80.0, z_offset=0.0):
    """Kim and Kim's descriptor: ring i (radial bins of lmax / nr m) by sector j (ns bins of 2 pi / ns), each bin the
    largest height z + z_offset of its points, 0 for an empty bin. # eq-sc-bin"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2] + z_offset
    r = np.hypot(x, y)
    keep = r < lmax
    ring = np.minimum((r[keep] / (lmax / nr)).astype(int), nr - 1)
    sec = np.minimum(((np.arctan2(y[keep], x[keep]) % (2 * np.pi)) / (2 * np.pi / ns)).astype(int), ns - 1)
    sc = np.full(nr * ns, -np.inf)
    np.maximum.at(sc, ring * ns + sec, z[keep].astype(float))              # the type of sc: a cast inside `at` makes it 40 times slower
    sc[~np.isfinite(sc)] = 0.0
    return sc.reshape(nr, ns)


def ring_key(sc):
    """Rotation-invariant key: the share of occupied (non-zero) bins in each ring. # eq-sc-ringkey"""
    return (sc != 0).mean(1)


def _unit_columns(sc):
    n = np.linalg.norm(sc, axis=-2, keepdims=True)
    return np.where(n > 0, sc / np.where(n > 0, n, 1.0), 0.0)


def sc_distance(q, c, least=None):
    """d(q, c shifted by n) = 1 - (1/ns) sum_j cos(q_j, c_{j+n}) for every column shift n, by FFT along the sectors;
    an empty column has cosine 0 with everything. c may be (nr, ns) or a stack (m, nr, ns). Returns the distance at
    the best shift and that shift n* (c's column j + n* matches q's column j). # eq-sc-dist # eq-sc-shift
    An empty column then counts as a difference, so a sensor that sees 90 degrees is 0.73 away from itself. With least
    set, the mean runs over the columns that both have at that shift, and a shift with fewer than least of them is inf."""
    ns = q.shape[-1]
    Q, C = _unit_columns(q), _unit_columns(np.asarray(c, float))
    xc = np.fft.irfft(np.conj(np.fft.rfft(Q, axis=-1)) * np.fft.rfft(C, axis=-1), n=ns, axis=-1).sum(-2)
    if least is None:
        d = 1.0 - xc / ns
    else:
        both = np.fft.irfft(np.conj(np.fft.rfft(Q.any(-2))) * np.fft.rfft(C.any(-2)), n=ns, axis=-1).round()
        d = np.where(both >= max(least, 1), 1.0 - xc / np.maximum(both, 1.0), np.inf)
    n = np.argmin(d, axis=-1)
    return np.take_along_axis(d, np.asarray(n)[..., None], -1)[..., 0], n


def sc_distance_loop(q, c):
    """The same distance written as the paper's sums (eqs. 5 and 6), one shift at a time; for tests."""
    ns = q.shape[1]
    best, arg = np.inf, -1
    for n in range(ns):
        cs = np.roll(c, -n, axis=1)
        tot = 0.0
        for j in range(ns):
            a, b = q[:, j], cs[:, j]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            tot += 0.0 if na == 0 or nb == 0 else a @ b / (na * nb)
        if 1 - tot / ns < best:
            best, arg = 1 - tot / ns, n
    return best, arg


def sc_query(SC, keys, i, gap, n_cand=50):
    """Two-phase search for query i among frames j <= i - gap: the n_cand nearest ring keys, then the Scan Context
    distance with column shift. Returns (j, distance, shift), or (-1, inf, 0) with no database."""
    if i < gap:
        return -1, np.inf, 0
    db = np.arange(i - gap + 1)
    cand = db[np.argsort(np.linalg.norm(keys[db] - keys[i], axis=1), kind="stable")[:n_cand]]
    d, n = sc_distance(SC[i], SC[cand])
    b = int(np.argmin(d))
    return int(cand[b]), float(d[b]), int(n[b])


def shift_to_yaw(n, ns=60):
    """Yaw of the rotation about the sensor's z axis that maps candidate points into the query frame, for a column
    shift n: direction theta in the query is theta + n sectors in the candidate, so the yaw is -n sectors (wrapped to
    (-pi, pi]). tests/test_place.py checks the sign on a scan rotated by a known angle."""
    y = -2 * np.pi * n / ns
    return (y + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- geometric verification of an image pair


def verify_pair(u1, d1, u2, d2, K, rng=None, ratio=0.8, thr=1.0, max_iter=2000):
    """Geometric verification of a loop candidate from pixels (N, 2) and ORB descriptors (N, 32) of two images: the
    number of independent matches that one relative pose explains, and the number of matches. # eq-place-verify
    Ratio-test matches in which each keypoint of image 2 is used once (vo.match: the closest wins), chapter 09's
    RANSAC on E with both epipolar distances <= thr px, and of its inliers those that triangulate in front of both
    cameras. A bare inlier count fails on both points (chapter 15, V1r): a corner detected three times votes three
    times, and E does not change when a point is mirrored through the camera centre."""
    a, b = vo.match(d1, d2, None, max_dist=256, ratio=ratio)
    if len(a) < 8:
        return 0, len(a)
    c, f = K[:2, 2], np.diag(K)[:2]
    x1, x2 = (u1[a] - c) / f, (u2[b] - c) / f
    try:
        E, inl, _ = twoview.ransac_essential(x1, x2, K, thr=thr, max_iter=max_iter, rng=rng)
    except ValueError:                                           # no consensus of eight
        return 0, len(a)
    return int(twoview.relative_pose(E, x1[inl], x2[inl])[1].sum()), len(a)


# ---------------------------------------------------------------- sessions


def anchor_from_loop(Xa_i, Z_ij, Xb_j):
    """T_AB, the pose of session B's frame in session A's, from one loop between A's pose i and B's pose j:
    X_A,i Z_ij = T_AB X_B,j. # eq-place-anchor"""
    return Xa_i @ Z_ij @ np.linalg.inv(Xb_j)
