"""Chapter 15 checks of slamfoundry.place. Known answers: hand calculations (the tf-idf example and the 3 x 4 Scan Context
example of the text), DBoW2's L1 score written directly, the paper's Scan Context sums written as loops, a brute-force
bitwise median, and a point cloud rotated by a known yaw."""
import numpy as np
import pytest
from slamfoundry import place

rng = np.random.default_rng(15)


def test_tfidf_example_by_hand():
    idf = np.log(100 / np.array([40, 20, 20, 10, 10]))
    a, b = place.bow(np.array([0, 0, 1, 3]), idf), place.bow(np.array([0, 1, 2, 4]), idf)
    assert np.allclose(a, [0.31901, 0.28017, 0, 0.40083, 0], atol=5e-5)
    assert np.allclose(b, [0.14233, 0.25, 0.25, 0, 0.35767], atol=5e-5)
    assert abs(place.l1_score(a, b) - 0.39233) < 5e-5


def test_inverted_index_equals_l1_score():
    V = rng.random((30, 50)) * (rng.random((30, 50)) < 0.2)
    V[V.sum(1) == 0, 0] = 1.0
    V /= V.sum(1, keepdims=True)
    S = place.similarity_matrix(V.astype(np.float32))
    for i in range(30):
        for j in range(30):
            assert abs(S[i, j] - place.l1_score(V[i], V[j])) < 1e-6


def test_majority_is_bitwise_median():
    D = rng.integers(0, 256, (7, 32), dtype=np.uint8)
    bits = np.unpackbits(D, axis=1)
    want = np.packbits((bits.sum(0) * 2 > 7).astype(np.uint8))
    assert np.array_equal(place._majority(D), want)


def test_words_by_walking_down_the_tree():
    """A bit count per child, from the root to a leaf, for more descriptors than transform takes at a time and a tree with leaves at two depths."""
    D = np.repeat(rng.integers(0, 256, (300, 32), dtype=np.uint8), 5, 0) ^ (rng.integers(0, 256, (1500, 32)) & rng.integers(0, 256, (1500, 32)) & 17).astype(np.uint8)
    v = place.Vocabulary(D, k=5, L=4, rng=np.random.default_rng(1))
    depth = set()
    for q, w in zip(D, v.transform(D), strict=True):
        node = steps = 0
        while len(v.children[node]):
            node = min(v.children[node], key=lambda c: np.unpackbits(q ^ v.centres[c]).sum())           # the first one wins a tie, as argmin
            steps += 1
        assert v.word[node] == w
        depth.add(steps)
    assert len(depth) > 1


def test_a_node_with_fewer_children_than_others():
    """The root has two children, one of them three. The descriptor equals the centre of the last node, which is no child of the root."""
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.L, v.word = 2, np.array([-1, -1, 0, 1, 2, 3])
    v.children = [np.array(c, int) for c in ([1, 2], [3, 4, 5], [], [], [], [])]
    v.centres = np.array([[0], [15], [240], [1], [3], [255]], np.uint8).repeat(32, 1)
    assert v.transform(np.array([[255], [240], [0], [3]], np.uint8).repeat(32, 1)).tolist() == [3, 0, 1, 2]


def test_vocabulary_words_cover_training_and_idf():
    D = rng.integers(0, 256, (3000, 32), dtype=np.uint8)
    v = place.Vocabulary(D, k=4, L=3, rng=np.random.default_rng(0))
    w = v.transform(D)
    assert w.min() >= 0 and w.max() < v.W
    n = np.bincount(w, minlength=v.W)
    assert np.allclose(v.idf, np.log(len(D) / np.maximum(n, 1)))


def test_scan_context_example_by_hand():
    q = np.array([[2, 0, 1, 0], [1, 1, 0, 0], [3, 0, 0, 2]], float)
    c = np.array([[0, 2, 0, 1], [0, 1, 1, 0], [2, 3, 0, 1]], float)
    d, n = place.sc_distance(q, c)
    assert n == 1 and abs(d - 0.0732) < 5e-5
    assert place.sc_distance_loop(q, c)[1] == 1


def test_fft_distance_equals_loops_with_empty_columns():
    for _ in range(20):
        q = rng.random((5, 12)) * (rng.random((5, 12)) < 0.6)
        c = rng.random((5, 12)) * (rng.random((5, 12)) < 0.6)
        q[:, 3] = 0
        d, n = place.sc_distance(q, c)
        dl, nl = place.sc_distance_loop(q, c)
        assert abs(d - dl) < 1e-12


def test_shift_to_yaw_on_a_rotated_cloud():
    P = np.c_[rng.uniform(-60, 60, (20000, 2)), rng.uniform(-2, 5, 20000)]
    for deg in (36, -48, 180):
        a = np.radians(deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        _, n = place.sc_distance(place.scan_context(P @ Rz.T), place.scan_context(P))
        y = place.shift_to_yaw(n)
        assert abs(np.angle(np.exp(1j * (y - a)))) < 1e-9


def test_pr_curve_and_recall_at_full_precision():
    s = np.array([0.9, 0.8, 0.7, 0.6, np.nan])
    c = np.array([True, True, False, True, False])
    th, pr, rc = place.pr_curve(s, c, n_pos=4)
    assert np.allclose(pr, [1, 1, 2 / 3, 3 / 4]) and np.allclose(rc, [0.25, 0.5, 0.5, 0.75])
    assert place.recall_at_full_precision(pr, rc) == 0.5


def test_anchor_from_loop_recovers_the_session_offset():
    from slamfoundry.lie import exp_se3
    T_AB = exp_se3(np.array([3.0, -1.0, 0.5, 0.1, -0.2, 0.3]))
    Xa = exp_se3(rng.standard_normal(6))
    Xb_true = exp_se3(rng.standard_normal(6))           # B's pose in A's frame
    Xb = np.linalg.inv(T_AB) @ Xb_true                 # the same pose in B's own frame
    Z = np.linalg.inv(Xa) @ Xb_true
    assert np.allclose(place.anchor_from_loop(Xa, Z, Xb), T_AB, atol=1e-12)


# ---------------------------------------------------------------- the image verifier

K_V = np.array([[700.0, 0, 600], [0, 700.0, 180], [0, 0, 1]])


def _pair(X2, rng):
    """Pixels of points X2 (in camera 2) in both images of a pair with a known pose, and one random descriptor each."""
    a = np.radians(8)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    X1 = X2 @ R.T + np.array([0.8, -0.1, 0.5])
    px = lambda X: (X @ K_V.T)[:, :2] / (X @ K_V.T)[:, 2:]
    return X1, px(X1), px(X2), rng.integers(0, 256, (len(X2), 32), np.uint8)


def test_verifier_counts_true_matches():
    rng = np.random.default_rng(0)
    _, u1, u2, D = _pair(rng.uniform([-8, -3, 6], [8, 3, 40], (40, 3)), rng)
    assert place.verify_pair(u1, D, u2, D, K_V, np.random.default_rng(0)) == (40, 40)


def test_verifier_counts_a_repeated_keypoint_once():
    """Nine points, each detected three times in image 1: 27 epipolar inliers, nine independent ones."""
    rng = np.random.default_rng(1)
    _, u1, u2, D = _pair(rng.uniform([-8, -3, 6], [8, 3, 40], (9, 3)), rng)
    n, m = place.verify_pair(np.repeat(u1, 3, 0), np.repeat(D, 3, 0), u2, D, K_V, np.random.default_rng(0))
    assert (n, m) == (9, 9)


def test_verifier_drops_points_behind_the_cameras():
    """25 points in front of both cameras and 15 behind both project to exact epipolar matches (E cannot tell a point
    from its mirror image through the centre); only the 25 can have been seen."""
    rng = np.random.default_rng(2)
    X2 = rng.uniform([-8, -3, 6], [8, 3, 40], (40, 3))
    X2[25:] *= -1
    X1, u1, u2, D = _pair(X2, rng)
    assert (X1[:25, 2] > 0).all() and (X1[25:, 2] < 0).all()
    assert place.verify_pair(u1, D, u2, D, K_V, np.random.default_rng(0)) == (25, 40)


@pytest.mark.parametrize("degrees", [90, 120, 180])
def test_scan_context_of_a_narrow_view_compares_what_both_see(degrees):
    P = rng.uniform(-40, 40, (30000, 3))
    P = P[np.abs(np.degrees(np.arctan2(P[:, 1], P[:, 0]))) < degrees / 2]
    a = place.scan_context(P)
    seen = {90: 16, 120: 20, 180: 30}[degrees]                  # sectors of 6 deg; the edges of 90 deg fall in the middle of one
    d, n = place.sc_distance(a, a, least=10)
    assert n == 0 and abs(d) < 1e-12
    assert place.sc_distance(a, a)[0] == pytest.approx(1 - seen / 60)             # as before: the empty share counts
    for k in (3, -7):                                          # the sensor turned by k sectors: sc_distance's shift says so
        t = np.radians(6 * k)
        Rz = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        d, n = place.sc_distance(a, np.stack([place.scan_context(P @ Rz.T), a]), least=10)
        assert n[0] == k % 60 and abs(d[0]) < 1e-12 and n[1] == 0
    assert place.sc_distance(a, a, least=seen + 1)[0] == np.inf            # fewer sectors than asked for
