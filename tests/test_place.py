"""Chapter 15 checks of slamkit.place. Known answers: hand calculations (the tf-idf example and the 3 x 4 Scan Context
example of the text), DBoW2's L1 score written directly, the paper's Scan Context sums written as loops, a brute-force
bitwise median, and a point cloud rotated by a known yaw."""
import numpy as np
from slamkit import place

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
    from slamkit.lie import exp_se3
    T_AB = exp_se3(np.array([3.0, -1.0, 0.5, 0.1, -0.2, 0.3]))
    Xa = exp_se3(rng.standard_normal(6))
    Xb_true = exp_se3(rng.standard_normal(6))           # B's pose in A's frame
    Xb = np.linalg.inv(T_AB) @ Xb_true                 # the same pose in B's own frame
    Z = np.linalg.inv(Xa) @ Xb_true
    assert np.allclose(place.anchor_from_loop(Xa, Z, Xb), T_AB, atol=1e-12)
