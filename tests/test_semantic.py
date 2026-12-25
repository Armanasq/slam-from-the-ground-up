"""slamfoundry.semantic against answers that do not come from its own code: hand calculations, brute-force Bayes by
enumeration, collections.Counter, scikit-learn's confusion matrix, scipy.ndimage.label and OpenCV's projectPoints."""
from collections import Counter
import numpy as np
import pytest
from slamfoundry import maps, semantic as se


def test_logprob_fusion_by_hand():
    # two views of one voxel: (0.6, 0.4) and (0.3, 0.7); the product is (0.18, 0.28), so class 1 wins
    L = se.fuse_logprob(np.array([0, 0]), np.log([[0.6, 0.4], [0.3, 0.7]]), 1)
    assert L.argmax(1)[0] == 1
    assert np.allclose(np.exp(L[0]), [0.18, 0.28])


def test_logprob_fusion_is_normalised_product():
    rng = np.random.default_rng(0)
    vox = rng.integers(0, 20, 300)
    p = rng.dirichlet(np.ones(5), 300)
    L = se.fuse_logprob(vox, np.log(p), 20)
    for v in range(20):
        prod = np.prod(p[vox == v], axis=0)           # SemanticFusion eq. 1 without the normaliser
        assert np.allclose(L[v], np.log(prod))


def test_counts_are_majority_vote():
    rng = np.random.default_rng(1)
    vox, lab = rng.integers(0, 50, 2000), rng.integers(0, 5, 2000)
    cnt = se.fuse_counts(vox, lab, 50)
    for v in range(50):
        c = Counter(lab[vox == v])
        top = max(c.values())
        assert cnt[v].argmax() == min(k for k, n in c.items() if n == top)


def test_symmetric_posterior_by_enumeration():
    # explicit confusion matrix p(y | m) = a on the diagonal, (1 - a) / (K - 1) elsewhere, flat prior
    a, k = 0.7, 4
    Cm = np.full((k, k), (1 - a) / (k - 1)) + np.eye(k) * (a - (1 - a) / (k - 1))
    ys = [2, 2, 0, 3, 2]
    post = np.prod([Cm[:, y] for y in ys], axis=0)
    post /= post.sum()
    cnt = np.bincount(ys, minlength=k)[None]
    assert np.allclose(se.symmetric_posterior(cnt, a)[0], post)


def test_confusion_matches_sklearn():
    from sklearn.metrics import confusion_matrix
    rng = np.random.default_rng(2)
    t, p = rng.integers(-1, 5, 1000), rng.integers(0, 5, 1000)
    ok = t >= 0
    assert (se.confusion(t, p) == confusion_matrix(t[ok], p[ok], labels=range(5))).all()


def test_view_rank_brute_force():
    rng = np.random.default_rng(3)
    vox, frame = rng.integers(0, 30, 500), rng.integers(0, 12, 500)
    r = se.view_rank(vox, frame)
    for i in range(500):
        frames = sorted(set(frame[vox == vox[i]]))
        assert r[i] == frames.index(frame[i])


def test_components_match_ndimage():
    from scipy import ndimage
    rng = np.random.default_rng(4)
    grid = rng.random((15, 12, 9)) < 0.12
    ijk = np.argwhere(grid) - [7, 6, 4]
    lab = se.components(maps.pack(ijk))
    ref, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    ref = ref[grid]
    assert len(np.unique(lab)) == n
    assert len(np.unique(np.stack([lab, ref], 1), axis=0)) == n


def test_project_matches_opencv():
    import cv2
    rng = np.random.default_rng(5)
    P = np.array([[718.856, 0, 607.1928, 45.38225], [0, 718.856, 185.2157, -0.1130887], [0, 0, 1, 0.003779761]])
    T = maps.sensor_poses(np.eye(4)[None], np.eye(4))[0]
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]          # Velodyne x forward to camera z forward
    X = np.c_[rng.uniform(5, 40, 400), rng.uniform(-10, 10, 400), rng.uniform(-2, 2, 400)]
    uv, idx = se.project(P, T, X, 1241, 376)
    Kc = P[:, :3]
    t = np.linalg.solve(Kc, P[:, 3])
    ref, _ = cv2.projectPoints(X @ T[:3, :3].T + t, np.zeros(3), np.zeros(3), Kc, None)
    assert (uv == np.floor(ref[idx, 0])).all()
    assert len(idx) > 100


def test_read_labels_bits_and_size(tmp_path):
    raw = np.array([(7 << 16) | 10, (0 << 16) | 40, (65535 << 16) | 252], np.uint32)
    f = tmp_path / "x.label"
    raw.tofile(f)
    sem, inst = se.read_labels(f, 3)
    assert sem.tolist() == [10, 40, 252] and inst.tolist() == [7, 0, 65535]
    with pytest.raises(ValueError):
        se.read_labels(f, 4)


def test_class_maps():
    assert se.VOC_TO_COURSE[se.VOC.index("car")] == 1 and se.VOC_TO_COURSE[se.VOC.index("pottedplant")] == 0
    assert se.SK_TO_COURSE[31] == 3 and se.SK_TO_COURSE[0] == -1 and se.SK_TO_COURSE[40] == 0
