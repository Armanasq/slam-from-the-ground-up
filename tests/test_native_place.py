"""slamfoundry._native.place against DBoW2's score, which is not its own, against its NumPy twin bit for bit, and on input that it has to refuse.
Skipped where it was not built."""
import numpy as np
import pytest

from slamfoundry import _native, place

kernel = _native.load("place")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.place is not built or is switched off")


def images(n, W, share, seed=0):
    rng = np.random.default_rng(seed)
    V = rng.random((n, W)) ** 3 * (rng.random((n, W)) < share)
    V[:, 0] += V.sum(1) == 0
    return (V / V.sum(1, keepdims=True)).astype(np.float32)


def test_similarity_by_the_l1_score():
    V = images(90, 60, 0.3)
    want = [[place.l1_score(a, b) for a in V.astype(float)] for b in V.astype(float)]
    assert np.abs(kernel.similarity(V) - want).max() < 1e-6


@pytest.mark.parametrize("shape", [(0, 7), (1, 7), (3, 0), (64, 200), (65, 200), (200, 3000)])
def test_similarity_equals_numpy(shape):
    V = images(*shape, 0.1) if shape[1] else np.zeros(shape, np.float32)
    V[1:2] = 0                                                       # an image without words
    wide = np.repeat(V, 2, 1)[:, ::2]
    for A in (V, wide, np.asfortranarray(V)):
        got = place.similarity_matrix(A)
        with _native.off():
            want = place.similarity_matrix(A)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape and got.tobytes() == want.tobytes()


def test_refuses():
    V = images(5, 20, 0.5)
    for bad in (V[0], np.where(V == V.max(), np.nan, V).astype(np.float32)):
        with pytest.raises(ValueError):
            kernel.similarity(bad)
    with pytest.raises(TypeError):
        kernel.similarity(V.astype(float))
    assert place.similarity_matrix(V.astype(float)).dtype == np.float32
