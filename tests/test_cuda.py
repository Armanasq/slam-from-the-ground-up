"""The CUDA kernels against the CPU code. Skipped where they are not built or there is no card."""
import numpy as np
import pytest

from slamfoundry import _native, features


def usable(name):
    """Whether CUDA kernel `name` is built and a card answers."""
    probe = _native.load("features_cuda")
    if probe is None or _native.load(f"{name}_cuda") is None:
        return False
    try:
        probe.nearest(np.zeros((1, 32), np.uint8), np.zeros((2, 32), np.uint8))
    except RuntimeError:
        return False
    return True


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(_native, "_cuda", True)
    monkeypatch.setattr(features, "_CUDA_MIN", (0, 0))        # or small inputs would be left to the processor


needs = lambda name: pytest.mark.skipif(not usable(name), reason=f"{name}_cuda is not built, or there is no card")


@needs("features")
def test_nearest_by_hand(cuda):
    bits = lambda *n: np.packbits(np.arange(256) < np.array(n)[:, None], axis=1)      # that many bits set
    idx, dist = features.nearest(bits(0, 256), bits(9, 3, 200, 3))
    assert idx.tolist() == [[1, 3], [2, 0]] and dist.tolist() == [[3, 3], [56, 247]]


@needs("features")
@pytest.mark.parametrize("n, m", [(1, 2), (0, 5), (5, 1), (127, 300), (128, 64), (129, 1000), (700, 700)])
def test_nearest_equals_the_cpu(cuda, n, m):
    rng = np.random.default_rng(n + m)
    a, b = (rng.integers(0, 2, (k, 32), np.uint8) for k in (n, m))                    # few bits, so many ties
    for x, y in ((a, b), (np.asfortranarray(a), b[:, ::-1][:, ::-1])):
        for k in (1, 2, 3):
            got, ref = features.nearest(x, y, k), features.knn(features.hamming(a, b), k)
            assert all(np.array_equal(p, q) and p.dtype == q.dtype for p, q in zip(got, ref))


@needs("features")
def test_small_matching_stays_on_the_processor(monkeypatch):
    real, calls = _native.load("features_cuda"), []
    spy = type("Spy", (), {"nearest": staticmethod(lambda a, b: calls.append((len(a), len(b))) or real.nearest(a, b))})
    monkeypatch.setattr(_native, "cuda", lambda name: spy)
    d = np.zeros((200, 32), np.uint8)
    for n, m in ((127, 200), (128, 127), (128, 128), (200, 100)):
        features.nearest(d[:n], d[:m])
    assert calls == [(128, 128), (200, 100)]


@needs("features")
def test_nearest_refuses_wrong_input():
    k, d = _native.load("features_cuda"), np.zeros((4, 32), np.uint8)
    for bad in ((d[0], d), (d[:, :8], d), (d, d[:1])):
        with pytest.raises(ValueError):
            k.nearest(*bad)
    with pytest.raises(TypeError):
        k.nearest(d.astype(int), d)


def test_off_unless_asked_for(monkeypatch):
    monkeypatch.setattr(_native, "_cuda", False)
    assert _native.cuda("features") is None
