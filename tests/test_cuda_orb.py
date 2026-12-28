"""slamfoundry/_native/orb_cuda.cu, the whole of vo.orb_features on the GPU. The independent answer is OpenCV: every keypoint, response, level
and descriptor has to equal that of cv2.ORB bit for bit and in its order. Skipped where it is not built or there is no card."""
import cv2
import numpy as np
import pytest

from slamfoundry import _native, vo
from test_cuda import usable

pytestmark = pytest.mark.skipif(not usable("orb"), reason="orb_cuda is not built, or there is no card")


def texture(h, w, seed=0):
    """Blobs of all sizes, so that every level has corners."""
    rng = np.random.default_rng(seed)
    im = sum(s * cv2.GaussianBlur(rng.normal(size=(h, w)), (0, 0), s) for s in (0.8, 2.0, 5.0))
    return np.clip(128 + 60 * im, 0, 255).astype(np.uint8)


def dots(h, w, m, seed=0):
    """Single bright pixels: most responses are the same number, so the order of equals decides which are kept."""
    im = np.zeros((h, w), np.uint8)
    im.flat[np.random.default_rng(seed).choice(h * w, m, replace=False)] = 255
    return im


def same(a, b):
    return all(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))


def equals_opencv(im, n):
    """The kernel against cv2.ORB. Returns the number of keypoints."""
    kp, d = cv2.ORB_create(n, 1.2, 8, fastThreshold=7).detectAndCompute(im, None)
    ref = (np.array([k.pt for k in kp], float).reshape(-1, 2), np.zeros((0, 32), np.uint8) if d is None else d,
           np.array([k.octave for k in kp], np.int64), np.array([k.response for k in kp], np.float32))
    assert same(_native.load("orb_cuda").orb(im, n), ref)
    return len(kp)


def features(monkeypatch, *a):
    """orb_features with the card and without."""
    out = []
    for on in (True, False):
        monkeypatch.setattr(_native, "_cuda", on)
        out.append(vo.orb_features(*a))
    return out


@pytest.mark.parametrize("h, w", [(376, 1241), (375, 1242), (241, 323), (333, 97), (64, 700), (63, 63)])
def test_equals_opencv(h, w):
    counts = [equals_opencv(texture(h, w), n) for n in (1, 7, 500, 4000)]     # a level of the image may hold less than its share
    assert min(counts[2:]) > 0 or (h, w) == (63, 63)                         # where one pixel can be a keypoint


def test_equal_responses_keep_opencvs_order():
    for seed in range(4):
        for n in (10, 100, 1000):
            assert equals_opencv(dots(300, 400, 900, seed), n) > n / 2
            equals_opencv(np.kron(np.random.default_rng(seed).integers(0, 2, (30, 40), np.uint8) * 255, np.ones((8, 8), np.uint8)), n)


def test_the_products_of_the_blur_are_fused():
    """In each of these images one or two descriptors change when they are not (found by trying 60 seeds)."""
    for seed in (4, 33, 59):
        assert equals_opencv(texture(240, 320, seed), 4000) > 3000


@pytest.mark.parametrize("n, cell", [(2000, 40), (300, 40), (300, 37), (0, 40)])
def test_orb_features_does_not_change(monkeypatch, n, cell):
    for im in (texture(376, 1241, 1), texture(301, 403, 2), dots(300, 400, 900)):
        a, b = features(monkeypatch, im, n, cell)
        assert same(a, b) and len(a[0]) == n


def test_few_and_no_keypoints(monkeypatch):
    one = np.zeros((200, 300), np.uint8)
    one[100:, 150:] = 255
    for im in (one, np.zeros((200, 300), np.uint8), np.full((200, 300), 255, np.uint8), texture(62, 300), texture(40, 40)):
        a, b = features(monkeypatch, im)
        assert same(a, b) and (len(a[0]) > 0) == (im is one)


def test_a_dot_at_every_distance_from_the_edge():
    """A keypoint is at least 31 pixels inside its level."""
    for k in range(28, 36):
        im = np.zeros((130, 150), np.uint8)
        im[[k, 65, -1 - k, 65], [75, k, 75, -1 - k]] = 255
        m = equals_opencv(im, 100)
        assert m == 0 if k < 31 else m >= 4


def test_layouts_and_a_second_call():
    im, kernel = texture(240, 320), _native.load("orb_cuda")
    before, ref = im.copy(), kernel.orb(im, 500)
    kernel.orb(texture(376, 1241), 4000), kernel.orb(im[:100, :90], 50)
    twice = np.repeat(np.repeat(im, 2, 0), 2, 1)[::2, ::2]
    assert all(same(kernel.orb(x, 500), ref) for x in (im, np.asfortranarray(im), twice)) and np.array_equal(im, before)


def test_what_the_card_does_not_do_runs_on_the_cpu(monkeypatch):
    class Refuse:
        def orb(self, *a):
            raise AssertionError("the card was used")
    im = texture(120, 160)
    refuse = Refuse()
    monkeypatch.setitem(_native._loaded, "orb_cuda", refuse)
    monkeypatch.setitem(_native._equal, refuse, True)                          # as if it had been compared with OpenCV
    monkeypatch.setattr(_native, "_cuda", True)
    with pytest.raises(AssertionError, match="was used"):
        vo.orb_features(im)
    assert len(vo.orb_features(np.dstack([im] * 3), 100)[0]) == 100            # a colour image: cv2 makes it grey
    with pytest.raises(cv2.error):
        vo.orb_features(im.astype(float))
    assert len(vo.orb_features(np.zeros((70, 40000), np.uint8))[0]) == 0         # too wide for the card
    monkeypatch.setattr(_native, "_cuda", False)
    assert len(vo.orb_features(im, 100)[0]) == 100


def test_wrong_input_is_refused():
    kernel, im = _native.load("orb_cuda"), texture(100, 100)
    for bad in ((im[0], 10), (im[None], 10), (im, -1), (im, 1 << 25), (np.zeros((1, 40000), np.uint8), 10)):
        with pytest.raises(ValueError):
            kernel.orb(*bad)
    for bad in ((im.astype(np.int16), 10), (im.astype(float), 10), (im, 1.5)):
        with pytest.raises(TypeError):
            kernel.orb(*bad)
