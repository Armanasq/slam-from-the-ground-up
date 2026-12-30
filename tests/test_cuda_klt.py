"""slamfoundry/_native/klt_cuda.cu, the image work of vio.StereoTracker on the GPU. Two answers from outside: OpenCV, whose pixels, corners, tracks and
flags have to come out bit for bit, and images warped by a known homography, where the place of every corner is a product by hand. Skipped where
the kernel is not built or there is no card."""
import cv2
import numpy as np
import pytest

from slamfoundry import _native, vio
from test_cuda import usable
from test_cuda_orb import dots, same, texture

pytestmark = pytest.mark.skipif(not usable("klt"), reason="klt_cuda is not built, or there is no card")
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
klt = _native.load("klt_cuda")


def opencv_flow(I, J, p):
    q, s, _ = cv2.calcOpticalFlowPyrLK(I, J, p[:, None], None, **LK)
    r, u, _ = cv2.calcOpticalFlowPyrLK(J, I, q, None, **LK)
    return q[:, 0], s[:, 0] == 1, r[:, 0], u[:, 0] == 1


def flow_equals_opencv(I, J, p):
    """Returns the share of points that both directions kept."""
    ref = opencv_flow(I, J, p)
    assert same(klt.flow(klt.Image(I), klt.Image(J), p), ref)
    return (ref[1] & ref[3]).mean()


def corners_equal_opencv(I, n, quality, apart, mask):
    ref = cv2.goodFeaturesToTrack(I, n, quality, apart, mask=mask)
    ref = np.zeros((0, 2), np.float32) if ref is None else ref[:, 0]
    assert same([klt.corners(klt.Image(I), n, quality, apart, mask)], [ref])
    return len(ref)


def anywhere(h, w, n, seed=0):
    """Points in and around an image, up to 40 pixels outside."""
    return np.random.default_rng(seed).uniform([-40, -40], [w + 40, h + 40], (n, 2)).astype(np.float32)


# the last ones have fewer levels, down to one, and fewer pixels than the window
@pytest.mark.parametrize("h, w", [(480, 752), (376, 1241), (101, 77), (90, 43), (44, 300), (23, 24), (12, 15), (1, 40), (1, 1)])
def test_flow_equals_opencv(h, w):
    I = texture(h + 8, w + 8, 1)
    kept = [flow_equals_opencv(I[4:-4, 4:-4].copy(), J, anywhere(h, w, 700, k)) for k, J in enumerate((I[2:-6, 5:-3].copy(), texture(h, w, 2)))]
    assert h < 300 or kept[0] > 0.5                              # of the small ones most points lie outside


def test_flow_of_points_that_are_nowhere():
    I, J = texture(120, 160, 1), texture(120, 160, 2)
    p = np.array([[np.nan, 5], [5, np.nan], [np.inf, 5], [-np.inf, 5], [1e30, 5], [5, -1e30], [3e9, 3e9], [-11, 60], [-11.001, 60], [170, 60], [169.99, 60]], np.float32)
    q, s, r, u = klt.flow(klt.Image(I), klt.Image(J), p)
    a, b, c, d = opencv_flow(I, J, p)
    assert np.array_equal(q, a, equal_nan=True) and np.array_equal(s, b) and np.array_equal(r, c, equal_nan=True) and np.array_equal(u, d) and not s[:7].any()
    assert [len(x) for x in klt.flow(klt.Image(I), klt.Image(J), p[:0])] == [0] * 4


def test_flow_on_flat_and_saturated_images():
    black, white = np.zeros((120, 160), np.uint8), np.full((120, 160), 255, np.uint8)
    board = np.kron(np.indices((15, 20)).sum(0) % 2 * 255, np.ones((8, 8))).astype(np.uint8)           # the largest slopes there are
    for I, J in ((black, white), (board, 255 - board), (board, np.roll(board, 3, 1)), (dots(120, 160, 400), board)):
        flow_equals_opencv(I, J, anywhere(120, 160, 300))


@pytest.mark.parametrize("deg, zoom, dx, dy", [(0, 1, 7, -4), (1, 1, 6.3, -4.1), (-3, 1.04, -9.7, 3.4)])
def test_a_known_homography(deg, zoom, dx, dy):
    """The distance to the true place, not to OpenCV: at most 1.02 times OpenCV's, and nothing but rounding for a shift by whole pixels."""
    h, w = 400, 600
    c, s, C = zoom * np.cos(np.radians(deg)), zoom * np.sin(np.radians(deg)), np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    H = C @ np.array([[c, -s, dx], [s, c, dy], [0, 0, 1]]) @ np.linalg.inv(C)
    I = texture(h, w, 3)
    J = cv2.warpPerspective(I, H, (w, h), flags=cv2.INTER_CUBIC)
    p = klt.corners(klt.Image(I), 300, 0.01, 10, np.full((h, w), 255, np.uint8))
    true = (np.c_[p, np.ones(len(p))] @ H.T)[:, :2]
    seen = ((true > 12) & (true < [w - 12, h - 12])).all(1)
    err, kept = [], []
    for q, a, r, b in (klt.flow(klt.Image(I), klt.Image(J), p), opencv_flow(I, J, p)):
        ok = a & b & (np.linalg.norm(r - p, axis=1) < 1) & seen
        err.append(np.percentile(np.linalg.norm(q - true, axis=1)[ok], (50, 95)))
        kept.append(ok[seen].mean())
    assert (err[0] <= 1.02 * err[1]).all() and abs(kept[0] - kept[1]) <= 0.01 and kept[0] > 0.8 and seen.sum() > 200
    assert err[0][0] < (0.01 if deg == 0 else 0.3)


@pytest.mark.parametrize("h, w", [(480, 752), (376, 1241), (101, 77), (31, 33), (9, 8), (3, 3), (2, 50), (1, 1)])
def test_corners_equal_opencv(h, w):
    mask = np.full((h, w), 255, np.uint8)
    cv2.circle(mask, (w // 3, h // 2), h // 5, 0, -1)
    for im in (texture(h, w, 4), cv2.GaussianBlur(texture(h, w, 5), (0, 0), 3)):
        found = [corners_equal_opencv(im, n, q, d, m) for n, q, d in ((150, 0.01, 25), (5, 0.3, 7), (10**6, 1e-4, 1), (400, 0.01, 0), (300, 0.05, 2.6))
                 for m in (mask, np.full((h, w), 1, np.uint8))]
        assert h < 100 or min(found) >= 5                                              # a small one has no room for five


def test_equal_responses_keep_opencvs_order():
    """The same shape many times over: every response is there many times, and the place in the image decides."""
    all_ = np.full((300, 400), 255, np.uint8)
    for im in (dots(300, 400, 900), np.kron(np.random.default_rng(1).integers(0, 2, (30, 40), np.uint8) * 255, np.ones((10, 10), np.uint8)),
               np.tile(texture(50, 50), (6, 8))):
        for n, d in ((50, 25), (1000, 5), (10**6, 1)):
            assert corners_equal_opencv(im, n, 0.01, d, all_) > 20


def test_the_sums_run_down_the_columns():
    """Strong noise under the mask leaves its rounding in the sums below it. In this image a corner more comes out when every sum is made afresh (found by
    trying 12 seeds)."""
    rng, im, mask = np.random.default_rng(1), np.full((300, 400), 100, np.uint8), np.zeros((300, 400), np.uint8)
    im[:100], im[104:], mask[104:] = rng.integers(0, 256, (100, 400)), rng.integers(100, 103, (196, 400)), 255
    assert corners_equal_opencv(im, 10**6, 0.01, 1, mask) == 5305


def test_no_corners():
    all_ = np.full((60, 80), 255, np.uint8)
    for im, mask in ((np.zeros((60, 80), np.uint8), all_), (np.full((60, 80), 200, np.uint8), all_), (texture(60, 80), np.zeros((60, 80), np.uint8))):
        assert corners_equal_opencv(im, 100, 0.01, 5, mask) == 0


def test_rectification_equals_opencv():
    h, w = 200, 310
    y, x = np.indices((h, w), np.float32)
    rng, im = np.random.default_rng(0), texture(240, 320)
    wild = rng.choice(np.float32([np.nan, np.inf, -np.inf, 1e30, -1e30, 32767.99, 32768, -32769, 1e6, -1, -0.5, -0.02, 0, 319, 319.5, 320, 5]), (2, h, w))
    for u, v in ((x, y), (x * 1.1 - 9.3, y * 1.2 + 0.01 * x - 3), (x + 1 / 64, y + 3 / 64), rng.uniform(-60, 380, (2, h, w)).astype(np.float32), wild):
        assert same([klt.Image(im, klt.Maps(u, v)).numpy()], [cv2.remap(im, u, v, cv2.INTER_LINEAR)])


def test_layouts_and_images_that_come_and_go():
    im, J, p = texture(240, 320), texture(240, 320, 1), anywhere(240, 320, 100)
    before, ref = im.copy(), klt.flow(klt.Image(im), klt.Image(J), p)
    twice = np.repeat(np.repeat(im, 2, 0), 2, 1)[::2, ::2]
    for x in (im, np.asfortranarray(im), twice):
        a = klt.Image(x)
        others = [klt.Image(texture(100 + 10 * k, 150)) for k in range(12)]                     # more than are kept for later
        assert a.shape == (240, 320) and same([a.numpy()], [im]) and same(klt.flow(a, klt.Image(J), np.asfortranarray(p)), ref)
        del others
    assert np.array_equal(im, before)


def test_wrong_input_is_refused():
    im, p = texture(100, 120), np.zeros((3, 2), np.float32)
    a, x, all_ = klt.Image(im), np.zeros((4, 5), np.float32), np.full((100, 120), 1, np.uint8)
    for f, bad in ((klt.Image, (im[0],)), (klt.Image, (im[None],)), (klt.Image, (im[:0],)), (klt.Image, (np.zeros((1, 40000), np.uint8),)), (klt.Maps, (x, x[:3])),
                   (klt.Maps, (x[0], x[0])), (klt.Maps, (x[:0], x[:0])), (klt.flow, (a, klt.Image(im[:50]), p)), (klt.flow, (a, a, p[:, :1])), (klt.flow, (a, a, p[0])),
                   (klt.corners, (a, 0, 0.01, 5, all_)), (klt.corners, (a, 5, 0.0, 5, all_)), (klt.corners, (a, 5, np.nan, 5, all_)), (klt.corners, (a, 5, 0.01, -1, all_)),
                   (klt.corners, (a, 5, 0.01, np.inf, all_)), (klt.corners, (a, 5, 0.01, 5, all_[1:]))):
        with pytest.raises(ValueError):
            f(*bad)
    for f, bad in ((klt.Image, (im.astype(np.int16),)), (klt.Image, (im.astype(float),)), (klt.Maps, (x.astype(float), x)), (klt.flow, (a, a, p.astype(float))),
                   (klt.flow, (a, im, p)), (klt.flow, (a, None, p)), (klt.corners, (a, 5, 0.01, 5, all_.astype(int)))):
        with pytest.raises(TypeError):
            f(*bad)


# ---------------------------------------------------------------- vio with and without the card

def frames(n=9):
    """Rectified pairs of a texture that drifts, turns and has a stereo match 8.3 pixels to the left."""
    scene, out = texture(500, 700, 6), []
    for k in range(n):
        A = cv2.getRotationMatrix2D((350, 250), 0.7 * k, 1 + 0.004 * k) + [[0, 0, 2.3 * k - 60], [0, 0, 1.6 * k - 50]]
        out.append((0.05 * k, *(cv2.warpAffine(scene, A - [[0, 0, d], [0, 0, 0]], (560, 380)) for d in (0, 8.3))))
    return out


class Counted:
    """The kernel, with a list of the calls that it got."""
    def __init__(self):
        self.calls, self.Image, self.Maps = [], klt.Image, klt.Maps

    def flow(self, *a):
        self.calls.append("flow")
        return klt.flow(*a)

    def corners(self, *a):
        self.calls.append("corners")
        return klt.corners(*a)


@pytest.fixture
def card(monkeypatch):
    """card(True) and card(False) switch the CUDA kernels on and off and return the calls so far."""
    kernel = Counted()
    monkeypatch.setitem(_native._loaded, "klt_cuda", kernel)

    def switch(on):
        monkeypatch.setattr(_native, "_cuda", on)
        return kernel.calls
    return switch


def tracks_equal(a, b):
    return len(a) == len(b) > 0 and all(t == u and same((i, z), (j, y)) for (t, i, z), (u, j, y) in zip(a, b))


@pytest.mark.parametrize("kw", [{}, dict(n_max=400, min_dist=9, every=1, fb_thr=0.3), dict(n_max=40, min_dist=0, every=3)])
def test_the_tracks_do_not_change(card, kw):
    calls = card(False)
    ref = vio.klt_tracks(frames(), 0.0, **kw)
    assert not calls and np.isfinite(ref[-1][2]).mean() > 0.8
    card(True)
    assert tracks_equal(vio.klt_tracks(frames(), 0.0, **kw), ref) and {"flow", "corners"} == set(calls)


def test_what_the_card_does_not_do_runs_on_the_processor(card):
    calls, out = card(False), []
    for on in (False, True):
        card(on)
        small = vio.StereoTracker(0.0)
        small.lk = {**small.lk, "winSize": (15, 15)}
        out.append(([small.step(*f) for f in frames()][::2], vio.klt_tracks(frames(), 0.0, equal_exposure=False)))
    assert not calls and all(tracks_equal(a, b) for a, b in zip(*out))


def test_a_pair_that_differs_in_brightness_is_matched_on_the_processor(card):
    fs = [(t, np.uint8(0.7 * L) if k == 3 else L, np.uint8(0.5 * R) if k in (0, 4) else R) for k, (t, L, R) in enumerate(frames())]
    calls = card(False)
    ref = vio.klt_tracks(fs, 0.0, equal_exposure=None)
    assert not calls and min(np.isfinite(z[:, 2]).mean() for *_, z in ref) > 0.7
    card(True)
    assert tracks_equal(vio.klt_tracks(fs, 0.0, equal_exposure=None), ref) and {"flow", "corners"} == set(calls)


def test_the_card_can_be_switched_in_the_middle(card):
    card(False)
    ref, tracker, got = vio.klt_tracks(frames(), 0.0), vio.StereoTracker(0.0), []
    for k, f in enumerate(frames()):
        card(k % 4 in (1, 2))
        got.append(tracker.step(*f))
    assert tracks_equal([k for k in got if k], ref)


def test_stereo_inertial_does_not_change(card):
    import test_stereo_inertial as si
    flight, out = si.fly(1.3, 2.5), []
    for on in (False, True):
        calls = card(on)
        out.append(si.feed(vio.StereoInertial(si.CAMS), *flight))
    states = [np.array([np.r_[x.p, x.R.ravel(), x.v, x.bg, x.ba] for x in o if x]) for o in out]
    assert len(states[0]) > 10 and same(*([s] for s in states)) and len(calls) > 50
