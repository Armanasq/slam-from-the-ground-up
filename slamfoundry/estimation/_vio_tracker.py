"""The KLT stereo front end of slamfoundry.vio for rectified images: StereoTracker, klt_tracks and match_exposure.
A part of slamfoundry.vio."""
import warnings
import numpy as np
from .. import _native

# ---------------------------------------------------------------- KLT stereo front end (real images)

def _lk():
    import cv2
    return dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _on_card(kernel, image):
    """image where StereoTracker works: on the card if there is a kernel, else as an array."""
    if kernel is None:
        return image if image is None or isinstance(image, np.ndarray) else image.numpy()
    return image if image is None or isinstance(image, kernel.Image) else kernel.Image(image)


def _lk_both_ways(I, J, pts, fb_thr, lk):
    """Lucas-Kanade from I to J and back at pts (n, 1, 2): the points in J, and which of them return within fb_thr pixels. Images on the card
    (_on_card) are matched there, with the settings of _lk()."""
    if isinstance(I, np.ndarray):
        import cv2
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(I, J, pts, None, **lk)
        p0, s0, _ = cv2.calcOpticalFlowPyrLK(J, I, p1, None, **lk)
    else:
        p1, s1, p0, s0 = (x[:, None] for x in _native.cuda("klt").flow(I, J, pts[:, 0]))
    return p1, (s1[:, 0] == 1) & (s0[:, 0] == 1) & (np.linalg.norm((p0 - pts)[:, 0], axis=1) < fb_thr)


DIFFERS = 0.05                                                        # of the brightness, from which a pair is corrected


def _differ(I, J):
    """Whether the mean or the spread of two images differs by more than DIFFERS. Up to there the correction finds no more matches (77 against 78 % of the
    corners, on 1300 stereo pairs of five EuRoC flights); above it the matches of the images as they are fail, on V2_03 as on the other five."""
    import cv2
    a, b = (np.maximum(np.ravel(cv2.meanStdDev(x)), 1e-3) for x in (I, J))
    return bool(np.abs(np.log(a / b)).max() > DIFFERS)


def match_exposure(I, J, pts, fb_thr=1.0, lk=None):
    """Image J (uint8) brought to the brightness of I, for a second camera or a later frame with another exposure. Lucas-Kanade assumes equal
    brightness: an image 2 % darker already moves a quarter of the matches by more than 0.1 px, one half as bright loses nearly all.
    The mean and spread of the whole images give a first correction and first matches at pts (n, 1, 2); the patches around these, which
    show the same scene points, give the gain and offset that are used. One gain for the image: vignetting is not covered."""
    import cv2
    lk = lk or _lk()
    f, g = I.astype(np.float32), J.astype(np.float32)
    to_uint8 = lambda x: np.clip(x + 0.5, 0, 255).astype(np.uint8)
    first = to_uint8((g - g.mean()) * (f.std() / max(g.std(), 1e-3)) + f.mean())
    if len(pts) == 0:
        return first
    q, ok = _lk_both_ways(I, first, pts, fb_thr, lk)
    if ok.sum() < 8:
        return first

    def mean(A, p):                          # over the patch around each matched corner
        A = cv2.blur(A, lk["winSize"])
        return cv2.remap(A, p[ok, 0][None], None, cv2.INTER_LINEAR)[0]
    mf, mg = mean(f, pts), mean(g, q)
    vf, vg = mean(f * f, pts) - mf**2, mean(g * g, q) - mg**2
    gain = np.median(np.sqrt(np.maximum(vf, 1e-3) / np.maximum(vg, 1e-3)))
    return to_uint8(g * gain + np.median(mf - gain * mg))


class StereoTracker:
    """The tracker of klt_tracks, one image pair at a time; klt_tracks says what it does and what the settings mean."""

    def __init__(self, row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, equal_exposure=True):
        self.row_offset, self.n_max, self.min_dist, self.every, self.fb_thr = row_offset, n_max, min_dist, every, fb_thr
        self.equal_exposure = equal_exposure
        self.lk = _lk()
        self.n = 0                                                    # images seen
        self.prev, self.pts, self.ids, self.next_id = None, np.zeros((0, 1, 2), np.float32), np.zeros(0, int), 0
        self.kf_pts, self.kf_ids = None, None
        self._right = None          # of the last keyframe, for _on_rows: u_R and v_R - v_L of every track, u_R NaN where the match failed otherwise

    def _on_rows(self, matched):
        """The u_R that the row test leaves of a keyframe's matches (self._right): NaN where the row differs from row_offset by 1.5 px or more."""
        u_R, dv = matched
        return np.where(np.abs(dv - self.row_offset) < 1.5, u_R, np.nan)

    @property
    def at_keyframe(self):
        """Whether the next image will be a keyframe, the only ones whose right image is used."""
        return self.n % self.every == 0

    def card(self):
        """The CUDA kernel if it was asked for and does this tracker's work: not another Lucas-Kanade, nor
        equal_exposure=False, since match_exposure needs arrays. With None the pairs that differ are matched on the processor."""
        return _native.cuda("klt") if self.equal_exposure in (True, None) and self.lk == _lk() else None

    def _match(self, I, J, pts):
        if not self.equal_exposure:
            a, b = _on_card(None, I), _on_card(None, J)
            if self.equal_exposure is not None or _differ(a, b):
                I, J = a, match_exposure(a, b, pts, self.fb_thr, self.lk)
        return _lk_both_ways(I, J, pts, self.fb_thr, self.lk)

    def step(self, t, L, Rr):
        """The next rectified pair (uint8), taken at t. Returns the keyframe (t, ids, z (m, 3)), or None between keyframes, where Rr may be None. L is
        kept until the next call and must not be written to."""
        import cv2
        card, key, pts, ids = self.card(), self.at_keyframe, self.pts, self.ids
        self.prev, L, Rr = _on_card(card, self.prev), _on_card(card, L), _on_card(card, Rr if key else None)
        if self.prev is not None and len(pts):
            p1, ok = self._match(self.prev, L, pts)
            ok &= (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < L.shape[1]) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < L.shape[0])
            pts, ids = p1[ok], ids[ok]
        self.prev, self.pts, self.ids, self.n = L, pts, ids, self.n + 1
        if not key:
            return None
        if self.kf_pts is not None and len(pts) >= 8:                # outliers against the last keyframe
            common, a, b_ = np.intersect1d(self.kf_ids, ids, return_indices=True)
            if len(common) >= 8:
                _, m = cv2.findFundamentalMat(self.kf_pts[a, 0], pts[b_, 0], cv2.FM_RANSAC, 1.0, 0.99)
                if m is not None:
                    bad = common[m[:, 0] == 0]
                    keep = ~np.isin(ids, bad)
                    pts, ids = pts[keep], ids[keep]
        if len(pts) < self.n_max:
            mask = np.full(L.shape, 255, np.uint8)
            for x, y in pts[:, 0]:
                cv2.circle(mask, (int(x), int(y)), self.min_dist, 0, -1)
            if card:
                new = card.corners(L, self.n_max - len(pts), 0.01, self.min_dist, mask)[:, None]
            else:
                new = cv2.goodFeaturesToTrack(L, self.n_max - len(pts), 0.01, self.min_dist, mask=mask)
            if new is not None:
                pts = np.concatenate([pts, new.astype(np.float32)])
                ids = np.r_[ids, np.arange(self.next_id, self.next_id + len(new))]
                self.next_id += len(new)
        z = np.full((len(pts), 3), np.nan)
        z[:, :2] = pts[:, 0]
        if len(pts):
            pr, ok = self._match(L, Rr, pts)
            d = pts[:, 0, 0] - pr[:, 0, 0]
            ok &= (d > 0.3) & (d < 150)
            self._right = np.where(ok, pr[:, 0, 0], np.nan).astype(float), pr[:, 0, 1] - pts[:, 0, 1]
            z[:, 2] = self._on_rows(self._right)
        self.pts, self.ids, self.kf_pts, self.kf_ids = pts, ids, pts.copy(), ids.copy()
        return t, ids.copy(), z


def _check_stereo(tracks, stacklevel):
    share = np.isfinite(np.concatenate([z[:, 2] for _, _, z in tracks])).mean() if any(len(z) for _, _, z in tracks) else 1.0
    if share < 0.3:
        warnings.warn(f"only {share:.0%} of the tracks have a stereo match: is row_offset right (vo.stereo_row_offset measures it), and "
                      "is the left image given first, are both exposed alike (equal_exposure)?", RuntimeWarning, stacklevel=stacklevel + 1)


def klt_tracks(frames, row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, log=None, equal_exposure=True):
    """Feature tracks over rectified stereo frames [(t, left, right)] (uint8): Shi-Tomasi corners kept min_dist
    apart, tracked frame to frame with pyramidal Lucas-Kanade and a forward-backward check, a fundamental-matrix
    RANSAC between keyframes, and a stereo match by Lucas-Kanade from left to right whose row differs from
    row_offset (vo.stereo_row_offset measures it) by less than 1.5 px. Every `every`-th frame is a keyframe. Returns [(t, ids, z (m, 3))], u_R NaN
    where the stereo match failed. equal_exposure=False corrects the brightness before every match, in time and from left to right
    (match_exposure): use it when the cameras set their exposure separately or change it quickly. equal_exposure=None corrects only a pair whose mean or
    spread differs by more than 5 %, as StereoInertial does. StereoTracker does the same one pair at a time."""
    tracker, out = StereoTracker(row_offset, n_max, min_dist, every, fb_thr, equal_exposure), []
    for frame in frames:
        kf = tracker.step(*frame)
        if kf is None:
            continue
        out.append(kf)
        if log and len(out) % 200 == 0:
            log(f"front end: keyframe {len(out)}, {len(kf[1])} tracks, {np.isfinite(kf[2][:, 2]).sum()} stereo")
    _check_stereo(out, 2)
    return out
