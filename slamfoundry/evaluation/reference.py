"""Is a reference trajectory fit to judge others? Its clock, its frame and the length of its steps, checked against a second sensor.

A score against a reference is taken as the error of the system. Part of it can be the reference's own: a clock that runs
late, poses of another sensor's frame, a stretch where it is simply wrong. EuRoC's Vicon stamps are 11 ms late on V1_01 and
0.21 s early on V2_01 (chapter 21), and KITTI 00's poses are a fifth too long over the first frames (docs/known-issues.md).

    against_gyro(t_ref, R_ref, t_imu, gyro)          clock, rotation, and the ratio of the turn angles
    against_poses(t_ref, T_ref, t, T)                clock, rotation, and stretches with wrong step lengths

Both return a Report: print it, or read `faults` (what is wrong) and `unknown` (what these data cannot tell). The method is
one regression. Over a window of time, the rotation of the reference and that of the sensor differ only by the fixed rotation
between the two frames, the clock offset, and for a gyroscope its bias and scale. A window's difference is linear in small
errors of these, so all come from one robust least-squares fit, each with a sigma. A window is 0.2 s long or two poses of the
reference. Against poses a second fit takes windows of 1 s, shorter where fewer than 20 would fit one after the other, and is
reported where it gives the clock less than half the sigma of the first. How much the turn rate changes within 0.2 s is little
more than the noise of a rotation read at 10 Hz, so with an error of its own in each pose the long windows pin the clock two to
five times better. The error of an odometry that walks grows with the window, and there they gain nothing. sigma is taken from the scatter of the
windows and not from a stated noise (the sandwich estimate), and `shows` is the smallest error that would have been
noticed four times in five. The rotation's sigma holds 0.1 deg more, UNSEEN: between pieces of one EuRoC flight the frame moves by that much, which the scatter within a piece cannot show.

What it cannot do. It finds a difference between two sensors and cannot say which of them is wrong; a third one can. A gyroscope says nothing
about positions, and neither check sees a drift that builds up slowly, for that is what the second sensor does as well.
Without turns there is no clock and no rotation to find, and about an axis that was the only one turned around the rotation
is open. If the reference was made with the second sensor, as EuRoC's state_groundtruth was with the IMU, the
check says less than its sigma claims.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.stats import chi2, norm

LEVEL = 0.01 / 4                     # false alarms of one check; four are made
SURE = norm.isf(LEVEL / 2)           # sigmas from which one of them is reported
BLIND = 0.05, np.radians(5)          # where shows is larger, in s and rad, the check counts as not made
LEAST = 0.002, np.radians(1), 0.01   # smaller faults (s, rad, ratio) are not reported: LiDAR odometry and KITTI's calibration differ by
                                     # up to 0.5 deg, and the scale of a small gyroscope is not known to better than a percent

LONG = 1.0                           # s, the longer window against poses: a turn rate changes over about a second
UNSEEN = np.radians(0.1)             # sigma of a frame from one stretch of a recording to another, from pieces of 20 s of four EuRoC flights


@dataclass
class Report:
    """clock: stamps of the reference minus stamps of the sensor for the same moment, s, in the middle of what both cover; at(t) gives it for any
    stamp t of the sensor. drift: how much it grows per second, because two clocks never run at the same speed. rotation: R_sensor_ref, vectors of the
    reference's body frame into the sensor's. off: the rotation vector from the stated rotation to that one, in the sensor's axes, rad. ratio:
    turn angles of the reference over those of the gyroscope, or its step lengths over those of the other trajectory. The
    _sigma of each has the same unit. stretches: (from, to, length in the reference, length by the sensor), s of the sensor's clock and m."""
    clock: float = np.nan
    clock_sigma: float = np.inf
    drift: float = np.nan
    drift_sigma: float = np.inf
    middle: float = np.nan
    covers: float = 0.0
    rotation: np.ndarray = None
    off: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    off_sigma: np.ndarray = field(default_factory=lambda: np.full(3, np.inf))
    ratio: float = np.nan
    ratio_sigma: float = np.inf
    stretches: list = field(default_factory=list)
    windows: int = 0
    faults: list = field(default_factory=list)
    unknown: list = field(default_factory=list)

    def at(self, t):
        """The clock at stamps t of the sensor."""
        return self.clock + self.drift * (np.asarray(t) - self.middle)

    @property
    def shows(self):
        """The smallest clock error (s), rotation error (rad, about the worst axis) and error of the ratio that these data show."""
        return tuple(max(SURE * s, least) + norm.isf(0.2) * s for s, least in zip((self.clock_sigma, np.max(self.off_sigma), self.ratio_sigma), LEAST))

    def __str__(self):
        c, r, q = self.shows
        lines = [f"clock     {1e3 * self.clock:+.1f} ms +- {1e3 * self.clock_sigma:.1f}, errors above {1e3 * c:.1f} ms would show",
                 f"drift     {1e6 * self.drift:+.0f} us per second +- {1e6 * self.drift_sigma:.0f}",
                 f"rotation  {np.degrees(np.linalg.norm(self.off)):.2f} deg from the stated one, errors above {np.degrees(r):.1f} deg would show",
                 f"ratio     {self.ratio:.4f} +- {self.ratio_sigma:.4f}"] if self.windows else []
        lines += [f"FAULT     {f}" for f in self.faults] + [f"UNKNOWN   {u}" for u in self.unknown]
        return "\n".join(lines + ([] if self.faults or self.unknown else ["no fault found that these data would show"]))


def against_gyro(t_ref, R_ref, t_imu, gyro, R_imu_ref=np.eye(3), clock=0.0, span=2.0):
    """The reference's orientations R_ref (n, 3, 3), body to world, at t_ref (s) against a gyroscope (m, 3), rad/s, at t_imu (s).
    R_imu_ref and clock are what you believe: the rotation from the reference's body frame into the IMU's, and how late the
    reference's stamps are. The offset is searched within span seconds of 0. Both stamps count from one origin."""
    t_ref, S, t_imu, gyro = _checked(t_ref, R_ref, t_imu, gyro)
    W = _window(t_ref)
    tau, a, _, cuts, rep = _start(t_ref, S, t_imu, lambda t: np.stack([np.interp(t, t_imu, g, 0, 0) for g in gyro.T], -1), W, W, span)
    if rep:
        return rep
    n = max(4, round(W / np.median(np.diff(t_imu))))
    at = lambda t: np.stack([np.interp(t, t_imu, g) for g in gyro.T], -1)
    D, bias, turn = Rot.identity(len(a)), np.zeros((len(a), 3, 3)), np.zeros((len(a), 3, 1))
    for k in range(n):                                          # midpoint rule, and what a bias and a scale would add
        w = at(a + W * (k + 0.5) / n) * (W / n)
        E = Rot.from_rotvec(w)
        M = np.swapaxes(E.as_matrix(), 1, 2)
        D, bias, turn = D * E, M @ bias + np.eye(3) * (W / n), M @ turn + w[..., None]
    # windows of W only: a gyroscope's noise is summed over a window and grows with it, and so does the error of taking a bias out to first order.
    # What two windows share of it reaches far, past a window's length
    rep, X, C = _fit(S, D, a, W, tau, at(a), at(a + W), [bias, -turn], cuts, W / 4, 4 * cuts, len(a) / (4 * cuts))
    if rep.unknown:
        return rep
    _judge(rep, X, C, R_imu_ref, clock)
    rep.ratio = 1 + rep.ratio
    if abs(rep.ratio - 1) > max(SURE * rep.ratio_sigma, LEAST[2]):
        rep.faults.append(f"the reference turns {rep.ratio:.3f} times as far as the gyroscope says")
    return rep


def against_poses(t_ref, T_ref, t, T, R_sensor_ref=np.eye(3), clock=0.0, span=2.0):
    """The reference's poses T_ref (n, 4, 4) at t_ref (s) against another trajectory T (m, 4, 4) at t (s), from a sensor that
    the reference was not made with: LiDAR odometry, visual odometry. World frames may differ. R_sensor_ref and clock are what you
    believe, as in against_gyro. The distance between the two sensors is fitted, not needed. A trajectory of unknown scale can be given: ratio is then its scale."""
    T_ref, T = np.asarray(T_ref, float), np.asarray(T, float)
    t_ref, S, t, _ = _checked(t_ref, T_ref[:, :3, :3], t, T)
    O = Slerp(t, Rot.from_matrix(T[:, :3, :3]))
    W = max(_window(t_ref), _window(t))
    h = W / 4
    rate = lambda q: (O(np.clip(q - h, t[0], t[-1])).inv() * O(np.clip(q + h, t[0], t[-1]))).as_rotvec() / (2 * h)
    best = None
    for longest in (W, LONG):
        tau, a, L, cuts, rep = _start(t_ref, S, t, lambda q: rate(q) * ((q > t[0] + h) & (q < t[-1] - h))[:, None], W, longest, span)
        if rep:
            return rep
        # The noise of a window of poses is that of its two ends, however long it is, unless the error walks: only windows one window apart
        # share it, and they still count half; len(a) / cuts windows are independent
        fit = _fit(S, O(a).inv() * O(a + L), a, L, tau, rate(a), rate(a + L), [], cuts, h, 2 * cuts, len(a) / cuts, beside=longest != W)
        if best is None or best[0].unknown or not fit[0].unknown and fit[0].clock_sigma < best[0].clock_sigma / 2:
            best = fit
    rep, X, C = best
    if rep.unknown:
        return rep
    X, C, wrong = _steps(rep, X, C, t_ref, T_ref[:, :3, 3], S, t, T[:, :3, 3], O, W)
    _judge(rep, X, C, R_sensor_ref, clock)
    rep.faults += wrong
    return rep


def _checked(t_ref, R_ref, t, x):
    t_ref, t, x = (np.asarray(q, float) for q in (t_ref, t, x))
    for name, q, n in (("t_ref", t_ref, len(R_ref)), ("the sensor's stamps", t, len(x))):
        if q.ndim != 1 or len(q) != n or n < 2 or not (np.diff(q) > 0).all():
            raise ValueError(f"{name}: one stamp per row, rising, in seconds")
    if not np.isfinite(x).all() or not np.isfinite(R_ref).all():
        raise ValueError("a value is not finite")
    return t_ref, Slerp(t_ref, Rot.from_matrix(R_ref)), t, x


def _window(t):
    return max(0.2, 2 * float(np.median(np.diff(t))))


def _cuts(W, t_ref):
    """How many windows start within one: so many that nearly every pose of the reference is an end of one. With windows that only touch,
    19 of 20 Vicon poses are not read, and the clock of 20 s of flight moves by 4 ms with the place of the first window."""
    return int(np.clip(round(W / np.median(np.diff(t_ref))), 1, 10))


def _start(t_ref, S, t, rate, W, longest, span):
    """(offset, starts of the windows, their length, how many start within one, None): the offset at which the turn rates agree best, to 10 ms. Or a
    Report in the last place that says why there are none. The rates are compared as vectors, under the best rotation for each offset. Their lengths
    alone match at a wrong swing when the motion repeats. W: the shortest window; they are up to `longest` s long."""
    lo, hi, step, h = max(t_ref[0], t[0]) - span, min(t_ref[-1], t[-1]) + span, 0.01, W / 4       # what only one of them saw would dilute the match
    if min(t_ref[-1], t[-1]) - max(t_ref[0], t[0]) < 20 * W:
        short = min(t_ref[-1] - t_ref[0], t[-1] - t[0]) < 20 * W
        why = f"a recording is too short, {20 * W:g} s of both are needed" if short else "the stamps have too little in common"
        return 0, None, 0, 0, Report(unknown=[f"{why}: the reference runs from {t_ref[0]:.3f} to {t_ref[-1]:.3f} s, the sensor from {t[0]:.3f} to {t[-1]:.3f} s"])
    g = np.arange(lo, hi, step)
    q = np.clip(g, t_ref[0] + h, t_ref[-1] - h)
    a, b = (S(np.maximum(q - h, t_ref[0])).inv() * S(np.minimum(q + h, t_ref[-1]))).as_rotvec() / (2 * h) * (q == g)[:, None], rate(g)
    a, b = a - a.mean(0), b - b.mean(0)
    n, m = 2 * len(g), int(span / step)
    lag = np.arange(-m, m + 1)
    H = np.fft.irfft(np.fft.rfft(a, n, 0)[:, :, None] * np.conj(np.fft.rfft(b, n, 0))[:, None], n, 0)[lag]
    c = (np.linalg.svd(H, compute_uv=False) * np.stack([np.ones(len(H)), np.ones(len(H)), np.sign(np.linalg.det(H))], -1)).sum(1)    # the sum of a . X b, best X
    size = np.linalg.norm(a) * np.linalg.norm(b)
    best = lag[np.argmax(c)]
    if not c.max() > 0.3 * size:
        return 0, None, 0, 0, Report(unknown=[f"the turns of the two do not match at any offset within {span:g} s (correlation {c.max() / max(size, 1e-300):.2f}): too little motion, a larger offset, or two different recordings"])
    if abs(best) == m:
        return 0, None, 0, 0, Report(unknown=[f"the offset lies at the end of the search, {span:g} s: give a larger span"])
    tau = best * step
    first, last = max(t_ref[0] - tau, t[0]), min(t_ref[-1] - tau, t[-1])
    apart = W / _cuts(W, t_ref)                                 # from the start of one window to that of the next
    L = max(W, min(longest, (last - first - W) / 21))               # 20 of them, one after the other, and half a short one before and after
    while True:
        cuts = max(1, round(L / apart))
        a = np.arange(first + W / 2, last - cuts * apart - W / 2, apart)
        for s, shift in ((t_ref, tau), (t, 0.0)):               # nothing is interpolated over a hole
            for k in np.flatnonzero(np.diff(s) > max(0.03, 3 * np.median(np.diff(s)))):
                a = a[(a + shift + cuts * apart + W / 4 < s[k]) | (a + shift - W / 4 > s[k + 1])]
        if len(a) >= 20 * cuts:
            return tau, a, cuts * apart, cuts, None
        if L == W:
            return 0, None, 0, 0, Report(unknown=[f"only {len(a) / cuts:.0f} windows of {W:g} s without holes, 20 are needed"])
        L = max(W, L / 2)                                       # holes leave too few long ones


def _fit(S, D, a, W, tau, w0, w1, more, cuts, slack, reach, free, beside=False):
    """X, the offset and the parameters of `more` such that D = X dR(a + tau) X^T over all windows. D: rotations of the sensor from a to a + W,
    w0 and w1 its rates at both ends, S the reference's orientations, more: Jacobians (m, 3, k) of what else is unknown. cuts: how many
    windows start within one. slack: how far in s the offset may move from tau, and half the time over which a rate of the reference is taken.
    reach and free: of _spread.

    x solves sum Z^T h r = 0, r being computed from S. Z's columns of the offset and the drift are a measurement of how a window's rotation changes
    with the offset. The rates w0 and w1 of the sensor at the window's ends give the closest one, but hold the noise that r holds: little for a
    gyroscope, and for a rough sensor Z^T Z holds that noise squared, which is why the covariance takes how r changes from S instead (see
    _spread), and an offset between two of the sensor's stamps comes out wrong. With beside, for the long windows against poses, Z's columns are
    the reference's rates just before and after the window, from poses that no residual of that window is computed from. They follow the rates at
    the ends loosely where the turning changes fast, so they serve long windows only."""
    middle, start = (a[0] + a[-1] + W) / 2, tau
    turned = lambda tau, drift=0.0: S(a + tau + drift * (a - middle)).inv() * S(a + W + tau + drift * (a + W - middle))
    U, _, Vt = np.linalg.svd(np.einsum("ni,nj->ij", D.as_rotvec(), turned(tau).as_rotvec()))
    X = Rot.from_matrix(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt)
    Dt = np.swapaxes(D.as_matrix(), 1, 2)
    since = (a + W / 2 - middle)[:, None, None]
    change = lambda w0, w1: (w1 - (Dt @ w0[..., None])[..., 0])[..., None]          # of a window's rotation per second of offset
    late = change(w0, w1)
    J = np.concatenate([late, Dt - np.eye(3), late * since, *more], 2)
    spin = lambda p, q: (S(np.clip(p, *S.times[[0, -1]])).inv() * S(np.clip(q, *S.times[[0, -1]]))).as_rotvec() / (q - p)[:, None]      # mean rate
    gap, side = 2 * np.median(np.diff(S.times)), max(np.median(np.diff(S.times)), 2 * slack)      # a pose is not read within a sample of its stamp
    drift, rest, noise = 0.0, np.zeros(J.shape[2] - 5), None
    for it in range(50):
        r = (D.inv() * X * turned(tau, drift) * X.inv()).as_rotvec() + J[:, :, 5:] @ rest
        if it < 10:                                             # then the noise and the columns are fixed, so that the iteration ends
            noise = 1.4826 * np.median(np.abs(r), 0) + 1e-12
            noise = np.maximum(noise, 1e-3 * noise.max())       # an axis without noise, as in a simulated plane, must not drown the others
            b, c = a + tau + drift * (a - middle), a + W + tau + drift * (a + W - middle)          # the windows' ends by the reference's clock
            slope = J.copy()                                    # how r changes with x: the offset's columns by the reference's rates at the ends
            true = change(X.apply(spin(b - slack, b + slack)), X.apply(spin(c - slack, c + slack)))
            slope[:, :, :1], slope[:, :, 4:5] = true, true * since
            Z = J
            if beside:
                late = change(X.apply(spin(b - gap - side, b - gap)), X.apply(spin(c + gap, c + gap + side)))
                Z = J.copy()
                Z[:, :, :1], Z[:, :, 4:5] = late, late * since
        u = np.linalg.norm(r / noise, axis=1)
        h = np.minimum(1, 3 / np.maximum(u, 1e-12))             # Huber's weights
        A, B = Z / noise[:, None], slope / noise[:, None]
        e = (A.transpose(0, 2, 1) @ (r / noise)[..., None])[..., 0] * h[:, None]                       # gradient of each window
        H = np.einsum("nia,n,nib->ab", A, h, A)
        x = -np.linalg.pinv(np.einsum("nia,n,nib->ab", A, h, B), 1e-10) @ e.sum(0)
        tau, X, drift, rest = tau + x[0], Rot.from_rotvec(x[1:4]) * X, drift + x[4], rest + x[5:]
        if abs(tau - start) + abs(drift) * (a[-1] + W - middle) > slack:     # the search is good to 10 ms, and the windows end 2 slack from the stamps' ends
            return Report(unknown=[f"the fit leaves the offset at which the turns match, {start:.2f} s: too little motion, or motion that repeats"]), None, None
        if it >= 10 and max(abs(x[0]), abs(x[4]) * (a[-1] + W - a[0])) < 1e-7:      # s; the rotation settles with them, or is open
            break
    C = _spread(A, r / noise, reach, B, free)
    C[1:4, 1:4] = _beyond_noise(C[1:4, 1:4], H[1:4, 1:4], noise, h.sum())
    sigma = np.sqrt(np.diag(C))
    return Report(tau, sigma[0], drift, sigma[4], middle, a[-1] + W - a[0], ratio=rest[-1] if len(rest) else np.nan, ratio_sigma=sigma[-1], windows=len(a) // cuts), X, C[1:4, 1:4]


def _spread(A, r, reach, B=None, free=None):
    """The covariance of the x that solves sum A^T h r = 0, a Huber fit, with A (n, 3, k) and residuals r (n, 3), both in sigmas, from the scatter of the
    residuals. B (n, 3, k) is how r changes with x, A itself if not given: a second measurement of the same, whose noise is not that of A, so that
    A^T B holds no square of either noise and is not taken for information. A clipped residual counts in the curvature with the slope of its influence,
    which is 0 along itself, and not with its weight. Each residual is taken as if its window had not been in the fit. Windows less than `reach`
    apart count as related. free: how many independent windows there are, n / reach if not given."""
    B = A if B is None else B
    u = np.maximum(np.linalg.norm(r, axis=1), 1e-12)
    h, along = np.minimum(1, 3 / u), r / u[:, None]
    slope = h[:, None, None] * (np.eye(3) - (u > 3)[:, None, None] * along[:, :, None] * along[:, None, :])
    H = np.einsum("nia,nij,njb->ab", A, slope, B, optimize=True)
    P = np.linalg.pinv(H, 1e-10)
    _, size, axes = np.linalg.svd(H)
    open_ = (axes[size <= 1e-10 * size.max()] ** 2).sum(0) > 1e-6         # what pinv leaves out is not known, and not known exactly
    own = np.einsum("nia,ab,njb,njk->nik", B, P, A, slope, optimize=True)
    e = np.einsum("nia,n,nij,nj->na", A, h, np.linalg.pinv(np.eye(3) - own), r, optimize=True)
    C = e.T @ e
    for lag in range(1, min(reach, len(e))):                    # neighbours share poses, and more
        near = e[lag:].T @ e[:-lag]
        C += (1 - lag / reach) * (near + near.T)
    free = len(e) / reach if free is None else free
    return P @ C @ P.T * free / max(free - A.shape[2], 1) + np.diag(np.where(open_, np.inf, 0.0))


def _judge(rep, X, C, stated, clock):
    """Rotation X with covariance C and the clock against what was stated."""
    C = C + UNSEEN**2 * np.eye(3)
    rep.rotation, rep.off, rep.off_sigma = X.as_matrix(), (X * Rot.from_matrix(stated).inv()).as_rotvec(), np.sqrt(np.diag(C))
    c, r, _ = rep.shows
    late = rep.clock - clock
    if c > BLIND[0]:
        rep.unknown.append(f"the clock: only errors above {1e3 * c:.0f} ms would show")
    if abs(late) > max(SURE * rep.clock_sigma, LEAST[0]):
        rep.faults.append(f"the reference's stamps are {1e3 * abs(late):.1f} ms too {'late' if late > 0 else 'early'} (+- {1e3 * rep.clock_sigma:.1f})")
    moved = abs(rep.drift) * rep.covers
    if moved > LEAST[0] and abs(rep.drift) > SURE * rep.drift_sigma:
        rep.faults.append(f"the reference's clock runs {'fast' if rep.drift > 0 else 'slow'}: its stamps move by {1e3 * moved:.1f} ms over the {rep.covers:.0f} s")
    if r > BLIND[1]:
        rep.unknown.append(f"the rotation: about one axis only errors above {np.degrees(r):.0f} deg would show" if r < np.pi else
                           "the rotation: this motion does not show it about one axis, as on a circle or without turns about a second axis")
    angle = np.linalg.norm(rep.off)
    if angle > LEAST[1] and rep.off @ _information(C) @ rep.off > chi2.isf(LEVEL, 3):
        rep.faults.append(f"the reference's body frame is turned by {np.degrees(angle):.1f} deg from where it was said to be")


def _beyond_noise(C, H, noise, n):
    """The covariance C of the rotation, with less taken for known where the turns are little more than noise. The curvature H counts the noise of the
    turns as if it were turning: on a flat road the pitch and roll of LiDAR odometry then seem to fix the heading to half a degree, 100 degrees from
    the truth. noise: sigmas of one window, n: windows. Of each axis the share 1 - 2 b stays, b being what noise alone gives of H: nothing where the
    turning is not larger than its noise, all of it where there is none."""
    cross = np.cross(np.eye(3)[:, None], np.eye(3)[None])              # cross[c, a]: e_c x e_a, a turn error along a seen through noise along c
    B = n * np.einsum("c,cai,i,cbi->ab", noise**2, cross, 1 / noise**2, cross)
    size, axes = np.linalg.eigh(H)
    whiten = axes / np.sqrt(np.maximum(size, 1e-10 * size.max()))
    b, V = np.linalg.eigh(whiten.T @ B @ whiten)
    keep = np.maximum(0, 1 - 2 * b)
    if keep.min() > 1 - 1e-3:
        return C                                                       # far more turning than noise about every axis
    F = (axes * np.sqrt(np.maximum(size, 0))) @ (V * keep) @ V.T @ whiten.T
    C = np.linalg.inv(F @ _information(C) @ F.T + np.eye(3) / np.pi**2)          # nothing is further off than half a turn
    return C


def _information(C):
    """The inverse of a covariance; an axis with an infinite variance gives nothing."""
    known = np.isfinite(np.diag(C))
    out = np.zeros_like(C)
    out[np.ix_(known, known)] = np.linalg.pinv(C[np.ix_(known, known)], hermitian=True)
    return out


def _steps(rep, X, C, t_ref, p_ref, S, t, p, O, W):
    """The ratio of the step lengths, the stretches where it is another one, and X and C with what the directions of travel say about the
    rotation: a car turns about one axis only, and what it pitches is little more than the noise of LiDAR odometry. With l the sensor's
    place in the reference's body, a step of the sensor is X (k step_ref + dR_ref l - l), and the ratio is 1 / k."""
    a = np.arange(max(t_ref[0] - rep.clock, t[0]), min(t_ref[-1] - rep.clock, t[-1]) - W, W)
    a = a[(a + rep.at(a) >= t_ref[0]) & (a + W + rep.at(a + W) <= t_ref[-1])]
    b = a + rep.at(a)
    between = lambda s, q, x: np.stack([np.interp(q, s, c) for c in x.T], -1)
    own = O(a).inv().apply(between(t, a + W, p) - between(t, a, p))
    ref = S(b).inv().apply(between(t_ref, b + W, p_ref) - between(t_ref, b, p_ref))
    lever = (S(b).inv() * S(b + W)).as_matrix() - np.eye(3)
    size, axes = np.linalg.eigh(_information(C))
    if size[0] < 1 / BLIND[1] ** 2:                             # on a flat road the turns leave the heading open: it comes from the steps, before the rest is fitted.
        n, y = axes[:, 0], X.apply(ref)                         # From a start half a turn off the same steps fit as well, with k = -1
        X = Rot.from_rotvec(n * np.arctan2((np.cross(y, own) @ n).sum(), (y * own).sum() - (y @ n) @ (own @ n))) * X
    h, k, l, turn = np.ones(len(a)), 1.0, np.zeros(3), np.zeros(3)
    for _ in range(50):
        M = X.as_matrix()
        step = (k * ref + lever @ l) @ M.T
        r = own - step
        size = np.linalg.norm(r, axis=1)
        noise = np.median(size) / 1.538 + 1e-12                 # of one coordinate, if the three are alike
        h = np.minimum(1, 3 * noise / np.maximum(size, 1e-12))
        J = np.concatenate([np.cross(np.eye(3), step[:, None]).swapaxes(1, 2), (ref @ M.T)[..., None], M @ lever], 2)          # turn x step, k, l
        P = np.linalg.pinv(np.einsum("nia,n,nib->ab", J, h, J), 1e-10, hermitian=True)
        x = P @ np.einsum("nia,n,ni->a", J, h, r)
        X, turn, k, l = Rot.from_rotvec(x[:3]) * X, turn + x[:3], k + x[3], l + x[4:]
        if np.abs(x).max() < 1e-10:
            break
    V = _spread(J / noise, r / noise, 4)
    rep.ratio, rep.ratio_sigma = 1 / k, np.sqrt(V[3, 3]) / k ** 2
    by_turns, by_travel = _information(C), _information(V[:3, :3])                                      # turn is measured from the X of the turns
    C = np.linalg.inv(by_turns + by_travel + np.eye(3) / np.pi**2)       # an axis that neither sees is open by half a turn, not known
    X = Rot.from_rotvec(C @ by_travel @ turn - turn) * X
    length = np.linalg.norm(own, axis=1)
    wrong = []
    extra = -(r * own).sum(1) / np.maximum(length, 1e-12)       # how much longer the reference's step is, m
    odd = np.where((np.abs(extra) > 6 * noise) & (np.abs(extra) > 0.05 * length), np.sign(extra), 0)
    for run in np.split(np.arange(len(a)), np.flatnonzero(np.diff(odd)) + 1):
        if odd[run[0]] and len(run) > 1:
            by_ref, by_own = float((length + extra)[run].sum()), float(length[run].sum())
            rep.stretches.append((a[run[0]], a[run[-1]] + W, by_ref, by_own))
            wrong.append(f"from {a[run[0]]:.1f} to {a[run[-1]] + W:.1f} s the reference is {by_ref:.2f} m long and the sensor's path {by_own:.2f} m")
    return X, C, wrong
