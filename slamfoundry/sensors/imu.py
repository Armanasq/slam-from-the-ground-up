"""IMU models, strapdown integration and Allan deviation (chapter 18).

Measurement model, as in the SLAM Handbook eqs. 11.1 and 11.2 [@carlone2026handbook]:
    a_m = R_WB^T (a_W - g_W) + b_a + n_a        specific force in the body frame, m/s^2
    w_m = w_B + b_g + n_g                       angular rate of the body in the body frame, rad/s
with g_W = (0, 0, -GRAVITY) in a z-up world frame. Arrays of samples have shape (..., n, 3) so that several
windows can be integrated at once.

imu_faults and ImuCheck name what is wrong with the samples themselves: outside the sensor's range, a stuck axis, a gap, a jump.
"""
import math
from typing import NamedTuple
import numpy as np

GRAVITY = 9.81                                   # m/s^2; the course uses one value everywhere
OMEGA_EARTH = 7.292115e-5                        # rad/s, Earth's rotation rate (a bound, not modelled)


# ---------- noise densities ----------

def white_discrete(sigma_c, dt):
    """Continuous white-noise density (unit/s^k per sqrt(Hz)) to the standard deviation of one sample: sigma_c / sqrt(dt)."""
    return sigma_c / np.sqrt(dt)               # eq-white-discrete


def walk_discrete(sigma_c, dt):
    """Continuous random-walk density to the standard deviation of one step of the walk: sigma_c * sqrt(dt)."""
    return sigma_c * np.sqrt(dt)               # eq-walk-discrete


# ---------- Allan deviation ----------

def allan_deviation(x, fs, m=None):
    """Overlapping Allan deviation of a rate signal x (n,) or (n, k), sampled at fs Hz.
    m: cluster sizes in samples (default: about 10 per decade, up to n // 9). Returns tau (s), adev, and the
    number of non-overlapping clusters n // m that each tau is built from."""
    x = np.asarray(x, float)
    n = len(x)
    if m is None:
        m = np.unique(np.logspace(0, np.log10(max(n // 9, 1)), 60).astype(int))
    m = np.asarray(m, int)
    S = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    ad = []
    for mm in m:
        avg = (S[mm:] - S[:-mm]) / mm               # mean of every cluster of mm samples, all start points
        d = avg[mm:] - avg[:-mm]                    # adjacent clusters
        ad.append(np.sqrt(0.5 * np.mean(d ** 2, axis=0)))   # eq-avar
    return m / fs, np.array(ad), n // m


def adev_rel_error(n, m):
    """Relative standard deviation of an Allan-deviation estimate from n samples in clusters of m samples,
    1 / sqrt(2 (n/m - 1)) (IEEE Std 952, as given by Hou 2004, eq. 4.66)."""
    return 1.0 / np.sqrt(2.0 * (np.asarray(n, float) / m - 1.0))


# ---------- faults of the samples themselves ----------

class ImuFault(NamedTuple):
    t: float                # s: the first sample that is wrong; for a gap the last sample before it
    kind: str               # "range", "stuck", "gap" or "jump"
    sensor: str             # "gyro" or "acc", None for a gap
    axis: str               # "x", "y" or "z", None for a gap
    value: float            # rad/s or m/s^2: the reading, for a jump the step; for a gap its length in s

    def __str__(self):
        if self.kind == "gap":
            return f"gap of {self.value:.3f} s after {self.t:.6f} s"
        unit = "rad/s" if self.sensor == "gyro" else "m/s^2"
        what = {"range": f"reads {self.value:.4g} {unit}, the end of its range", "jump": f"jumps by {self.value:.4g} {unit} between two samples",
                "stuck": f"is stuck at {self.value:.6g} {unit}, {ImuCheck.STUCK} samples or more"}[self.kind]
        return f"{self.sensor} {self.axis} {what}, from {self.t:.6f} s"


class ImuCheck:
    """What is wrong with IMU samples that come one by one: step returns the ImuFaults that this sample shows, each once, when it begins.

    range  a reading at 99.9 % of gyro_range (rad/s) or acc_range (m/s^2) or beyond. Both are the sensor's, from its data sheet or its
           settings; without one, nothing is said about that sensor's range
    stuck  an axis gives the same number STUCK samples in a row. A working MEMS sensor is never that still: its noise is larger than
           its last digit. Simulated data without noise is, and so is a driver that reads faster than the sensor measures
    gap    more than GAP sample spacings without a sample. dt is that spacing (s); without it, the median of the first 50, and the gaps among
           those are reported with the fiftieth
    jump   a step between two neighbouring samples by more than JUMP, (rad/s, m/s^2), on one axis. A smaller jump is not seen, and a
           hard collision can make a larger one

    Stamps must increase and the numbers be finite: imu_faults and vio.StereoInertial see to that. Only the samples are looked at: a wrong
    scale, a bias, turned axes or a wrong clock are not found."""

    STUCK, GAP, JUMP = 10, 2.5, (5.0, 40.0)
    # Noise density that an estimator may give a sensor with a stuck or saturated axis: an unseen 1 rad/s or 10 m/s^2, constant for 0.1 s, the time
    # between two keyframes or scans, turns or pushes as far as white noise of 1 sqrt(0.1) rad/s/sqrt(Hz) or 10 sqrt(0.1) m/s^2/sqrt(Hz)
    BLIND = (0.3, 3.0)

    def __init__(self, gyro_range=None, acc_range=None, dt=None):
        self.limit = [math.inf if r is None else 0.999 * r for r in (gyro_range, acc_range)]
        self.dt, self._first = dt, []                     # (stamp before, spacing) until dt is known
        self._t, self._x = None, None
        self._same, self._since = [1] * 6, [0.0] * 6      # per axis: how many samples gave this number, and from when
        self._out, self._jumped = [False] * 6, [False] * 6

    def step(self, t, gyro, acc):
        """One sample: t in s, gyro (3,) in rad/s, acc (3,) in m/s^2."""
        t, x, prev, found = float(t), [*map(float, gyro), *map(float, acc)], self._x, []
        if prev is not None:
            found += self._spacing(self._t, t - self._t)
        gap = prev is not None and self.dt is not None and t - self._t > self.GAP * self.dt
        for i, v in enumerate(x):
            s, axis = i // 3, "xyz"[i % 3]
            sensor = ("gyro", "acc")[s]
            out = abs(v) >= self.limit[s]
            if out and not self._out[i]:
                found.append(ImuFault(t, "range", sensor, axis, v))
            if prev is None or v != prev[i]:
                self._same[i], self._since[i] = 1, t
            else:
                self._same[i] += 1
                if self._same[i] == self.STUCK:
                    found.append(ImuFault(self._since[i], "stuck", sensor, axis, v))
            jumped = prev is not None and not gap and abs(v - prev[i]) > self.JUMP[s]
            if jumped and not (self._jumped[i] or out or self._out[i]):        # one report for the way there and back
                found.append(ImuFault(t, "jump", sensor, axis, v - prev[i]))
            self._out[i], self._jumped[i] = out, jumped
        self._t, self._x = t, x
        return found

    def out(self):
        """Whether the last sample has an axis at the end of its range."""
        return any(self._out)

    def blind(self):
        """(gyro, acc): whether an axis of that sensor is stuck or at the end of its range at the last sample, so that it hides the motion."""
        off = [n >= self.STUCK or out for n, out in zip(self._same, self._out)]
        return any(off[:3]), any(off[3:])

    def _spacing(self, before, d):
        if self.dt is not None:
            return [ImuFault(before, "gap", None, None, d)] if d > self.GAP * self.dt else []
        self._first.append((before, d))
        if len(self._first) < 49:
            return []
        self.dt, first = float(np.median([d for _, d in self._first])), self._first
        self._first = None
        return [f for b, d in first for f in self._spacing(b, d)]


def imu_faults(t, gyro, acc, gyro_range=None, acc_range=None):
    """Every fault in a recording: t (n,) in s, gyro (n, 3) in rad/s, acc (n, 3) in m/s^2. A list of ImuFault, empty when nothing is wrong;
    what is looked for, and what the ranges are, is in ImuCheck. ValueError for stamps that do not increase and for a NaN."""
    t, gyro, acc = (np.asarray(x, float) for x in (t, gyro, acc))
    if t.ndim != 1 or gyro.shape != (len(t), 3) or acc.shape != (len(t), 3):
        raise ValueError(f"t (n,), gyro (n, 3) and acc (n, 3) are needed, not {t.shape}, {gyro.shape} and {acc.shape}")
    if not (np.isfinite(t).all() and np.isfinite(gyro).all() and np.isfinite(acc).all()):
        raise ValueError("the IMU log holds a NaN or an infinite value")
    d = np.diff(t)
    if not (d > 0).all():
        raise ValueError("the stamps of the IMU do not increase")
    check = ImuCheck(gyro_range, acc_range, float(np.median(d)) if len(d) else None)
    return [f for sample in zip(t.tolist(), gyro.tolist(), acc.tolist()) for f in check.step(*sample)]


# ---------- strapdown integration ----------

def so3_exp(w):
    """Rodrigues' formula for rotation vectors of shape (..., 3); the series is used below 1e-8 rad."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ths) / ths)
    B = np.where(small, 0.5, (1 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + A * K + B * K @ K


def strapdown_step(R, v, p, w, a, dt, g=GRAVITY):
    """One Euler step of eq. 11.12 of the SLAM Handbook, biases already removed from w and a, held constant over dt
    with the specific force rotated by R at the start. R (..., 3, 3) is R_WB, v and p are in the world frame, w and a
    are body-frame measurements. strapdown() applies it to half intervals around each sample's stamp."""
    acc_w = np.einsum("...ij,...j->...i", R, a) + np.array([0.0, 0.0, -g])   # eq-strapdown: R a + g_W
    p_new = p + v * dt + 0.5 * acc_w * dt ** 2
    v_new = v + acc_w * dt
    R_new = R @ so3_exp(w * dt)
    return R_new, v_new, p_new


def strapdown(R0, v0, p0, gyro, acc, dt, bg=0.0, ba=0.0, g=GRAVITY):
    """Integrate n samples taken dt apart from the state (R0, v0, p0) at the first sample's stamp. A sample is the
    rate and specific force at its own stamp, held over the interval centred on that stamp (midpoint rule, O(dt^2)):
    from t_k to t_k+1 the step uses sample k for dt/2, then sample k+1 for dt/2 with its specific force rotated by R at
    t_k+1 (rotate first). A forward hold over [t_k, t_k+1) lags half a sample. gyro, acc: (..., n, 3); bg, ba:
    (..., 3) or scalars. Returns R (..., n, 3, 3), v and p (..., n, 3); index k is the state at sample k's stamp."""
    gyro, acc = np.asarray(gyro, float), np.asarray(acc, float)
    n = gyro.shape[-2]
    w = gyro - (np.asarray(bg, float)[..., None, :] if np.ndim(bg) else bg)
    a = acc - (np.asarray(ba, float)[..., None, :] if np.ndim(ba) else ba)
    R, v, p = np.asarray(R0, float), np.asarray(v0, float), np.asarray(p0, float)
    Rs, vs, ps = [R], [v], [p]
    h = 0.5 * dt
    for k in range(n - 1):
        R, v, p = strapdown_step(R, v, p, w[..., k, :], a[..., k, :], h, g)                    # second half of cell k
        R, v, p = strapdown_step(R @ so3_exp(w[..., k + 1, :] * h), v, p, 0.0 * w[..., k + 1, :], a[..., k + 1, :], h, g)
        Rs.append(R); vs.append(v); ps.append(p)                                             # first half of cell k+1
    return np.stack(Rs, -3), np.stack(vs, -2), np.stack(ps, -2)


def drift_prediction(t, bg_tilt, ba, g=GRAVITY):
    """Position error of a strapdown system with a constant gyro bias bg_tilt (rad/s, the component that tilts the
    gravity vector) and a constant accelerometer bias ba (m/s^2), for small angles and a body that does not rotate:
    returns (gyro part g bg t^3 / 6, accelerometer part ba t^2 / 2)."""
    t = np.asarray(t, float)
    return g * bg_tilt * t ** 3 / 6, ba * t ** 2 / 2            # eq-drift
