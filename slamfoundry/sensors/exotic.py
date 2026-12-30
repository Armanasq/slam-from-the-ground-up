"""Radar Doppler ego-velocity and frame-interpolated events (chapter 27).

Conventions:
- A radar return has range r, azimuth az (from x towards y), elevation el (from the x-y plane towards z), all in the
  sensor frame (x forward, y left, z up), and a radial velocity vr = d(range)/dt, positive when the target recedes.
  For a static target seen from a sensor moving with velocity v, vr = -u . v, with u the unit ray (eq-doppler).
- Log intensity L of a pixel; an event fires each time L moves C away from the level memorised at the pixel's last
  event (eq-event). Polarity +1 for an increase.
"""
import numpy as np
from scipy.special import bdtrc

# The model sensor of the chapter 27 lab. Geometry: a Sensrad Hugin in short-range mode (80 x 30 deg field of view,
# 1.25 / 1.7 deg resolution, 42 m) as given by Kubelka et al. 2023, thinned to 400 returns (about what an ARS548
# gives). Angle noise: half a resolution cell. Doppler noise: one Doppler bin, lambda / (2 N T) for N = 128 chirps
# T = 40 us apart at 77 GHz, treated as uniform, so sigma = bin / sqrt(12). vmax = lambda / (4 T) (Handbook eq. 9.5).
LAMBDA = 299792458.0 / 77e9
RADAR = dict(fov_az=np.radians(40.0), fov_el=np.radians(15.0), r_min=1.0, r_max=42.0, n=400,
             sig_r=0.05, sig_az=np.radians(0.625), sig_el=np.radians(0.85),
             sig_vr=LAMBDA / (2 * 128 * 40e-6) / np.sqrt(12), vmax=LAMBDA / (4 * 40e-6),
             p_outlier=0.05, n_movers=2, mover_radius=2.0)


def unit_rays(az, el):
    """Unit vectors (N, 3) for azimuth and elevation in radians."""
    ce = np.cos(el)
    return np.stack([ce * np.cos(az), ce * np.sin(az), np.sin(el)], axis=-1)


def doppler_ls(u, vr):
    """Sensor velocity from radial velocities of static targets: least squares of vr = -u @ v (eq-doppler).
    u is (N, d) with d = 3, or d = 2 for a radar that measures no elevation."""
    v, *_ = np.linalg.lstsq(-u, vr, rcond=None)
    return v


def doppler_ransac(u, vr, thresh=0.5, iters=100, rng=None):
    """RANSAC over minimal sets of d returns, then least squares on the largest consensus set. At least iters sets are
    drawn, and more while a set of static returns could still have been missed with probability 1e-3, given the largest
    consensus so far (at most 100 * iters).
    Returns the velocity and the boolean inlier mask. Moving targets and ghosts end up outside the mask unless their
    radial velocity happens to match a static target's within thresh.

    ValueError means no answer: a consensus that returns with nothing static among them would also reach, an a-contrario
    test as in minimal.ransac_five_point. alpha, the chance that an unrelated return lies within thresh of a velocity, is
    taken from the spread of the Doppler values: thresh over the interquartile range of the values outside the consensus,
    or of all values where that is wider, and at most 0.5 (without that limit a sensor that stands still, whose values
    are all the same, could never be answered). The number of the sets drawn that chance would bring as far,
    sets x P(Binomial(n - d, alpha) >= k - d) for a consensus of k among n, has to be at most 1e-3. With very few static
    returns, or a small scan, that refuses right answers together with wrong ones: a sensor that stands still needs 20
    returns at d = 3. Movers that share one velocity are no chance agreement: where they are the larger group, theirs
    comes back."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, d = u.shape
    best, need, it = np.zeros(n, bool), iters, 0
    while it < need:
        it += 1
        idx = rng.choice(n, d, replace=False)
        v = doppler_ls(u[idx], vr[idx])
        inl = np.abs(vr + u @ v) < thresh
        if inl.sum() > best.sum():
            best = inl
            k = np.arange(d)
            miss = 1 - np.prod((inl.sum() - k) / (n - k))       # chance that a set holds a wrong return
            if 0 < miss < 1:
                need = max(iters, min(100 * iters, np.log(1e-3) / np.log(miss)))
    _refuse_chance(u, vr, best, it, thresh)
    return doppler_ls(u[best], vr[best]), best


def _refuse_chance(u, vr, best, sets, thresh):
    """doppler_ransac's test of its consensus: ValueError unless the mask best, found in `sets` sets drawn, is more than chance gives."""
    n, d, k = *u.shape, int(best.sum())
    chance = np.inf                                             # d returns fit a velocity whatever they are
    if k > d:
        spread = max(np.subtract(*np.percentile(x, [75, 25])) if len(x) else 0.0 for x in (vr, vr[~best]))
        alpha = thresh / max(spread, 2 * thresh)                # a uniform spread twice as wide as the quartiles lie apart
        chance = sets * bdtrc(k - d - 1, n - d, alpha)          # sets x P(Binomial(n - d, alpha) >= k - d)
    if not chance <= 1e-3:
        raise ValueError(f"no velocity: {k} of {n} returns agree after {sets} samples, and returns with nothing static among them would give "
                         f"{chance:.2g} such agreements by chance (at most 0.001 is accepted)")


def doppler_cov(az, el, v, cfg=RADAR):
    """First-order covariance of doppler_ls: Doppler noise plus angle noise carried into the ray direction.
    Row variance s_i^2 = sig_vr^2 + (du/daz . v)^2 sig_az^2 + (du/del . v)^2 sig_el^2 (eq-doppler-cov),
    then the sandwich (A'A)^-1 A' S A (A'A)^-1 with A = -u."""
    u = unit_rays(az, el)
    du_az = np.stack([-np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), 0 * az], -1)
    du_el = np.stack([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)], -1)
    s2 = cfg["sig_vr"] ** 2 + (du_az @ v) ** 2 * cfg["sig_az"] ** 2 + (du_el @ v) ** 2 * cfg["sig_el"] ** 2
    Ai = np.linalg.inv(u.T @ u)
    return Ai @ (u.T * s2) @ u @ Ai


def radar_scan(P, v_s, rng, cfg=RADAR):
    """Simulated radar returns from LiDAR points P (N, 3) in the sensor frame, for sensor velocity v_s (3,).
    Keeps points inside the field of view and range, draws cfg['n'] of them, turns cfg['n_movers'] clusters into
    moving objects, replaces a fraction p_outlier of Doppler values by ghosts, adds noise and folds radial velocities
    beyond vmax (aliasing). Returns measured az, el, r, vr, label (0 static, 1 mover, 2 ghost) and vr_own, each
    target's own radial speed before noise."""
    r = np.linalg.norm(P, axis=1)
    az, el = np.arctan2(P[:, 1], P[:, 0]), np.arcsin(P[:, 2] / np.maximum(r, 1e-9))
    keep = (np.abs(az) < cfg["fov_az"]) & (np.abs(el) < cfg["fov_el"]) & (r > cfg["r_min"]) & (r < cfg["r_max"])
    idx = np.flatnonzero(keep)
    idx = rng.choice(idx, min(cfg["n"], len(idx)), replace=False)
    P, r, az, el = P[idx], r[idx], az[idx], el[idx]
    u = unit_rays(az, el)
    v_rel = np.tile(-np.asarray(v_s, float), (len(P), 1))      # target velocity minus sensor velocity
    label = np.zeros(len(P), int)
    for _ in range(cfg["n_movers"]):
        seed = P[rng.integers(len(P))]
        member = (np.linalg.norm(P[:, :2] - seed[:2], axis=1) < cfg["mover_radius"]) & (label == 0)
        h, s = rng.uniform(0, 2 * np.pi), rng.uniform(3.0, 15.0)
        v_rel[member] += s * np.array([np.cos(h), np.sin(h), 0.0])
        label[member] = 1
    vr = np.einsum("ij,ij->i", u, v_rel)                         # eq-doppler, with the target's own motion
    vr_own = vr + u @ np.asarray(v_s, float)                     # the target's own radial speed (0 if static)
    ghost = rng.random(len(P)) < cfg["p_outlier"]
    vr[ghost] = rng.uniform(-cfg["vmax"], cfg["vmax"], ghost.sum())
    label[ghost] = 2
    vr = vr + rng.normal(0, cfg["sig_vr"], len(P))
    vr = (vr + cfg["vmax"]) % (2 * cfg["vmax"]) - cfg["vmax"]   # a phase-based Doppler wraps at +-vmax
    return dict(az=az + rng.normal(0, cfg["sig_az"], len(P)), el=el + rng.normal(0, cfg["sig_el"], len(P)),
                r=r + rng.normal(0, cfg["sig_r"], len(P)), vr=vr, label=label, vr_own=vr_own)


def body_rates(T, t, k):
    """Velocity and angular rate of frame B at sample k, both in B, by central differences of poses T_WB (N, 4, 4)
    at times t."""
    from ..core.pose import R_to_rotvec
    dt = t[k + 1] - t[k - 1]
    R = T[k, :3, :3]
    v = R.T @ (T[k + 1, :3, 3] - T[k - 1, :3, 3]) / dt
    w = R_to_rotvec(T[k - 1, :3, :3].T @ T[k + 1, :3, :3]) / dt     # in the frame at k-1; equal to first order
    return v, w


def lin_log(I, knee=20.0):
    """Log intensity of 8-bit values, linear below `knee` so that dark-pixel noise does not explode (as v2e does).
    Continuous with a continuous slope at the knee."""
    I = np.asarray(I, float)
    return np.where(I >= knee, np.log(np.maximum(I, knee)), np.log(knee) + (I - knee) / knee)


def events_from_frames(L, t, C, Lref=None):
    """Events from log frames L (K, H, W) at times t (K,), with log intensity assumed linear in time between frames.
    Each pixel fires when L moves C from its memorised level Lref (eq-event); the level then moves by C.
    Returns x, y, t, p (sorted by time within each frame interval) and the final Lref.
    Lref starts at L[0] unless given."""
    Lref = L[0].astype(float).copy() if Lref is None else Lref.copy()
    out = []
    for k in range(len(L) - 1):
        L0, L1 = L[k].astype(float), L[k + 1].astype(float)
        d = L1 - Lref
        # a pixel back at an earlier value sits an exact multiple of C from Lref; without the 1e-9 the rounding of
        # Lref +- m C decides whether that event fires now or one interval late (chapter 27 check E2, ledger.md)
        n = np.floor(np.abs(d) / C + 1e-9).astype(int)
        ys, xs = np.nonzero(n)
        if len(ys):
            s = np.sign(d[ys, xs])
            m = n[ys, xs]
            rep = np.repeat(np.arange(len(ys)), m)
            j = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + 1          # 1..m within each pixel
            level = Lref[ys, xs][rep] + s[rep] * j * C
            a, b = L0[ys, xs][rep], L1[ys, xs][rep]
            # crossing time on the linear ramp; b == a only for a tie left by rounding, which fires at t[k]
            tt = t[k] + (level - a) / np.where(b == a, 1.0, b - a) * (t[k + 1] - t[k])
            o = np.argsort(tt, kind="stable")
            out.append((xs[rep][o], ys[rep][o], tt[o], s[rep][o].astype(int)))
            Lref[ys, xs] += s * m * C
    if not out:
        z = np.zeros(0)
        return z.astype(int), z.astype(int), z, z.astype(int), Lref
    x, y, tt, p = (np.concatenate(c) for c in zip(*out))
    return x, y, tt, p, Lref
