"""IMU models, strapdown integration and Allan deviation (chapter 18).

Measurement model, as in the SLAM Handbook eqs. 11.1 and 11.2 [@carlone2026handbook]:
    a_m = R_WB^T (a_W - g_W) + b_a + n_a        specific force in the body frame, m/s^2
    w_m = w_B + b_g + n_g                       angular rate of the body in the body frame, rad/s
with g_W = (0, 0, -GRAVITY) in a z-up world frame. Arrays of samples have shape (..., n, 3) so that several
windows can be integrated at once.
"""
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
    """One Euler step of eq. 11.12 of the SLAM Handbook, biases already removed from w and a.
    R (..., 3, 3) is R_WB, v and p are in the world frame, w and a are body-frame measurements."""
    acc_w = np.einsum("...ij,...j->...i", R, a) + np.array([0.0, 0.0, -g])   # eq-strapdown: R a + g_W
    p_new = p + v * dt + 0.5 * acc_w * dt ** 2
    v_new = v + acc_w * dt
    R_new = R @ so3_exp(w * dt)
    return R_new, v_new, p_new


def strapdown(R0, v0, p0, gyro, acc, dt, bg=0.0, ba=0.0, g=GRAVITY):
    """Integrate n samples from the state (R0, v0, p0). gyro, acc: (..., n, 3); bg, ba: (..., 3) or scalars.
    Returns R (..., n+1, 3, 3), v and p (..., n+1, 3); index k is the state after k samples."""
    gyro, acc = np.asarray(gyro, float), np.asarray(acc, float)
    n = gyro.shape[-2]
    w = gyro - (np.asarray(bg, float)[..., None, :] if np.ndim(bg) else bg)
    a = acc - (np.asarray(ba, float)[..., None, :] if np.ndim(ba) else ba)
    R, v, p = np.asarray(R0, float), np.asarray(v0, float), np.asarray(p0, float)
    Rs, vs, ps = [R], [v], [p]
    for k in range(n):
        R, v, p = strapdown_step(R, v, p, w[..., k, :], a[..., k, :], dt, g)
        Rs.append(R); vs.append(v); ps.append(p)
    return np.stack(Rs, -3), np.stack(vs, -2), np.stack(ps, -2)


def drift_prediction(t, bg_tilt, ba, g=GRAVITY):
    """Position error of a strapdown system with a constant gyro bias bg_tilt (rad/s, the component that tilts the
    gravity vector) and a constant accelerometer bias ba (m/s^2), for small angles and a body that does not rotate:
    returns (gyro part g bg t^3 / 6, accelerometer part ba t^2 / 2)."""
    t = np.asarray(t, float)
    return g * bg_tilt * t ** 3 / 6, ba * t ** 2 / 2            # eq-drift-gyro, eq-drift-acc
