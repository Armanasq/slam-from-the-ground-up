"""Chapter 27 from scratch: a radar's velocity from one scan, and image
motion from events. Run it: python scratch.py"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

SIZE = 64  # the event camera has 64 by 64 pixels
C = 0.2  # contrast threshold, in log intensity
NOISE = 0.1, np.radians(0.6), np.radians(0.8)  # Doppler, azimuth, elevation


def ray(az, el):
    """Unit rays (n, 3), x forward, and their derivatives by az and el."""
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    return (np.c_[ce * ca, ce * sa, se], np.c_[-ce * sa, ce * ca, 0 * az],
            np.c_[-se * ca, -se * sa, ce])


def scan(v, rng, n=300, bus=0.0, bus_v=(6.0, 0, 0), noise=NOISE):
    """One scan of a radar that moves with v. A share of the returns, bus,
    comes from an object with velocity bus_v. Returns the measured
    angles, the radial speeds and which returns are static."""
    az = rng.uniform(-0.7, 0.7, n)
    el = rng.uniform(-0.25, 0.25, n)
    static = np.arange(n) >= bus * n
    relative = np.where(static[:, None], 0, bus_v) - v
    vr = (ray(az, el)[0] * relative).sum(1) + rng.normal(0, noise[0], n)
    return (az + rng.normal(0, noise[1], n),
            el + rng.normal(0, noise[2], n), vr, static)


def velocity(U, vr):
    """The sensor's velocity from rays (n, d) to static points."""
    return np.linalg.lstsq(-U, vr, rcond=None)[0]


def ransac(U, vr, rng, gate=0.5, tries=100):
    """The velocity that most returns agree with, and those returns."""
    best = np.zeros(len(U), bool)
    for _ in range(tries):
        i = rng.choice(len(U), U.shape[1], replace=False)
        ok = np.abs(vr + U @ velocity(U[i], vr[i])) < gate
        if ok.sum() > best.sum():
            best = ok
    return velocity(U[best], vr[best]), best


def near(U, vr, guess, gate=1.0):
    """The velocity from the returns that fit a prediction, and those.
    lstsq answers zero when it has no equation, so that case is nan."""
    ok = np.abs(vr + U @ guess) < gate
    v = velocity(U[ok], vr[ok]) if ok.sum() >= 3 else np.full(3, np.nan)
    return v, ok


def covariance(az, el, v, noise=NOISE):
    """Covariance of velocity() for noise in the Doppler and the angles."""
    U, Ua, Ue = ray(az, el)
    s2 = noise[0] ** 2 + (Ua @ v * noise[1]) ** 2 + (Ue @ v * noise[2]) ** 2
    A = np.linalg.inv(U.T @ U)
    return A @ (U.T * s2) @ U @ A


def fire(L, t, C=C):
    """Events (x, y, t, polarity) from log images L (k, h, w) at times t.
    Between two images the log intensity is a straight line."""
    ref, out = L[0].copy(), []
    for k in range(1, len(L)):
        d = L[k] - ref
        n = np.floor(np.abs(d) / C + 1e-9).astype(int)
        for m in range(1, n.max() + 1):
            y, x = np.nonzero(n >= m)
            p = np.sign(d[y, x])
            level = ref[y, x] + m * p * C
            before = L[k - 1][y, x]
            a = (level - before) / (L[k][y, x] - before)
            out.append(np.c_[x, y, t[k - 1] + a * (t[k] - t[k - 1]), p])
        ref += np.sign(d) * n * C
    E = np.concatenate(out)
    return E[np.argsort(E[:, 2])]


def film(v, seconds=0.4, steps=60, seed=0):
    """A random texture that moves with v, in pixels per second."""
    rng = np.random.default_rng(seed)
    big = gaussian_filter(rng.normal(size=(2 * SIZE, 2 * SIZE)), 2)
    big = big / big.std() * 0.5
    y, x = np.mgrid[:SIZE, :SIZE] + SIZE // 2.0
    t = np.linspace(0, seconds, steps)
    return np.array([map_coordinates(big, [y - v[1] * s, x - v[0] * s],
                                     order=1) for s in t]), t


def warp(E, v, zoom=0.0):
    """Move every event back to time 0 along a flow of v, and shrink the
    picture about its centre at the rate zoom, per second."""
    r = E[:, :2] - E[:, 2:3] * np.asarray(v) - SIZE / 2
    return r * np.exp(-zoom * E[:, 2:3]) + SIZE / 2


def image(XY, p, pad=16):
    """Sum the polarities p at the places XY. Every event is shared
    between its four pixels, so that the sum is smooth in XY. The image
    is wider than the sensor by pad on each side."""
    n = SIZE + 2 * pad
    XY = XY + pad
    ok = ((XY >= 0) & (XY < n - 1)).all(1)
    i = np.floor(XY[ok]).astype(int)
    a, b = (XY[ok] - i).T
    out = np.zeros(n * n)
    for dx, dy, w in [(0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)),
                      (0, 1, (1 - a) * b), (1, 1, a * b)]:
        k = (i[:, 1] + dy) * n + i[:, 0] + dx
        out += np.bincount(k, w * p[ok], n * n)
    return out.reshape(n, n)


def contrast(E, v, zoom=0.0):
    """The variance of the image of the warped events."""
    return gaussian_filter(image(warp(E, v, zoom), E[:, 3]), 2).var()


def flow(E, spread=True, reach=60, step=10):
    """The motion that makes the sharpest image: a grid, then a search
    from its best point. spread puts each event at a random place in its
    pixel instead of at the centre."""
    if spread:
        rng = np.random.default_rng(0)
        E = E + np.c_[rng.uniform(-0.5, 0.5, (len(E), 2)), 0 * E[:, 2:]]
    g = np.arange(-reach, reach + 1, step)
    best = max(((x, y) for x in g for y in g), key=lambda v: contrast(E, v))
    return minimize(lambda v: -contrast(E, v), best, method="Nelder-Mead",
                    options={"xatol": 0.01, "fatol": 1e-12}).x


def patient_flow(E, travel=5):
    """Start with the first 1000 events and double the slice until the
    image has moved by `travel` pixels in it. Returns motion and count."""
    n = 1000
    while True:
        v, last = flow(E[:n]), E[min(n, len(E)) - 1, 2]
        if np.hypot(*v) * last > travel or n >= len(E):
            return v, min(n, len(E))
        n *= 2


def test_velocity_by_hand():
    az = np.radians([0, 30, -30])
    v = velocity(np.c_[np.cos(az), np.sin(az)], [-7.95, -7.22, -6.65])
    np.testing.assert_allclose(v, [7.985, 0.570], atol=1e-3)


def test_ransac_drops_the_bus():
    v = np.array([10, 0.5, 0])
    az, el, vr, static = scan(v, np.random.default_rng(0), bus=0.3,
                              noise=(0, 0, 0))
    out, ok = ransac(ray(az, el)[0], vr, np.random.default_rng(0))
    np.testing.assert_allclose(out, v, atol=1e-9)
    assert np.array_equal(ok, static)


def test_covariance_against_monte_carlo():
    v, rng = np.array([10, 0.5, 0]), np.random.default_rng(0)
    out, model = [], []
    for _ in range(3000):
        az, el, vr, _ = scan(v, rng)
        out.append(velocity(ray(az, el)[0], vr))
        model.append(covariance(az, el, v))
    sd = np.sqrt(np.diag(np.mean(model, 0)))
    np.testing.assert_allclose(np.std(out, axis=0), sd, rtol=0.05)


def test_events_by_hand():
    # one pixel, one second per step; 0.6 is an exact multiple of C
    L = np.array([0, 0.6, 0.1, 0.5]).reshape(4, 1, 1)
    E = fire(L, np.arange(4))
    np.testing.assert_allclose(E[:, 2], [1 / 3, 2 / 3, 1, 1.4, 1.8, 2.75])
    np.testing.assert_allclose(E[:, 3], [1, 1, 1, -1, -1, 1])


def test_events_rebuild_the_image():
    L, t = film([30, -20])
    x, y, _, p = fire(L, t).T
    total = np.zeros((SIZE, SIZE))
    np.add.at(total, (y.astype(int), x.astype(int)), p * C)
    assert np.abs(L[-1] - L[0] - total).max() < C


def test_image_keeps_the_events():
    out = image(np.array([[10.25, 20.5], [-3, 5]]), np.array([1, -1]), 4)
    np.testing.assert_allclose(out[24, 14:16], [0.375, 0.125])
    np.testing.assert_allclose(out[25, 14:16], [0.375, 0.125])
    assert out[9, 1] == -1 and np.isclose(np.abs(out).sum(), 2)


def test_flow_of_a_known_motion():
    for v in ([30, -20], [-25, 5]):
        # 1 pixel per second for 0.4 s is less than half a pixel
        np.testing.assert_allclose(flow(fire(*film(v))), v, atol=1)


def main():
    v, rng = np.array([10, 0.5, 0]), np.random.default_rng(0)
    for bus in (0, 0.3, 0.6):
        az, el, vr, _ = scan(v, rng, bus=bus)
        U = ray(az, el)[0]
        out, ok = ransac(U, vr, rng)
        print(f"bus {bus:3.0%}: all returns {velocity(U, vr)[0]:5.2f} m/s, "
              f"RANSAC {out[0]:5.2f} m/s with {ok.sum()} of {len(ok)}")
    for guess in ([9.7, 0.5, 0], [8.5, 0.5, 0]):
        out, ok = near(U, vr, np.array(guess))
        print(f"bus 60%, predicted {guess[0]:4} m/s: {out[0]:5.2f} m/s "
              f"with {ok.sum()}")
    sd = np.sqrt(np.diag(covariance(az, el, v)))
    print("predicted sd forward, left, up:", sd.round(3), "m/s")

    true = np.array([30, -20])
    E = fire(*film(true))
    print("true flow", true, "                  spread         centred")
    for n in (len(E), 10000, 3000, 1000):
        a, b = flow(E[:n]), flow(E[:n], spread=False)
        print(f"first {n:5} events, {E[n - 1, 2]:.3f} s: {a[0]:6.1f} "
              f"{a[1]:6.1f}   {b[0]:6.1f} {b[1]:6.1f}")
    for seed in range(3):
        a, n = patient_flow(fire(*film(true, seed=seed)))
        print(f"patient, film {seed}: {n:5} events, "
              f"{a[0]:6.1f} {a[1]:6.1f}")
    count = E.copy()
    count[:, 3] = 1  # forget the polarity
    for name, F in (("polarity", E), ("count", count)):
        c = [contrast(F, true, zoom) for zoom in (0, 5, 20, 100)]
        print(f"contrast, {name:8} zoom 0, 5, 20, 100:", np.round(c, 1))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
