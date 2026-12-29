"""slamfoundry._native.window against its NumPy twin in slamfoundry.vio (with the closed-form IMU Jacobian, which is what the
kernel computes), on simulated windows with every special case planted, and against the simulator's exact truth.
Skipped where the kernel was not built. The Jacobian itself is checked against GTSAM in tests/test_vio.py."""
import numpy as np
import pytest

from slamfoundry import _native, imu as im, vio
from slamfoundry.lie import exp_so3

if _native.load("window") is None:
    pytest.skip("slamfoundry._native.window is not built (python setup.py build_ext --inplace) or is switched off",
                allow_module_level=True)


@pytest.fixture(autouse=True)
def asked_for(monkeypatch):
    monkeypatch.setenv("SLAMFOUNDRY_WINDOW_KERNEL", "1")            # off by default, and these tests are about it


def test_the_window_uses_the_kernel_only_when_asked(monkeypatch):
    assert vio._vio_window._kernel() is _native.load("window")
    for value in (None, "0"):
        monkeypatch.delenv("SLAMFOUNDRY_WINDOW_KERNEL", raising=False) if value is None else monkeypatch.setenv("SLAMFOUNDRY_WINDOW_KERNEL", value)
        assert vio._vio_window._kernel() is None


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.fixture(scope="module")
def sims():
    return {"noisy": vio.simulate(2.4, seed=3), "exact": vio.simulate(3.0, noise=None, sigma_px=0.0, walk=False, seed=4)}


def run(sim, imu=True, n=None, **kw):
    fr = [(sim.t[k], ids, z) for k, ids, z in sim.frames[:n]]
    return vio.run_window(fr, sim.cam, vio.sim_state(sim, 0), imu=(sim.t, sim.gyro, sim.acc) if imu else None, **kw)[1]


def window(sim, imu=True, n=8, seed=0):
    """A window of n keyframes off the optimum, with a prior, mono rows, outliers and points behind a camera."""
    rng = np.random.default_rng(seed)
    w = vio.Window(sim.cam, vio.Noise(), n_win=100, imu=imu, iters=0)
    for j, (k, ids, z) in enumerate(sim.frames[:n]):
        x = vio.sim_state(sim, k)
        x = vio.State(x.R @ exp_so3(rng.normal(0, 3e-3, 3)), *(a + rng.normal(0, 3e-3, 3) for a in x[1:]))
        z = z.copy()
        if j:
            z[rng.random(len(z)) < 0.3, 2] = np.nan
            z[rng.random(len(z)) < 0.1, 0] += 40.0                                  # beyond the Huber threshold
        pim = vio.imu_between(sim.t, sim.gyro, sim.acc, sim.t[sim.frames[j - 1][0]], sim.t[k], w.X[-1].bg - 0.02,
                              w.X[-1].ba + 0.1, vio.Noise()) if j and imu else None      # so the bias correction counts
        w.add(sim.t[k], ids, z, pim, x)
        if j == 0:
            w.set_prior([1e-3] * 6 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)
    for kk in list(w.L)[:5]:                                                         # behind the body, and beside it
        w.L[kk] = w.X[2].p - 2.0 * (w.L[kk] - w.X[2].p)
    w.prior = (w.prior[0], rng.normal(size=15), [vio.State(*(np.array(a) for a in vio.sim_state(sim, 0)))])
    return w


# Not one keyframe: the window never solves that, and landmarks seen once leave S by a full cancellation, where two orders
# of the same sums differ by 4e-12 (each is 2e-12 from the sum in extended precision).
CASES = [(True, 8), (True, 2), (False, 8)]


@pytest.mark.parametrize("lam, fej", [(0.0, False), (1e-2, False), (1e3, False), (1e-2, True), (1e3, True)])
@pytest.mark.parametrize("imu, n", CASES)
def test_one_linearisation_and_one_step_equal_numpy(sims, monkeypatch, imu, n, lam, fej):
    monkeypatch.setattr(vio, "_imu_jac", vio._imu_jac_exact)
    w = window(sims["noisy"], imu, max(n, 3))
    w.fej = fej
    if n < 3:                                                                       # drop keyframes, keep the landmarks
        w.X, w.t, w.pims, w.obs = w.X[:n], w.t[:n], w.pims[:n], w.obs[:n]
    f = vio._Flat(w, _native.load("window"))
    (S, b, c, el), (S0, b0, c0, el0) = f._reduced(lam), w._reduced(lam)
    assert rel(S, S0) < 1e-12 and rel(b, b0) < 1e-12 and abs(c - c0) < 1e-12 * c0
    d = np.sqrt(np.diag(S0))                                                         # each entry on its own scale
    assert (np.abs(S - S0) / np.outer(d, d)).max() < 1e-12 and rel(b / d, b0 / d) < 1e-12
    assert np.array_equal(S, S.T)
    assert abs(f._cost() - w._cost()) < 1e-12 * w._cost()
    dx = np.random.default_rng(1).normal(0, 1e-3, len(b))
    (X, L), (X0, L0) = f._moved(dx, el), w._moved(dx, el0)
    assert rel(X, vio._pack(X0)) < 1e-14 and list(L0) == f.keys
    step0 = np.array([L0[kk] - w.L[kk] for kk in L0])
    assert rel(L - f.L, step0) < 1e-9                           # points behind every camera have ridge-only blocks


def test_the_planted_cases_are_there(sims):
    """The equality above means little unless the window holds what makes the two codes branch."""
    w = window(sims["noisy"])
    mono = behind = far = 0
    for (keys, z), x in zip(w.obs, w.X):
        m = np.array([kk in w.L for kk in keys])
        zh, Xc, _ = vio.project(w.cam, x.R, x.p, np.array([w.L[kk] for kk in keys[m]]))
        r = zh - z[m]
        mono += np.isnan(r[:, 2]).sum(); behind += (Xc[:, 2] < 0.1).sum()
        far += (np.linalg.norm(r[:, :2], axis=1) > 1.5).sum()
    assert mono > 20 and behind > 5 and far > 20


@pytest.mark.parametrize("fej", [False, True])
@pytest.mark.parametrize("imu", [True, False])
def test_marginalisation_equals_numpy(sims, monkeypatch, imu, fej):
    """With first estimates the prior stays where it was made, 3e-3 rad and m from the estimate, and lone mono points are eliminated without a ridge."""
    monkeypatch.setattr(vio, "_imu_jac", vio._imu_jac_exact)
    a, b = window(sims["noisy"], imu), window(sims["noisy"], imu)
    a.fej = b.fej = fej
    first = b.prior[2][0].p
    a.marginalize()
    with _native.off():
        b.marginalize()
    assert rel(a.prior[0], b.prior[0]) < 1e-11 and rel(a.prior[1], b.prior[1]) < 1e-11         # after a 15 x 15 inverse
    if fej:
        assert np.abs(first - b.out[0][1].p).max() > 1e-4
    assert a.key == b.key and list(a.L) == list(b.L) and len(a.X) == len(b.X)


def test_noise_free_window_stays_at_the_truth(sims):
    """Known answer: the simulator's exact states. Exact data started at the truth has zero cost there."""
    sim = sims["exact"]
    X = run(sim)
    assert len(X) > 20
    assert max(np.abs(x.p - sim.p[k]).max() for x, (k, _, _) in zip(X, sim.frames)) < 1e-8


@pytest.mark.parametrize("imu", [True, False])
def test_the_run_lands_where_numpy_lands(sims, imu):
    """The bar of the plan: at most 1 % of the run's error, here against the central-difference window."""
    if not imu:
        pytest.importorskip("cv2", reason="without an IMU the window starts a pose with OpenCV (the extra `labs`)")
    sim = sims["noisy"]
    p = np.array([x.p for x in run(sim, imu)])
    with _native.off():
        q = np.array([x.p for x in run(sim, imu)])
    ref = np.array([sim.p[k] for k, _, _ in sim.frames])
    err = np.sqrt(np.mean(np.sum((q - ref) ** 2, 1)))
    assert np.linalg.norm(p - q, axis=1).max() < 0.01 * err


def test_empty_and_strided_input(sims):
    k = _native.load("window")
    f = vio._Flat(window(sims["noisy"]), k)
    x, l, kf, lm, z, at, pim, walk, *cam = f.args()
    ref = k.reduce(*f.args())
    wide = np.repeat(z, 2, 0)[::2], np.asfortranarray(x), np.repeat(kf, 2)[::2]
    got = k.reduce(wide[1], l, wide[2], lm, wide[0], at, pim, walk, *cam)
    assert all(np.array_equal(a, b) for a, b in zip(got, ref))
    none = np.zeros(0, int)
    S, b, c, l0, Y = k.reduce(x, np.zeros((0, 3)), none, none, np.zeros((0, 3)), none, np.zeros((0, 148)), walk, *cam)
    assert S.shape == (120, 120) and not S.any() and not b.any() and c == 0 and l0.shape == (0, 3) and Y.shape == (0, 3, 48)
    assert k.cost(x[:0], l, none, none, z[:0], none, pim[:0], walk, *cam) == 0


def test_a_nan_pixel_shows_in_the_cost_as_in_numpy(sims):
    w = window(sims["noisy"])
    c0 = w._cost()
    w.obs[3][1][:, 0] = np.nan
    f = vio._Flat(w, _native.load("window"))
    assert np.isfinite(c0) and np.isnan(w._cost()) and np.isnan(f._cost()) and np.isnan(f._reduced()[2])


def test_bad_input_is_refused(sims):
    k = _native.load("window")
    args = list(vio._Flat(window(sims["noisy"]), k).args())
    bad = {0: [args[0][:, :20], args[0][0], args[0][:3]], 1: [args[1][:, :2], args[1][:4]],
           2: [args[2] + 8, args[2] - 1, args[2][:-1]], 3: [args[3] + len(args[1]), args[3] - len(args[1]), args[3][:-1]],
           4: [args[4][:, :2], args[4][:-1]], 5: [args[5] + 1, args[5] - 1, args[5][:-1]], 6: [args[6][:, :147], args[6][:-1]],
           7: [args[7][:5]], 8: [np.eye(4)], 9: [np.eye(3)]}
    for i, values in bad.items():
        for v in values:
            for f in (k.reduce, k.cost):
                with pytest.raises(ValueError):
                    f(*args[:i], v, *args[i + 1:])
    for v in (args[0][:-1], args[0][:, :20], args[0][0]):
        with pytest.raises(ValueError):
            k.reduce(*args, x_jac=v)
    with pytest.raises(TypeError):
        k.cost(*args[:2], args[2].astype(float), *args[3:])


def test_gravity_is_slamfoundrys():
    """The kernel holds its own copy of the constant: a body at rest that feels +g for one second."""
    x = np.zeros((2, 21)); x[:, [0, 4, 8]] = 1
    pim = np.zeros((1, 148)); pim[0, [0, 4, 8]] = 1
    pim[0, 11], pim[0, 14], pim[0, 15] = im.GRAVITY, 0.5 * im.GRAVITY, 1.0
    pim[0, 67:] = np.eye(9).ravel()
    no = np.zeros(0, int)
    args = (x, np.zeros((0, 3)), no, no, np.zeros((0, 3)), np.array([0]), pim, np.ones(6), np.eye(3), np.eye(4), 0.1, 1.0, 1.5)
    assert _native.load("window").cost(*args) < 1e-28
