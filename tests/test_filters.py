"""Chapter 04 checks of slamfoundry.filters. Known answers: the Gaussian conditional written out from the joint covariance
(Barfoot eq. 2.52b), numpy least squares on the stacked batch problem, Barfoot's closed-form moments of y = x^2
(eqs. 4.55, 4.56d), the floor/ceil property of systematic resampling, and central differences for every Jacobian."""
import numpy as np
from scipy.stats import chi2
from slamfoundry import filters as fl, pose

rng = np.random.default_rng(7)


def spd(n):
    A = rng.normal(size=(n, n))
    return A @ A.T + n * np.eye(n)


def test_kf_update_is_the_gaussian_conditional():
    n, m = 4, 2
    x, P, H, R = rng.normal(size=n), spd(n), rng.normal(size=(m, n)), spd(m)
    z = rng.normal(size=m)
    # joint of (x, z) and its conditional, written from the blocks
    Sxz, Szz = P @ H.T, H @ P @ H.T + R
    mu = x + Sxz @ np.linalg.inv(Szz) @ (z - H @ x)
    C = P - Sxz @ np.linalg.inv(Szz) @ Sxz.T
    for form in ("joseph", "short"):
        xu, Pu = fl.kf_update(x, P, z, H, R, form)
        assert np.allclose(xu, mu, atol=1e-12) and np.allclose(Pu, C, atol=1e-12)


def test_filter_last_state_equals_batch_least_squares():
    ch = fl.linear_chain(60, seed=3)
    x, P = ch["x0"], ch["P0"]
    for k, z in enumerate(ch["zs"]):
        if k > 0:
            x, P = fl.kf_predict(x, P, ch["F"], ch["Q"])
        x, P = fl.kf_update(x, P, z, ch["H"], ch["R"])
    A, b = fl.batch_chain(ch)
    xb = np.linalg.lstsq(A, b, rcond=None)[0]
    Pb = np.linalg.inv(A.T @ A)
    assert np.allclose(x, xb[-2:], atol=1e-10)
    assert np.allclose(P, Pb[-2:, -2:], atol=1e-12)


def test_information_filter_equals_kalman_filter():
    ch = fl.linear_chain(30, seed=1)
    x, P = ch["x0"], ch["P0"]
    Y = np.linalg.inv(P); eta = Y @ x
    for k, z in enumerate(ch["zs"]):
        if k > 0:
            x, P = fl.kf_predict(x, P, ch["F"], ch["Q"])
            eta, Y = fl.info_predict(eta, Y, ch["F"], ch["Q"])
        x, P = fl.kf_update(x, P, z, ch["H"], ch["R"])
        eta, Y = fl.info_update(eta, Y, z, ch["H"], ch["R"])
    assert np.allclose(np.linalg.solve(Y, eta), x, atol=1e-10) and np.allclose(np.linalg.inv(Y), P, atol=1e-12)


def test_unscented_transform_of_a_square():
    # Barfoot 2nd ed., section 4.2.7: x ~ N(5, 1.5^2), y = x^2; exact mean mu^2 + s^2 = 27.25, variance 4 mu^2 s^2 + 2 s^4
    X, w = fl.sigma_points(np.array([5.0]), np.array([[2.25]]), kappa=2.0)
    Y = X[:, 0] ** 2
    m = w @ Y
    assert abs(m - 27.25) < 1e-12 and abs(w @ (Y - m) ** 2 - 235.125) < 1e-9


def test_ess_and_systematic_resampling():
    assert np.isclose(fl.ess(np.ones(50)), 50) and np.isclose(fl.ess(np.eye(50)[3]), 1)
    w = rng.random(200) ** 4
    w /= w.sum()
    counts = np.bincount(fl.systematic_resample(w, rng), minlength=200)
    assert counts.sum() == 200
    assert np.all(counts >= np.floor(200 * w) - 1e-9) and np.all(counts <= np.ceil(200 * w) + 1e-9)


def test_nees_mean_is_the_dimension():
    P = spd(3)
    e = rng.multivariate_normal(np.zeros(3), P, size=200000)
    v = fl.nees(e, np.broadcast_to(P, (len(e), 3, 3)))
    assert abs(v.mean() - 3) < 0.03 and abs(np.mean(v > chi2.ppf(0.95, 3)) - 0.05) < 0.003


def _num_jac(f, x0, eps=1e-6):
    return np.array([(f(x0 + eps * d) - f(x0 - eps * d)) / (2 * eps) for d in np.eye(len(x0))]).T


def test_gravity_measurement_jacobian():
    R = pose.rotvec_to_R(rng.normal(size=3))
    g = np.array([0, 0, 9.81])
    J = _num_jac(lambda d: (R @ pose.rotvec_to_R(d)).T @ g, np.zeros(3))
    assert np.allclose(J, pose.hat(R.T @ g), atol=1e-6)


def test_attitude_error_propagation_jacobian():
    # true state = nominal (+) error; propagate both; the new error must be F times the old one, to first order
    R, bg, w, dt = pose.rotvec_to_R(rng.normal(size=3)), rng.normal(size=3) * 0.01, rng.normal(size=3), 0.005
    _, P0 = fl.att_predict(R, bg, np.zeros((9, 9)), w, dt, (0, 0, 0))
    F = np.eye(9)
    F[:3, :3] = pose.rotvec_to_R(-(w - bg) * dt); F[:3, 3:6] = -dt * np.eye(3)

    def new_err(d):
        Rt, bt = R @ pose.rotvec_to_R(d[:3]), bg + d[3:6]
        Rn, Rtn = R @ pose.rotvec_to_R((w - bg) * dt), Rt @ pose.rotvec_to_R((w - bt) * dt)
        return np.concatenate([pose.R_to_rotvec(Rn.T @ Rtn), d[3:]])

    J = _num_jac(new_err, np.zeros(9))
    assert np.allclose(J[:3, :3], F[:3, :3], atol=1e-6) and np.allclose(J[3:], F[3:], atol=1e-12)
    # The bias block: the exact one is -J_r(phi) dt = -dt (I - [phi]x / 2 + [phi]x^2 / 6 - ...); slamfoundry uses Sola's
    # Euler form -dt I (Sola 2017, p. 62). The first failure of this test measured that difference; it is |phi| dt / 2.
    phi = (w - bg) * dt
    K = pose.hat(phi)
    assert np.allclose(J[:3, 3:6], -dt * (np.eye(3) - K / 2 + K @ K / 6), rtol=0, atol=1e-9)
    assert np.abs(J[:3, 3:6] - F[:3, 3:6]).max() <= 0.5 * np.linalg.norm(phi) * dt * 1.01
    _, P1 = fl.att_predict(R, bg, np.eye(9), w, dt, (0, 0, 0))
    assert np.allclose(P1, F @ F.T, atol=1e-12)
