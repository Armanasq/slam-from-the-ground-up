"""Chapter 19 checks of slamkit.preint against answers that do not come from its recursion: hand-derived covariances for
a body that does not turn, Forster et al.'s batch sums (eqs. 42-43) built as one linear map, scipy's rotations,
central differences, and slamkit.imu's world-frame integration."""
import numpy as np
from scipy.spatial.transform import Rotation
from slamkit import imu, lie, preint

rng = np.random.default_rng(19)
DT, SG, SA = 0.005, 1.7e-4, 2.0e-3


def test_no_rotation_closed_form():
    # w = b_g exactly, constant specific force a: Delta R = I, Delta v = a T, Delta p = a T^2 / 2, and by hand
    # Sigma_phiphi = sg^2 T I, Sigma_vv = sa^2 T I + sg^2 dt^3 M2 (|a|^2 I - a a^T) with M2 = sum_{k,k'<n} min(k, k')
    # = (n-1) n (2n-1) / 6, Sigma_phiv = sg^2 dt^2 n (n-1) / 2 [a]x
    n, a, bg, ba = 80, np.array([0.3, -9.7, 1.2]), np.array([0.01, -0.02, 0.03]), np.array([0.1, 0.0, -0.2])
    p = preint.preintegrate(np.tile(bg, (n, 1)), np.tile(a + ba, (n, 1)), DT, bg, ba, noise=(SG, SA))
    T = n * DT
    assert np.allclose(p.dR, np.eye(3), atol=1e-15)
    assert np.allclose(p.dv, a * T, atol=1e-13) and np.allclose(p.dp, a * T ** 2 / 2, atol=1e-13)
    S = p.cov
    M2 = (n - 1) * n * (2 * n - 1) / 6
    assert np.allclose(S[:3, :3], SG ** 2 * T * np.eye(3), rtol=1e-12, atol=0)
    Svv = SA ** 2 * T * np.eye(3) + SG ** 2 * DT ** 3 * M2 * (a @ a * np.eye(3) - np.outer(a, a))
    assert np.allclose(S[3:6, 3:6], Svv, rtol=1e-12, atol=1e-22)
    assert np.allclose(S[:3, 3:6], SG ** 2 * DT ** 2 * n * (n - 1) / 2 * lie.hat(a), rtol=1e-12, atol=1e-22)


def test_accelerometer_only_position():
    # sigma_g = 0: Sigma_pp = sa^2 (T^3/3 - T dt^2/12) I and Sigma_vp = sa^2 T^2 / 2 I, from sum (m + 1/2)^2 and sum (m + 1/2)
    n = 60
    p = preint.preintegrate(rng.normal(0, 1, (n, 3)), rng.normal(0, 5, (n, 3)), DT, np.zeros(3), np.zeros(3), noise=(0.0, SA))
    T = n * DT
    assert np.allclose(p.cov[6:9, 6:9], SA ** 2 * (T ** 3 / 3 - T * DT ** 2 / 12) * np.eye(3), rtol=1e-12, atol=1e-20)
    assert np.allclose(p.cov[3:6, 6:9], SA ** 2 * T ** 2 / 2 * np.eye(3), rtol=1e-12, atol=1e-20)


def test_recursion_equals_batch_sums():
    # Forster eqs. (42)-(43) written as one linear map G from all 6n sample noises to (phi, v, p); cov = G Q G^T
    n = 40
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([9.8, 0, 0], 2.0, (n, 3))
    p = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    Rk = [np.eye(3)]
    for k in range(n):
        Rk.append(Rk[-1] @ lie.exp_so3(w[k] * DT))
    G = np.zeros((9, 6 * n))
    dphi = np.zeros((n + 1, 3, 6 * n))                 # d(delta phi_ik)/d(noise)
    for k in range(n + 1):
        for m in range(k):                             # delta phi_ik = sum_m R_{m+1,k}^T Jr_m eta_m dt
            dphi[k, :, 6 * m:6 * m + 3] = (Rk[m + 1].T @ Rk[k]).T @ lie.jr_so3(w[m] * DT) * DT
    dv = np.zeros((n + 1, 3, 6 * n))
    for k in range(n):
        A = Rk[k] @ lie.hat(f[k])
        dv[k + 1] = dv[k] - A @ dphi[k] * DT
        dv[k + 1][:, 6 * k + 3:6 * k + 6] += Rk[k] * DT
        G[6:9] += dv[k] * DT - 0.5 * A @ dphi[k] * DT ** 2
        G[6:9, 6 * k + 3:6 * k + 6] += 0.5 * Rk[k] * DT ** 2
    G[:3], G[3:6] = dphi[n], dv[n]
    Q = np.kron(np.eye(n), np.diag([SG ** 2 / DT] * 3 + [SA ** 2 / DT] * 3))
    S = G @ Q @ G.T
    assert np.allclose(p.cov, S, rtol=1e-10, atol=1e-12 * np.abs(S).max())


def test_constant_rate_rotation_is_exact():
    w = np.array([0.4, -1.1, 0.7])
    p = preint.preintegrate(np.tile(w, (100, 1)), np.zeros((100, 3)), DT, np.zeros(3), np.zeros(3))
    assert np.allclose(p.dR, Rotation.from_rotvec(w * 0.5).as_matrix(), atol=1e-13)


def test_bias_jacobians_against_central_differences():
    n = 50
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([9.8, 0, 0], 2.0, (n, 3))
    bg, ba = np.array([0.02, -0.05, 0.08]), np.array([0.1, -0.2, 0.05])
    p = preint.preintegrate(w, f, DT, bg, ba)
    so3 = (lambda X, d: X + d, lambda Y, Y0: lie.log_so3(Y0.T @ Y))
    eu = (lambda X, d: X + d, lambda Y, Y0: Y - Y0)
    num = lambda fn, X, pm: lie.numdiff(fn, X, pm[0], pm[1], 3)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dR, bg, so3), p.dR_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dv, bg, eu), p.dv_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, b, ba).dp, bg, eu), p.dp_dbg, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, bg, b).dv, ba, eu), p.dv_dba, atol=1e-8)
    assert np.allclose(num(lambda b: preint.preintegrate(w, f, DT, bg, b).dp, ba, eu), p.dp_dba, atol=1e-8)


def test_predict_equals_world_frame_integration_and_residual_is_zero():
    n = 70
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([0, 0, 9.8], 2.0, (n, 3))
    bg, ba = np.array([0.02, -0.05, 0.08]), np.array([0.1, -0.2, 0.05])
    R0, v0, p0 = Rotation.random(random_state=3).as_matrix(), np.array([0.5, -1.0, 0.2]), np.array([1.0, 2.0, 3.0])
    Rs, vs, ps = imu.strapdown(R0, v0, p0, w, f, DT, bg=bg, ba=ba)
    pim = preint.preintegrate(w, f, DT, bg, ba)
    Rj, vj, pj = preint.predict(R0, v0, p0, pim, bg, ba)
    assert np.allclose(Rj, Rs[-1], atol=1e-12) and np.allclose(vj, vs[-1], atol=1e-12) and np.allclose(pj, ps[-1], atol=1e-12)
    assert np.abs(preint.residual(R0, v0, p0, Rj, vj, pj, pim, bg, ba)).max() < 1e-12


def test_walk_extends_without_changing_the_9x9_block():
    n = 30
    w, f = rng.normal(0, 1.0, (n, 3)), rng.normal([9.8, 0, 0], 2.0, (n, 3))
    p9 = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA))
    p15 = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA), walk=(0.0, 0.0))
    assert np.allclose(p15.cov[:9, :9], p9.cov, rtol=1e-13, atol=0) and np.abs(p15.cov[9:]).max() == 0
    pw = preint.preintegrate(w, f, DT, np.zeros(3), np.zeros(3), noise=(SG, SA), walk=(2e-5, 3e-3))
    assert np.allclose(pw.cov[9:12, 9:12], (2e-5) ** 2 * n * DT * np.eye(3))
    assert np.all(np.linalg.eigvalsh(pw.cov[:9, :9] - p9.cov) > -1e-20)   # a drifting bias only adds uncertainty
