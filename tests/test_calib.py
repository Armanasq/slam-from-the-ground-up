"""slamkit.calib against answers that do not come from slamkit.calib: closed-form rotations, hand-computed pixel
shifts, central differences, an explicit matrix inverse, and simulations with exact truth."""
import numpy as np
from slamkit import calib
from slamkit.lie import exp_so3, log_so3


def test_gyro_delta_constant_rate_is_exp():
    t = np.arange(0, 2.0, 0.005)
    w = np.array([0.3, -0.7, 1.1])
    gyro = np.tile(w, (len(t), 1))
    ta, tb = np.array([0.1234, 0.5]), np.array([0.2271, 1.3333])
    D = calib.gyro_delta(t, gyro, ta, tb, np.zeros(3))
    for k in range(2):
        assert np.abs(D[k] - exp_so3(w * (tb[k] - ta[k]))).max() < 1e-12


def test_gyro_delta_piecewise_by_hand():
    t = np.array([0.0, 0.01, 0.02, 0.03])
    gyro = np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0], [0, 0, 0]])
    D = calib.gyro_delta(t, gyro, np.array([0.004]), np.array([0.025]), np.zeros(3))[0]
    hand = exp_so3([0.006, 0, 0]) @ exp_so3([0, 0.02, 0]) @ exp_so3([0, 0, 0.015])
    assert np.abs(D - hand).max() < 1e-14


def test_worked_example_ten_ms_at_one_rad_per_s():
    K = np.array([[436.0, 0, 360.0], [0, 436.0, 250.0], [0, 0, 1]])
    X = np.array([0.0, 0.0, 4.0])
    z0, J = calib.project_td(K, np.eye(3), np.zeros(3), np.array([0, 1.0, 0]), np.zeros(3), X, 0.0)
    z1, _ = calib.project_td(K, np.eye(3), np.zeros(3), np.array([0, 1.0, 0]), np.zeros(3), X, 0.01)
    assert abs(J[0] * 0.01 + 4.36) < 1e-9                          # f w t_d, the camera turns right, points go left
    assert abs((z1[0] - z0[0]) + 436.0 * np.tan(0.01)) < 1e-9     # exact: f tan(w t_d)


def test_pixel_jacobian_central_differences():
    rng = np.random.default_rng(3)
    K = np.array([[450.0, 0, 370.0], [0, 455.0, 245.0], [0, 0, 1]])
    for _ in range(20):
        R, p = exp_so3(rng.normal(0, 0.5, 3)), rng.normal(0, 1, 3)
        X = p + R @ np.r_[rng.uniform(-1, 1, 2), rng.uniform(2, 6)]
        w, v, td = rng.normal(0, 0.7, 3), rng.normal(0, 0.5, 3), rng.uniform(-0.03, 0.03)
        _, J = calib.project_td(K, R, p, w, v, X, td)
        h = 1e-6
        num = (calib.project_td(K, R, p, w, v, X, td + h)[0] - calib.project_td(K, R, p, w, v, X, td - h)[0]) / (2 * h)
        assert np.linalg.norm(J - num) <= 1e-6 * np.linalg.norm(J)


def test_marginal_info_is_inverse_of_covariance_block():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(7, 7))
    info = A @ A.T + np.eye(7)
    idx = [1, 2, 3]
    assert np.abs(calib.marginal_info(info, idx) - np.linalg.inv(np.linalg.inv(info)[np.ix_(idx, idx)])).max() < 1e-9


def test_noise_free_simulation_recovers_offset_rotation_and_bias():
    R_BC = exp_so3([0.3, -1.2, 2.0])
    om = lambda t: np.array([0.4 * np.sin(0.9 * t), 0.3 * np.cos(0.6 * t), 0.2 + 0.2 * np.sin(1.3 * t)])
    bg = np.array([0.01, 0.0, -0.02])
    imu, tc, Rc = calib.simulate_rotation(om, 12, R_BC, td=-0.0071, bg=bg)
    o = calib.calibrate_rotation(tc, Rc, imu, exp_so3([0.02, 0.0, -0.03]) @ R_BC)
    assert abs(o["td"] + 0.0071) < 1e-9
    assert np.linalg.norm(log_so3(o["R_BC"].T @ R_BC)) < 1e-9
    assert np.abs(o["bg"] - bg).max() < 1e-9
