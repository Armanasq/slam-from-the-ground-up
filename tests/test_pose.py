"""Chapter 01 checks. The reference is scipy.spatial.transform, an implementation independent of slamfoundry."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from slamfoundry import pose

rng = np.random.default_rng(1)
RV = np.vstack([Rotation.random(200, random_state=2).as_rotvec(),
                [[1e-10, 0, 0], [0, 0, 0], [0, np.pi - 1e-9, 0], [np.pi, 0, 0], [0, 0, -np.pi + 1e-7]]])


def test_rodrigues_against_scipy():
    for w in RV:
        assert np.allclose(pose.rotvec_to_R(w), Rotation.from_rotvec(w).as_matrix(), atol=1e-12)


def test_log_is_inverse_of_exp_including_near_pi():
    for w in RV:
        R = pose.rotvec_to_R(w)
        assert np.allclose(pose.rotvec_to_R(pose.R_to_rotvec(R)), R, atol=1e-7), w


def test_quaternion_against_scipy_scalar_last():
    for q in Rotation.random(200, random_state=3).as_quat():      # scipy: (x, y, z, w)
        R = Rotation.from_quat(q).as_matrix()
        assert np.allclose(pose.quat_to_R([q[3], *q[:3]]), R, atol=1e-12)
        qw = pose.R_to_quat(R)
        ref = np.array([q[3], *q[:3]]) * np.sign(q[3])
        assert np.allclose(qw, ref, atol=1e-12)


def test_euler_zyx_against_scipy_intrinsic():
    for ypr in rng.uniform([-np.pi, -np.pi / 2 + 1e-3, -np.pi], [np.pi, np.pi / 2 - 1e-3, np.pi], (200, 3)):
        R = pose.euler_zyx_to_R(*ypr)
        assert np.allclose(R, Rotation.from_euler("ZYX", ypr).as_matrix(), atol=1e-12)
        assert np.allclose(pose.R_to_euler_zyx(R), ypr, atol=1e-9)


def test_gimbal_lock_returns_a_valid_decomposition():
    R = pose.euler_zyx_to_R(0.7, np.pi / 2, 0.3)
    assert np.allclose(pose.euler_zyx_to_R(*pose.R_to_euler_zyx(R)), R, atol=1e-9)


def test_inverse_and_composition():
    T = np.array([pose.make_T(Rotation.random(random_state=i).as_matrix(), rng.normal(size=3)) for i in range(50)])
    assert np.allclose(T @ pose.inv_T(T), np.eye(4), atol=1e-12)
    p = rng.normal(size=(10, 3))
    assert np.allclose(pose.transform(T[0] @ T[1], p), pose.transform(T[0], pose.transform(T[1], p)))


def test_rotation_angle_is_accurate_at_small_and_large_angles():
    for th in [1e-12, 1e-8, 1.7e-4, 0.5, np.pi - 1e-6, np.pi]:
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        R = Rotation.from_rotvec(th * a).as_matrix()
        assert abs(pose.rotation_angle(R) - th) <= 1e-15 + 1e-13 * th, th


def test_R_to_rotvec_is_accurate_just_below_pi():
    """Regression: the arccos version erred by up to 1.4e-4 rad near pi (chapter 03, check P1).
    Known answer: the generating rotation vector itself."""
    rng = np.random.default_rng(3)
    for d in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
        for _ in range(20):
            a = rng.normal(size=3); a /= np.linalg.norm(a)
            v = (np.pi - d) * a
            assert np.linalg.norm(pose.R_to_rotvec(pose.rotvec_to_R(v)) - v) < 1e-9



def test_single_vector_hat_is_batched_hat_bit_for_bit():
    """pose.hat builds one 3x3 directly (fix for the 25x speed regression of 87c2c54, half of chapter 07's time); chapter
    numbers need core.lie.hat's exact values."""
    from slamfoundry.core.lie import hat as hat_b
    ws = rng.normal(size=(2000, 3)) * rng.choice([1e-9, 1e-3, 1.0, 3.0], (2000, 1))
    assert all(np.array_equal(pose.hat(w), hat_b(w)) for w in np.r_[ws, np.zeros((1, 3))])


def test_make_T_refuses_what_is_no_rotation():
    """A scale of 1.1 gives |R R^T - I| = 1.1^2 - 1 = 0.21. A rotation typed with three decimals, one in float32 and the NaN of a pose
    that was not found are right uses."""
    R = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    for ok in (R, np.round(R, 3), R.astype(np.float32), np.full((3, 3), np.nan)):
        assert np.array_equal(pose.make_T(ok, [1, 2, 3])[:3, :3], ok, equal_nan=True)
    for bad, says in ((1.1 * R, "2.1e-01"), (np.diag([1.0, 1.0, -1.0]), "reflection"), (np.array([0.0, 0.0, 0.5]), "rotation matrix")):
        with pytest.raises(ValueError, match=says):
            pose.make_T(bad, np.zeros(3))
