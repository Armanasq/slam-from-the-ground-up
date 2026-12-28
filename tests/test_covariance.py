"""The covariances that go out with odometry: the conversions against sampling (the known answer is what the sampled errors do), one registration
against the scatter of many registrations of fresh noise, and lio.Odometry's gathering of the steps."""
from types import SimpleNamespace as State

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from slamfoundry import lio, preint
from slamfoundry.core.pose import carry_covariance, odometry_covariance, step_covariance, transform
from slamfoundry.estimation._vio_live import _carried

N = 200_000


def errors(rng, n, size=2e-3):
    """A covariance with every entry filled, and N samples of it."""
    A = rng.normal(size=(n, n)) * size
    P = A @ A.T + size ** 2 * np.eye(n)
    return P, rng.multivariate_normal(np.zeros(n), P, N)


def turned(R_true, R):
    """The rotation vector, in the world's axes, from R to R_true."""
    return Rot.from_matrix(R_true @ R.T).as_rotvec()


def close(sampled, said):
    """Two covariances, entry by entry, in units of the standard deviations."""
    s = np.sqrt(np.diag(said))
    assert np.abs((np.cov(sampled.T) - said) / np.outer(s, s)).max() < 0.02


def test_the_covariance_of_a_state_as_odometry_has_it():
    rng = np.random.default_rng(0)
    R, v = Rot.random(random_state=1).as_matrix(), np.array([3.0, -1.0, 0.5])
    P, e = errors(rng, 15)
    R_true = R @ Rot.from_rotvec(e[:, :3]).as_matrix()
    v_body = np.einsum("nji,nj->ni", R_true, v + e[:, 6:9])
    pose, twist, twist_cov = odometry_covariance(R, v, P)
    close(np.c_[e[:, 3:6], turned(R_true, R)], pose)
    close(v_body - R.T @ v, twist_cov)
    assert np.allclose(twist, R.T @ v)


def test_the_step_between_two_states_that_share_an_error():
    """The second pose's error less the first's, carried: what both share cancels, so a step is small where both poses are unsure."""
    rng = np.random.default_rng(1)
    a = State(R=Rot.random(random_state=2).as_matrix(), p=np.array([1.0, 2.0, 0.0]))
    b = State(R=Rot.random(random_state=3).as_matrix(), p=np.array([4.0, 1.0, 0.5]))
    P, e = errors(rng, 12)
    A = carry_covariance(np.eye(6), np.zeros(3))
    A[:3, 3:] = -np.array([[0, -0.5, -1.0], [0.5, 0, -3.0], [1.0, 3.0, 0]])     # -hat(b.p - a.p) = -hat((3, -1, 0.5))
    pose = lambda x, i: np.c_[e[:, i + 3:i + 6], turned(x.R @ Rot.from_rotvec(e[:, i:i + 3]).as_matrix(), x.R)]
    close(pose(b, 6) - pose(a, 0) @ A.T, step_covariance(a, b, P))
    # an error of the whole path as it lies, a turn t about a.p and a shift s: each body sees the turn in its own axes, and b is shifted by s + t x d
    shared = np.zeros((12, 6))
    shared[:3, :3], shared[3:6, 3:], shared[6:9, :3], shared[9:12, 3:] = a.R.T, np.eye(3), b.R.T, np.eye(3)
    shared[9:12, :3] = -np.array([[0, -0.5, -1.0], [0.5, 0, -3.0], [1.0, 3.0, 0]])
    assert np.abs(step_covariance(a, b, shared @ shared.T)).max() < 1e-12 < 1 < np.abs(shared @ shared.T).max()


def test_a_pose_carried_on_by_a_step():
    """By sampling: the pose is wrong by (rho, phi), the motion after it is right. The new pose's error is what carry_covariance says."""
    rng = np.random.default_rng(2)
    P, e = errors(rng, 6)
    d = np.array([5.0, -2.0, 1.0])
    moved = e[:, :3] + Rot.from_rotvec(e[:, 3:]).apply(d) - d
    close(np.c_[moved, e[:, 3:]], carry_covariance(P, d))


def test_the_covariance_of_a_state_carried_through_the_imu():
    """40000 states, biases and IMU samples that are wrong by what the covariance and the noise densities say, each preintegrated anew: their scatter at
    the end of 0.2 s, beside that of the states they started from, is the carried covariance."""
    rng, n, dt, m = np.random.default_rng(7), 40000, 0.005, 41
    sg, sa, walk = 2e-3, 3e-2, (2e-2, 3e-1)
    gyro = np.array([0.3, -0.5, 1.0]) + 0.1 * rng.standard_normal((m, 3))
    acc = np.array([0.5, 0.2, 9.81]) + rng.standard_normal((m, 3))
    bg, ba = np.array([0.01, -0.02, 0.005]), np.array([0.1, 0.05, -0.1])
    R, v, p = Rot.random(random_state=4).as_matrix(), np.array([2.0, -1.0, 0.3]), np.array([1.0, 2.0, 3.0])
    pim = preint.preintegrate(gyro, acc, dt, bg, ba, noise=(sg, sa))
    P, e = errors(rng, 15, 1e-3)
    e = e[:n]
    T = pim.dt
    end = preint.preintegrate(gyro - sg / np.sqrt(dt) * rng.standard_normal((n, m, 3)), acc - sa / np.sqrt(dt) * rng.standard_normal((n, m, 3)), dt,
                              bg + e[:, 9:12], ba + e[:, 12:15])
    R_end, v_end, p_end = preint.predict(R @ Rot.from_rotvec(e[:, :3]).as_matrix(), v + e[:, 6:9], p + e[:, 3:6], end, bg + e[:, 9:12], ba + e[:, 12:15])
    R_hat, v_hat, p_hat = preint.predict(R, v, p, pim, bg, ba)
    drift = e[:, 9:] + np.repeat(walk, 3) * np.sqrt(T) * rng.standard_normal((n, 6))
    close(np.c_[e, Rot.from_matrix(R_hat.T @ R_end).as_rotvec(), p_end - p_hat, v_end - v_hat, drift], _carried(P, R, pim, walk))


def room(rng, n, noise=0.0):
    """n points on each of the six walls of a room of 12 x 8 x 3 m."""
    P = []
    for axis, half in enumerate((6.0, 4.0, 1.5)):
        for side in -half, half:
            Q = rng.uniform(-1, 1, (n, 3)) * (6.0, 4.0, 1.5)
            Q[:, axis] = side
            P.append(Q)
    P = np.concatenate(P)
    return P + noise * rng.standard_normal(P.shape)


def transform_of(R):
    T = np.eye(4)
    T[:3, :3] = R
    return T


def test_one_registration_is_as_unsure_as_many_registrations_scatter():
    """A dense exact map and 200 fresh scans with 2 cm of noise: the scatter of the poses against the covariance of one of them, along and about every
    axis, within a factor of 1.5 in the standard deviation. It does not depend on how the sensor is mounted."""
    rng = np.random.default_rng(3)
    lmap = lio.LocalMap(voxel=0.1, per_voxel=1)
    lmap.add(room(rng, 40000), np.zeros(3))
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = Rot.from_euler("xz", (90, 20), degrees=True).as_matrix(), (0.5, -0.3, 0.1)      # the sensor on its side
    off, said = [], []
    for _ in range(200):
        scan = transform(np.linalg.inv(T0), room(rng, 150, 0.02))
        T, _ = lio.scan_to_map(scan, lmap, T0, 0.5, tol=1e-6)
        off.append(np.r_[T[:3, 3] - T0[:3, 3], turned(T[:3, :3], T0[:3, :3])])
        said.append(lio.registration_covariance(scan, T, lmap, 0.5))
    ratio = np.std(off, 0) / np.sqrt(np.diagonal(np.mean(said, 0)))
    print("scatter / said:", np.round(ratio, 2))
    assert (ratio > 1 / 1.5).all() and (ratio < 1.5).all()
    S = transform_of(Rot.from_euler("y", 90, degrees=True).as_matrix())      # the same points seen by a sensor mounted otherwise
    turned_scan, turned_T = transform(S.T, scan), T @ S
    assert np.allclose(lio.registration_covariance(turned_scan, turned_T, lmap, 0.5), said[-1], rtol=1e-8, atol=1e-14)
    assert lio.registration_covariance(room(rng, 1) + 100.0, T0, lmap, 0.5) is None


def test_the_odometry_gathers_the_steps_along_its_path():
    rng = np.random.default_rng(4)
    world = room(rng, 3000, 0.01)
    od, plain = lio.Odometry(0.25, 0.25, covariance=True), lio.Odometry(0.25, 0.25)
    for k in range(6):
        scan = world[rng.random(len(world)) < 0.5] - (0.2 * k, 0, 0)
        assert np.array_equal(od.step(scan), plain.step(scan))            # asking for it changes no pose
    assert not plain.cov and len(od.cov) == len(od.step_cov) == 6
    assert np.array_equal(od.cov[0], lio.FLOOR) and np.array_equal(od.pose_covariance(0), lio._scaled(lio.FLOOR, od.COV_SCALE))
    cov = lio.FLOOR
    for k in range(1, 6):
        cov = carry_covariance(cov, od.poses[k][:3, 3] - od.poses[k - 1][:3, 3]) + od.step_cov[k]
    assert np.allclose(od.cov[-1], cov, rtol=1e-12) and np.all(np.linalg.eigvalsh(od.cov[-1]) > 0)
    od.COV_SCALE = 4.0, 9.0                                               # position by 4, rotation by 9, in between by 6
    assert np.allclose(od.pose_covariance(), od.cov[-1] * np.outer([2, 2, 2, 3, 3, 3], [2, 2, 2, 3, 3, 3]))
    od.step(world[:100] + 50.0)                                           # nothing of it is where the map is
    assert np.array_equal(od.step_cov[-1], lio.UNSEEN) and od.pose_covariance()[0, 0] > 100


def test_the_covariance_grows_along_a_corridor_without_an_end():
    """Walls, floor and ceiling along x and nothing across it: the step along x is unsure by a metre, across it by millimetres."""
    rng = np.random.default_rng(6)
    od = lio.Odometry(0.25, 0.25, covariance=True)
    for _ in range(3):
        P = room(rng, 3000, 0.01)
        od.step(P[(np.abs(P[:, 0]) < 5.9) & (rng.random(len(P)) < 0.5)])
    assert len(od.weak[-1]) == 1 and abs(od.weak[-1][0, 0]) > 0.99
    sigma = np.sqrt(np.diag(od.step_cov[-1]))
    print("step sigma, m and rad:", np.round(sigma, 5))
    assert sigma[0] > 0.9 and sigma[1:3].max() < 0.01


def test_the_filter_says_its_covariance_as_odometry_has_it():
    Q = np.diag(np.repeat([1e-2, 1e-1, 1e-4, 1e-3], 3) ** 2)
    est = lio.LIO([0, 0, -9.81], Q, 1e-4 * np.eye(15), voxel_src=0.5, voxel_merge=0.25)
    world = room(np.random.default_rng(5), 500)
    est.step(world)
    pose, twist, cov = est.odometry()
    assert twist is None and cov is None and np.allclose(pose, 1e-4 * np.eye(6))
    est.step(world, np.tile([0.0, 0.0, 0.1], (20, 1)), np.tile([0.0, 0.0, 9.81], (20, 1)), 0.005)
    pose, twist, cov = est.odometry()
    R, _, v, bg, _ = est.x
    want, v_body, v_cov = odometry_covariance(R, v, est.P)
    assert np.array_equal(pose, want) and np.allclose(twist, np.r_[v_body, [0, 0, 0.1] - bg])
    assert np.array_equal(cov[:3, :3], v_cov) and np.allclose(cov[3:, 3:], Q[:3, :3] + est.P[9:12, 9:12]) and not cov[:3, 3:].any()
