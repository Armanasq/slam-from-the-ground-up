"""Chapter 21 from scratch: clock offset, rotation and lever arm between a
camera and an IMU, from camera poses alone. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# the truth that the solvers have to find
TD = 0.017  # s, image stamped t was taken at IMU time t + TD
R_BC = Rot.from_euler("zyx", [90, 5, -100], degrees=True)
T_BC = np.array([0.08, -0.03, 0.05])  # m
GYRO_BIAS = np.array([0.02, -0.01, 0.03])  # rad/s
ACC_BIAS = np.array([0.05, 0.08, -0.04])  # m/s^2
G = np.array([0, 0, -9.81])
GYRO, CAM = 2.4e-3, 5e-4  # rad/s per sample, rad per image
SPIN = 2.0  # rad/s, how fast the axis goes round in "cone"


def motion(kind, t):
    """Attitude R_WB and position p_WB of the body at the times t."""
    z = np.zeros_like(t)
    if kind == "free":
        e = np.c_[0.8 * np.sin(0.7 * t), 0.5 * np.sin(1.3 * t + 1)]
        R = Rot.from_euler("ZYX", np.c_[e, 0.6 * np.sin(1.7 * t)])
    elif kind == "axis":
        R = Rot.from_rotvec(np.c_[np.sin(t), z, z])
    else:  # body rate Rz(SPIN t) (0.8, 0, 0.3): it draws a cone
        R = Rot.from_rotvec(t[:, None] * [0.8, 0, 0.3 + SPIN])
        R = R * Rot.from_rotvec(np.c_[z, z, -SPIN * t])
    p = np.c_[np.sin(0.9 * t), np.cos(1.1 * t), 0.4 * np.sin(1.6 * t)]
    return R, p


def simulate(kind="free", noise=1.0, seed=0, T=30):
    """Returns the IMU log (t, gyro, acc) at 200 Hz and the camera log
    (t, R_WC, p_WC) at 10 Hz, each stamped by its own clock."""
    rng = np.random.default_rng(seed)
    t, h = np.arange(0, T, 0.005), 1e-3
    (Ra, pa), (R, p), (Rb, pb) = (motion(kind, t + s) for s in (-h, 0, h))
    w = (Ra.inv() * Rb).as_rotvec() / (2 * h) + GYRO_BIAS
    f = R.inv().apply((pa - 2 * p + pb) / h**2 - G) + ACC_BIAS
    w = w + noise * rng.normal(0, GYRO, w.shape)
    f = f + noise * rng.normal(0, 0.03, f.shape)
    tc = np.arange(0.2, T - 0.2, 0.1)
    R, p = motion(kind, tc + TD)
    eps = noise * rng.normal(0, 1, (2, len(tc), 3))
    Rc = R * R_BC * Rot.from_rotvec(CAM * eps[0])
    return (t, w, f), (tc, Rc, p + R.apply(T_BC) + 2e-3 * eps[1])


def attitude(t, w):
    """Integrate a gyro. Returns a function that gives the attitude at
    any time, relative to the start of the log."""
    # a sample is the rate at its own stamp: hold it from halfway after
    # the sample before to halfway before the sample after
    edge = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
    step = Rot.from_rotvec(w * np.diff(edge)[:, None]).as_matrix()
    Q = [np.eye(3)]
    for S in step:
        Q.append(Q[-1] @ S)
    Q = Rot.from_matrix(np.array(Q[:-1]))

    def at(s):
        i = np.clip(np.searchsorted(edge, s) - 1, 0, len(w) - 1)
        return Q[i] * Rot.from_rotvec(w[i] * (s - edge[i])[:, None])

    return at


def turns(at, s):
    """Rotation vectors (len(s) - 1, 3) from each time to the next."""
    R = at(s)
    return (R[:-1].inv() * R[1:]).as_rotvec()


def offset_by_speed(logs, reach=0.05, step=0.005):
    """The offset at which the two angular speeds correlate best."""
    speed, c = [], []
    lags = np.arange(-reach, reach + step, step)
    for imu, cam in logs:
        at = attitude(imu[0], imu[1])
        speed.append(turns(lambda _: cam[1], cam[0]))
        c.append([turns(at, cam[0] + d) for d in lags])
    speed, c = np.concatenate(speed), np.concatenate(c, 1)
    c = np.corrcoef(np.linalg.norm(c, axis=2),
                    np.linalg.norm(speed, axis=1))[-1, :-1]
    k = np.clip(c.argmax(), 1, len(c) - 2)
    a, b, e = c[k - 1 : k + 2]  # the top of the parabola through three
    return lags[k] + step * (a - e) / (2 * (a - 2 * b + e))


def hand_eye(B, C):
    """R and b that minimise the sum of |B - R C - b|^2, for matching
    rotation vectors B (body) and C (camera), both (n, 3)."""
    mb, mc = B.mean(0), C.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (C - mc))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return Rot.from_matrix(R), mb - R @ mc


def residual(at, cam, td, R):
    """r (n, 3): the turn seen by the camera, expressed in the body, less
    the turn of the gyro. Also J (n, 3, 7) in offset, rotation, bias."""
    s, I = cam[0] + td, np.eye(3)
    B = Rot.from_rotvec(turns(at, s))
    C = Rot.from_rotvec(turns(lambda _: cam[1], s))
    r = (B.inv() * R * C * R.inv()).as_rotvec()
    w = (at(s - 0.005).inv() * at(s + 0.005)).as_rotvec() / 0.01
    BT = B.inv().as_matrix()
    J_td = np.einsum("kij,kj->ki", BT, w[:-1]) - w[1:]
    J_b = (s[1] - s[0]) * (BT + I) / 2
    return r, np.concatenate([J_td[..., None], BT - I, J_b], 2)


def whitener(n, chained):
    """W for n turns in a row, so that W r has equal, independent noise."""
    # one image enters two turns, once with each sign; 20 gyro samples
    S = CAM**2 * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    S += 20 * (GYRO * 0.005) ** 2 * np.eye(n)
    return np.linalg.inv(np.linalg.cholesky(S if chained else np.eye(n)))


def refine(logs, td, R, b, fix_td=False, chained=True):
    """Gauss-Newton on offset, rotation and gyro bias together, for one
    or more logs (imu, cam). Returns them, the residuals (n, 3) and the
    information matrix (7, 7)."""
    d, Ws = np.zeros(7), [whitener(len(c[0]) - 1, chained) for _, c in logs]
    for _ in range(5):
        r, J = zip(*(residual(attitude(i[0], i[1] - b), c, td, R)
                     for i, c in logs))
        rw = np.concatenate([(W @ x).ravel() for W, x in zip(Ws, r)])
        Jw = np.concatenate([np.tensordot(W, x, 1).reshape(-1, 7)
                             for W, x in zip(Ws, J)])
        k = int(fix_td)  # the first column that is solved for
        d[k:] = -np.linalg.lstsq(Jw[:, k:], rw, rcond=1e-9)[0]
        td, R, b = td + d[0], Rot.from_rotvec(d[1:4]) * R, b + d[4:]
    return td, R, b, np.concatenate(r), Jw.T @ Jw / rw.var()


def lever_arm(imu, cam, td, R, b, stride=5):
    """Solve linearly for t_BC, gravity and accelerometer bias from the
    second differences of the camera positions over stride images."""
    t, w, f = imu
    tc, Rc, pc = cam[0] + td, cam[1], cam[2]
    at, RB = attitude(t, w - b), Rc * R.inv()
    Q, h, A, y = at(t), stride * (tc[1] - tc[0]), [], []
    for k in range(stride, len(tc) - stride):
        i = np.flatnonzero(np.abs(t - tc[k]) < h)
        weight = (t[1] - t[0]) * (h - np.abs(t[i] - tc[k]))
        # R_WB at the samples: the camera's at k, then the gyro's
        S = (RB[k] * at(tc[k : k + 1]).inv() * Q[i]).as_matrix()
        lo, mid, hi = RB[[k - stride, k, k + stride]].as_matrix()
        SW = np.einsum("i,ijk->jk", weight, S)
        A.append(np.c_[lo - 2 * mid + hi, weight.sum() * np.eye(3), -SW])
        y.append(pc[k - stride] - 2 * pc[k] + pc[k + stride]
                 - np.einsum("i,ijk,ik->j", weight, S, f[i]))
    x = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)[0]
    return x[:3], x[3:6], x[6:]


def degrees_off(R):
    return np.degrees((R * R_BC.inv()).magnitude())


def test_gyro_between_samples():
    # true rate about x is cos(t), so the angle from a to b is known
    t = np.arange(0, 3, 0.005)
    at = attitude(t, np.c_[np.cos(t), 0 * t, 0 * t])
    s = np.array([0.1234, 1.0, 2.7181])
    x = turns(at, s)[:, 0]
    np.testing.assert_allclose(x, np.diff(np.sin(s)), atol=1e-5)


def test_hand_eye_by_hand():
    # a quarter turn about z sends x to y and y to -x; bias 0.1 on z
    C = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0.0]])
    B = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1], [0, 0, 0]])
    R, b = hand_eye(B + [0, 0, 0.1], C)
    np.testing.assert_allclose(R.apply([1, 2, 3]), [-2, 1, 3], atol=1e-12)
    np.testing.assert_allclose(b, [0, 0, 0.1], atol=1e-12)


def test_hand_eye_against_scipy():
    B, C = np.random.default_rng(0).normal(size=(2, 9, 3))
    ref, _ = Rot.align_vectors(B - B.mean(0), C - C.mean(0))
    assert (hand_eye(B, C)[0] * ref.inv()).magnitude() < 1e-7


def test_jacobian():
    imu, cam = simulate(noise=0, T=5)
    x, h = (TD, R_BC, GYRO_BIAS), 1e-4

    def r(d):
        at = attitude(imu[0], imu[1] - x[2] - d[4:])
        R = Rot.from_rotvec(d[1:4]) * x[1]
        return residual(at, cam, x[0] + d[0], R)[0]

    J = residual(attitude(imu[0], imu[1] - x[2]), cam, x[0], x[1])[1]
    N = [(r(h * e) - r(-h * e)) / (2 * h) for e in np.eye(7)]
    np.testing.assert_allclose(J, np.stack(N, -1), atol=1e-2)


def test_clean_data_give_the_truth():
    imu, cam = simulate(noise=0)
    start = Rot.from_rotvec([0.05, 0, 0]) * R_BC
    td, R, b, r, _ = refine([(imu, cam)], 0.0, start, np.zeros(3))
    assert abs(td - TD) < 1e-5 and degrees_off(R) < 1e-3
    np.testing.assert_allclose(b, GYRO_BIAS, atol=1e-5)
    arm, g, ba = lever_arm(imu, cam, td, R, b)
    np.testing.assert_allclose(arm, T_BC, atol=1e-4)
    np.testing.assert_allclose(g, G, atol=1e-3)
    np.testing.assert_allclose(ba, ACC_BIAS, atol=1e-3)


def calibrate(logs, td=None, chained=True):
    """The steps in order. A given td is believed and not estimated."""
    fix = td is not None
    td = td if fix else offset_by_speed(logs)
    B = [turns(attitude(i[0], i[1]), c[0] + td) for i, c in logs]
    C = [turns(lambda s: c[1], c[0]) for _, c in logs]
    R, b = hand_eye(np.concatenate(B), np.concatenate(C))
    b = b / (logs[0][1][0][1] - logs[0][1][0][0])
    return refine(logs, td, R, b, fix, chained), td, R


def doubt(H):
    """Standard deviations with everything unknown at once: the offset in
    ms, and the rotation about its worst axis in degrees."""
    s = 1 / np.sqrt(np.diag(H))
    C = np.linalg.inv(H * s * s[:, None]) * s * s[:, None]
    turn = np.linalg.eigvalsh(C[1:4, 1:4])[-1]
    return 1e3 * np.sqrt(C[0, 0]), np.degrees(np.sqrt(turn))


def test_two_poor_logs_together():
    logs = [simulate(k, noise=0) for k in ("axis", "cone")]
    (td, R, b, _, _), _, _ = calibrate(logs)
    assert abs(td - TD) < 1e-5 and degrees_off(R) < 1e-3
    np.testing.assert_allclose(b, GYRO_BIAS, atol=1e-5)
    # the block [2 1; 1 1] has the inverse [1 -1; -1 2]
    H = np.eye(7)
    H[[0, 0, 3], [0, 3, 0]] = 2, 1, 1
    np.testing.assert_allclose(doubt(H), [1e3, np.degrees(2**0.5)])


def spread(chained, runs=8):
    """Offset error over many runs (rms), and the reported deviation."""
    out = []
    for k in range(runs):
        (td, *_, H), _, _ = calibrate([simulate(seed=k)], None, chained)
        out.append([td - TD, np.sqrt(np.linalg.inv(H)[0, 0])])
    return 1e3 * np.sqrt(np.mean(np.square(out), 0))


def main():
    imu, cam = simulate()
    (td, R, b, r, H), td0, R0 = calibrate([(imu, cam)])
    print(f"offset: truth {1e3 * TD:.2f} ms, by speed {1e3 * td0:.2f}, "
          f"joint {1e3 * td:.2f}")
    print(f"rotation: closed form {degrees_off(R0):.3f} deg off, joint "
          f"{degrees_off(R):.3f}")
    arm, g, _ = lever_arm(imu, cam, td, R, b)
    print(f"lever arm: {1e3 * np.linalg.norm(arm - T_BC):.1f} mm off, "
          f"gravity {np.linalg.norm(g):.3f}")
    for name, chained in ("independent", False), ("chained", True):
        print("%s noise: offset spread %.3f ms, reported %.3f"
              % (name, *spread(chained)))
    print("motion  offset  rotation off  residual   eigenvalue ratio")
    for kind, given in ("axis", None), ("free", 0), ("cone", 0):
        imu, cam = simulate(kind)
        (td, R, b, r, H), _, _ = calibrate([(imu, cam)], given)
        # of the rotation, when the offset is known and the bias is not
        v = 1 / np.linalg.eigvalsh(np.linalg.inv(H[1:, 1:])[:3, :3])[::-1]
        print(f"{kind}  {1e3 * td:7.2f} ms {degrees_off(R):8.3f} deg "
              f"{1e3 * r.std():6.2f} mrad   {v[0] / v[-1]:.0e}")
    print(f"SPIN times TD: {np.degrees(SPIN * TD):.3f} deg")
    print("all unknown     offset  deviation   rotation off  deviation")
    for kinds in ("axis",), ("cone",), ("axis", "cone"), ("free",):
        logs = [simulate(k, seed=i) for i, k in enumerate(kinds)]
        (td, R, _, _, H), _, _ = calibrate(logs)
        a, b = doubt(H)
        print(f"{' + '.join(kinds):12s}{1e3 * td:7.2f} ms {a:7.3f} ms "
              f"{degrees_off(R):10.3f} deg {b:7.3f} deg")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
