"""Chapter 03 from scratch: Exp and Log up to a half turn, the Jacobians
of SE(3), and the uncertainty of a long drive. A tangent is (rho, theta),
translation first, and perturbations go on the right: T Exp(d).
Run it: python scratch.py"""

from math import factorial

import numpy as np
from scipy.stats import chi2


def c(k, t):
    """1/k! - t^2/(k+2)! + t^4/(k+4)! - ... for angles up to about 2 pi.
    c(1) is sin(t)/t, c(2) is (1 - cos t)/t^2, c(3) is (t - sin t)/t^3.
    No division, so nothing special happens at t = 0."""
    t2, total = np.square(t), 0.0
    for j in reversed(range(20)):
        total = 1 / factorial(2 * j + k) - t2 * total
    return total


def hat(v):
    """(..., 3) to the (..., 3, 3) matrices with hat(v) @ p = v x p."""
    x, y, z = np.moveaxis(np.asarray(v, float), -1, 0)
    o = np.zeros_like(x)
    rows = [o, -z, y, z, o, -x, -y, x, o]
    return np.stack(rows, -1).reshape(*x.shape, 3, 3)


def left_so3(w):
    """The left Jacobian of SO(3). The right one is left_so3(-w)."""
    t, W = np.linalg.norm(w, axis=-1)[..., None, None], hat(w)
    return np.eye(3) + c(2, t) * W + c(3, t) * W @ W


def exp(tau):
    """Tangents (..., 6) to poses (..., 4, 4)."""
    tau = np.asarray(tau, float)
    rho, w = tau[..., :3], tau[..., 3:]
    t, W = np.linalg.norm(w, axis=-1)[..., None, None], hat(w)
    T = np.zeros(tau.shape[:-1] + (4, 4))
    T[..., :3, :3] = np.eye(3) + c(1, t) * W + c(2, t) * W @ W
    T[..., :3, 3] = (left_so3(w) @ rho[..., None])[..., 0]
    T[..., 3, 3] = 1
    return T


def log_so3(R):
    """The rotation vector of one (3, 3) matrix, angle from 0 to pi."""
    A = (R - R.T) / 2
    v = np.array([A[2, 1], A[0, 2], A[1, 0]])  # sin(t) times the axis
    sin, cos = np.linalg.norm(v), (np.trace(R) - 1) / 2
    t = np.arctan2(sin, cos)
    if cos > 0:
        return v / c(1, t)
    B = (R + R.T) / 2 - cos * np.eye(3)  # (1 - cos t) axis axis^T
    row = B[np.argmax(np.diag(B))]
    axis = row / np.linalg.norm(row)
    return t * (axis if axis @ v >= 0 else -axis)


def textbook_log(R):
    """arccos for the angle, R - R^T for the axis."""
    t = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    W = (R - R.T) * t / (2 * np.sin(t))
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def log(T):
    w = log_so3(T[:3, :3])
    return np.r_[np.linalg.solve(left_so3(w), T[:3, 3]), w]


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return np.block([[R.T, -(R.T @ t)[:, None]], [np.zeros(3), 1]])


def adjoint(T):
    """Ad with T Exp(d) = Exp(Ad d) T."""
    R = T[:3, :3]
    return np.block([[R, hat(T[:3, 3]) @ R], [np.zeros((3, 3)), R]])


def right_jacobian(tau):
    """J with Exp(tau + d) = Exp(tau) Exp(J d) for small d."""
    rho, w = -np.asarray(tau[:3]), -np.asarray(tau[3:])
    P, W, t = hat(rho), hat(w), np.linalg.norm(w)
    WW, c3, c4, c5 = W @ W, c(3, t), c(4, t), c(5, t)
    Q = P / 2 + c3 * (W @ P + P @ W) + c4 * (WW @ P + P @ WW)
    Q -= (w @ rho) * ((c3 - 3 * c4) * W + (c4 - 3 * c5) * WW)
    J = left_so3(w)
    return np.block([[J, Q], [np.zeros((3, 3)), J]])


def propagate(steps, N):
    """Covariance of the product of steps[k] Exp(n_k), n_k ~ N(0, N), to
    first order, as a perturbation on the right of the last pose."""
    S = np.zeros((6, 6))
    for D in steps:
        A = adjoint(inv(D))
        S = A @ S @ A.T + N
    return S


def ad(d):
    """The matrix of the bracket: ad(a) @ b = [a, b]."""
    W, P = hat(d[3:]), hat(d[:3])
    return np.block([[W, P], [np.zeros((3, 3)), W]])


def root(M):
    """Rows x_i with sum x_i x_i^T = M, also when M is singular."""
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(w.clip(0))).T


def combine_4(S, N):
    """Covariance of Log(Exp(x) Exp(n)) for x ~ N(0, S), n ~ N(0, N), with
    all terms up to the fourth power of the noise."""
    s, n = ([ad(x) for x in root(M)] for M in (S, N))
    both = sum(a @ N @ a.T for a in s) / 4
    half = (sum(a @ a for a in s) @ N + sum(a @ a for a in n) @ S) / 12
    return S + N + both + half + half.T


def propagate_4(steps, N):
    S = np.zeros((6, 6))
    for D in steps:
        A = adjoint(inv(D))
        S = combine_4(A @ S @ A.T, N)
    return S


def test_exp_against_scipy():
    from scipy.linalg import expm

    tau = np.random.default_rng(0).normal(size=(50, 6))
    tau[0, 3:] = 0  # no rotation at all
    tau[1, 3:] *= 1e-9
    M = np.zeros((50, 4, 4))
    M[:, :3, :3], M[:, :3, 3] = hat(tau[:, 3:]), tau[:, :3]
    ref = np.array([expm(m) for m in M])
    np.testing.assert_allclose(exp(tau), ref, atol=1e-12)


def test_log_returns_the_vector_it_was_made_from():
    axis = np.array([2, -3, 6]) / 7
    for t in (0, 1e-9, 1, 2, 3, *(np.pi - 10.0 ** -np.arange(1, 13))):
        for tau in (np.r_[1, 2, 3, t * axis], np.r_[1, 2, 3, -t * axis]):
            np.testing.assert_allclose(log(exp(tau)), tau, atol=1e-12)
    # a half turn has two logs, and either is right
    w = log_so3(np.diag([-1.0, 1, -1]))
    np.testing.assert_allclose(np.abs(w), [0, np.pi, 0], atol=1e-12)


def test_adjoint_moves_a_perturbation():
    T = exp([1, -2, 3, 0.4, 0.5, -0.6])
    d = np.array([0.3, 0.1, -0.2, 0.5, -0.4, 0.2])
    np.testing.assert_allclose(T @ exp(d) @ inv(T), exp(adjoint(T) @ d))


def test_jacobian_and_its_inverse():
    # the corner block of the left Jacobian, by hand in the chapter
    Q = right_jacobian([-1, 0, -2, 0, 0, -0.1])[:3, 3:]
    by_hand = [0.016658, -0.499583]
    np.testing.assert_allclose(Q[:2, 2], by_hand, atol=1e-6)
    h = 1e-6 * np.eye(6)
    for t in (0, 1e-5, 0.7, 3.0):
        tau = np.r_[1, 2, -3, t * np.array([2, -3, 6]) / 7]
        J, T = right_jacobian(tau), exp(tau)
        up = [log(inv(T) @ exp(tau + d)) for d in h]
        down = [log(inv(T) @ exp(tau - d)) for d in h]
        N = np.subtract(up, down).T / 2e-6
        np.testing.assert_allclose(J, N, atol=1e-8)
        # the inverse is the derivative of Log
        N = [(log(T @ exp(d)) - log(T @ exp(-d))) / 2e-6 for d in h]
        N = np.transpose(N)
        np.testing.assert_allclose(np.linalg.inv(J), N, atol=1e-8)


def test_heading_noise_on_a_straight_road():
    # the sum of the introduction: v^2 s^2 (n - 1) n (2 n - 1) / 6
    n, v, s = 40, 2.0, 0.01
    N = np.diag([0, 0, 0, 0, 0, s**2])
    S = propagate([exp([v, 0, 0, 0, 0, 0])] * n, N)
    side = v**2 * s**2 * (n - 1) * n * (2 * n - 1) / 6
    np.testing.assert_allclose(S[1, 1], side)
    np.testing.assert_allclose(S[5, 5], n * s**2)
    # too far to the left goes with being turned to the left
    np.testing.assert_allclose(S[1, 5], v * s**2 * n * (n - 1) / 2)


def test_fourth_order_by_hand():
    # a turn about x, then one about y, each N(0, v). [x, y] is a turn
    # about z, half of it stays: v^2 / 4. x and y lose v^2 / 6.
    from scipy.spatial.transform import Rotation

    v = 0.3**2
    S = combine_4(np.diag([0, 0, 0, v, 0, 0]), np.diag([0, 0, 0, 0, v, 0]))
    by_hand = np.array([v - v**2 / 6, v - v**2 / 6, v**2 / 4])
    np.testing.assert_allclose(np.diag(S)[3:], by_hand, atol=1e-12)
    a, b = np.random.default_rng(0).normal(0, v**0.5, (2, 400000))
    turn = Rotation.from_euler("x", a) * Rotation.from_euler("y", b)
    drawn = turn.as_rotvec().var(0)
    np.testing.assert_allclose(by_hand, drawn, atol=6e-4)
    # on a straight road the sideways variance feeds the one along it
    n, s = 40, 0.01
    N = np.diag([0, 0, 0, 0, 0, s**2])
    S = propagate_4([exp([1, 0, 0, 0, 0, 0])] * n, N)
    side = [s**2 * k * (k + 1) * (2 * k + 1) / 6 for k in range(1, n)]
    np.testing.assert_allclose(S[0, 0], sum(side) * s**2 / 4, rtol=1e-3)
    np.testing.assert_allclose(S[1, 1], side[-1], rtol=1e-2)
    # a covariance is symmetric, also when nothing is aligned
    X, Y = np.random.default_rng(1).normal(0, 0.2, (2, 6, 6))
    S = combine_4(X @ X.T, Y @ Y.T)
    np.testing.assert_allclose(S, S.T, atol=1e-12)


def drive(s, runs=2000):
    """100 steps of 1 m with 1 cm of noise per axis and s rad of heading
    noise per step. Prints both covariance rules against that many runs."""
    steps = [exp([1, 0, 0, 0, 0, 0])] * 100
    N = np.diag([0.01, 0.01, 0.01, 1e-4, 1e-4, s]) ** 2
    rng = np.random.default_rng(0)
    T = np.tile(np.eye(4), (runs, 1, 1))
    for D in steps:
        T = T @ D @ exp(rng.normal(size=(runs, 6)) * np.sqrt(np.diag(N)))
    end = inv(np.linalg.multi_dot(steps))
    e = np.array([log(end @ X) for X in T])  # in the tangent space
    p = T[:, :3, 3] - [100, 0, 0]  # in metres on the map

    def inside(d, S):
        far = np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d)
        return (far < chi2.ppf(0.95, len(S))).mean()

    for order, rule in ((1, propagate), (4, propagate_4)):
        S = rule(steps, N)
        sd = np.sqrt(np.diag(S))
        print(f"{np.degrees(s):4.1f} {np.degrees(sd[5]):8.1f}", end="")
        print(f" {order:6d}", end="")
        print(f" {sd[1]:7.2f} {e[:, 1].std():6.2f} m", end="")
        print(f" {sd[0]:6.2f} {e[:, 0].std():5.2f} m", end="")
        print(f" {inside(e, S):7.2f} {inside(p, S[:3, :3]):5.2f}")


def main():
    axis = np.array([2, -3, 6]) / 7
    print("error of Log at pi - d, in rad, to the power of ten")
    for d in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        w = (np.pi - d) * axis
        R = exp(np.r_[0, 0, 0, w])[:3, :3]
        bad = np.linalg.norm(textbook_log(R) - w)
        ours = np.linalg.norm(log_so3(R) - w)
        size = f"{10 ** np.floor(np.log10(bad)):.0e}"
        size = size if bad < 1 else "above 1"
        print(f"d = {d:.0e}  textbook {size:7}", end="")
        print("  ours below 1e-14" if ours < 1e-14 else f"  ours {ours}")
    print("heading noise  terms    sideways         along     inside 95 %")
    print("step  end (deg) up to   rule   runs    rule  runs   tangent map")
    for s in (0.1, 0.5, 2.0):
        drive(np.radians(s))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
