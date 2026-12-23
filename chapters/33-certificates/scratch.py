"""Chapter 33 from scratch: rotation averaging, a certificate that says
whether the answer is the best one, and the lift that says what a failed
certificate means. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

PROVEN = 1e-5  # a gap this small is rounding, for costs near 10


def nearest(A, proper):
    """The nearest matrices with orthonormal columns to A (n, r, d), and
    if proper the nearest rotations, whose determinant is +1."""
    U, _, V = np.linalg.svd(A, full_matrices=False)
    if proper:
        U[:, :, -1] *= np.linalg.det(U @ V)[:, None]
    return U @ V


def data_matrix(I, J, Z, n):
    """Q with sum |R_j - R_i Z_ij|^2 = tr(R Q R'), R = [R_0 .. R_n-1]."""
    d = Z.shape[1]
    Q = np.zeros((n, n, d, d))
    for i, j, z in zip(I, J, Z):
        Q[i, i] += np.eye(d)
        Q[j, j] += np.eye(d)
        Q[i, j] -= z
        Q[j, i] -= z.T
    return Q.swapaxes(1, 2).reshape(n * d, n * d)


def row(R):
    """(n, r, d) blocks side by side, (r, n d)."""
    return R.swapaxes(0, 1).reshape(R.shape[1], -1)


def stack(Y, d):
    """The inverse of row."""
    return Y.reshape(len(Y), -1, d).swapaxes(0, 1)


def cost(Q, R):
    return np.sum(row(R) @ Q * row(R))


def chordal(Q, d):
    """Drop "is a rotation", hold R_0 = I, solve, and project."""
    X = np.linalg.solve(Q[d:, d:], -Q[d:, :d])
    return nearest(stack(np.c_[np.eye(d), X.T], d), True)


def descend(Q, R, iters=100000, tol=1e-10):
    """Go downhill from R until it stands still. Blocks (n, r, d) with
    r > d are allowed: they are the relaxed problem of rank r."""
    n, r, d = R.shape
    # no negative eigenvalue: then no step can raise the cost
    A = np.linalg.eigvalsh(Q)[-1] * np.eye(len(Q)) - Q
    for _ in range(iters):
        new = nearest(stack(row(R) @ A, d), r == d)
        done = np.abs(new - R).max() < tol
        R = new
        if done:
            break
    return R


def certificate(Q, R):
    """S = Q - Diag(L_i). S >= 0 proves that R is the global minimum."""
    n, _, d = R.shape
    L = R.swapaxes(1, 2) @ stack(row(R) @ Q, d)
    S = Q.copy()
    for i in range(n):
        S[d * i : d * i + d, d * i : d * i + d] -= (L[i] + L[i].T) / 2
    return S


def judge(Q, R):
    """Cost, size of the gradient, and how far below this cost the global
    minimum can be: zero, up to rounding, is a proof."""
    S = certificate(Q, R)
    gap = -np.linalg.eigvalsh(S)[0] * len(Q)
    return cost(Q, R), np.linalg.norm(row(R) @ S), gap


def lift(Q, R, extra, rng):
    """The relaxed minimum, reached from R with `extra` more rows."""
    n, r, d = R.shape
    R = np.concatenate([R, np.zeros((n, extra, d))], 1)
    return descend(Q, nearest(R + 1e-3 * rng.normal(size=R.shape), False))


def land(Q, Y):
    """From a relaxed answer Y back to rotations: keep the d strongest
    directions, project, and go downhill once more."""
    d = Y.shape[2]
    V = np.linalg.svd(row(Y), full_matrices=False)[2][:d]
    R = stack(V, d).copy()
    if np.mean(np.linalg.det(R) < 0) > 0.5:  # the whole set is mirrored
        R[:, -1] *= -1
    return descend(Q, nearest(R, True))


def turn(a):
    """Angles (n,) to (n, 2, 2) rotations."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def spin(v):
    """Rotation vectors (n, 3) to (n, 3, 3) rotations."""
    a = np.linalg.norm(v, axis=1)[:, None, None]
    K = np.cross(np.eye(3), v[:, None] / a)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def ring(n):
    return np.arange(n), (np.arange(n) + 1) % n


def random_graph(n, m, sigma, rng):
    """n random rotations in space, a ring of edges and m more, measured
    with rotation noise of sigma radians per axis."""
    R = nearest(rng.normal(size=(n, 3, 3)), True)
    more = np.array([rng.choice(n, 2, replace=False) for _ in range(m)])
    I, J = np.r_[ring(n)[0], more[:, 0]], np.r_[ring(n)[1], more[:, 1]]
    noise = spin(sigma * rng.normal(size=(len(I), 3)))
    return R, I, J, R[I].swapaxes(1, 2) @ R[J] @ noise


def triangle():
    """Three rotations, each measured 130 degrees from the one before."""
    return data_matrix(*ring(3), turn(np.radians([130, 130, 130])), 3)


def test_cost_is_the_sum_over_edges():
    rng = np.random.default_rng(0)
    _, I, J, Z = random_graph(6, 4, 0.5, rng)
    R = nearest(rng.normal(size=(6, 3, 3)), True)
    F = sum(np.sum((R[j] - R[i] @ z) ** 2) for i, j, z in zip(I, J, Z))
    np.testing.assert_allclose(cost(data_matrix(I, J, Z, 6), R), F)


def test_nearest_rotation():
    A = np.diag([3.0, 2, -1])[None]  # a reflection: the identity is best
    np.testing.assert_allclose(nearest(A, True)[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(nearest(A, False)[0], np.diag([1, 1, -1]))


def test_chordal_by_hand():
    Q = triangle()
    R = chordal(Q, 2)
    a = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0])) % 360
    np.testing.assert_allclose(a, [0, 120.10391, 239.89609], atol=1e-5)
    F, _, gap = judge(Q, R)
    best = 12 * (1 - np.cos(np.radians(10)))
    assert 0 < F - best < gap < 4e-5


def test_certificate_by_hand():
    Q = triangle()
    R = descend(Q, chordal(Q, 2))
    s = np.linalg.eigvalsh(certificate(Q, R))
    k = 2 - 2 * np.cos(np.radians([10, 130, 250]))
    np.testing.assert_allclose(s, np.sort([*k, *k]) - k[0], atol=1e-9)


def test_wound_ring():
    # perfect measurements, but the answer makes one extra turn
    Q = data_matrix(*ring(12), turn(np.zeros(12)), 12)
    F, gradient, gap = judge(Q, turn(2 * np.pi * np.arange(12) / 12))
    assert gradient < 1e-12
    np.testing.assert_allclose(F, 48 * (1 - np.cos(np.pi / 6)))
    np.testing.assert_allclose(gap, 24 * (2 - 2 * np.cos(np.pi / 6)))


def test_lift_and_land_unwind_the_ring():
    Q = data_matrix(*ring(12), turn(np.zeros(12)), 12)
    R = turn(2 * np.pi * np.arange(12) / 12)
    Y = lift(Q, R, 4, np.random.default_rng(0))
    assert cost(Q, land(Q, Y)) < 1e-12


def test_descend_against_scipy():
    from scipy.optimize import least_squares

    T, I, J, Z = random_graph(8, 8, 0.3, np.random.default_rng(1))

    def residuals(v):
        R = T @ spin(v.reshape(-1, 3))
        return (R[J] - R[I] @ Z).ravel()

    ref = least_squares(residuals, np.full(24, 1e-3), xtol=1e-12)
    Q = data_matrix(I, J, Z, 8)
    F, _, gap = judge(Q, descend(Q, chordal(Q, 3)))
    np.testing.assert_allclose(F, 2 * ref.cost, rtol=1e-9)
    assert abs(gap) < 1e-7


def main():
    n, rng = 12, np.random.default_rng(0)
    Q = data_matrix(*ring(n), turn(np.zeros(n)), n)
    angles = [rng.uniform(-np.pi, np.pi, n) for _ in range(100)]
    found = [descend(Q, turn(a)) for a in angles]
    ends = np.array([judge(Q, R) for R in found])
    print("perfect ring, 100 random starts")
    for F in np.unique(ends[:, 0].round(6)):
        e = ends[np.isclose(ends[:, 0], F, atol=1e-5)]
        print(f"{len(e):3d} end at cost {F:.3f}, gradient below 1e-8:",
              f"{np.all(e[:, 1] < 1e-8)}, gap at most {e[:, 2].max():.3f}")
    wrong = [R for R in found if judge(Q, R)[2] > PROVEN]
    again = [land(Q, lift(Q, R, 4, rng)) for R in wrong]
    good = sum(judge(Q, R)[2] < PROVEN for R in again)
    print(f"lifted and landed: {good} of the {len(wrong)} proven optimal")
    print("10 graphs  proven optimal     mean cost           mean  relaxed")
    print("per axis  chordal random  chordal  landed relaxed   gap  rank 3")
    for deg in [15, 35, 45]:
        rows = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            _, *edges = random_graph(15, 15, np.radians(deg), rng)
            Q = data_matrix(*edges, 15)
            R = descend(Q, chordal(Q, 3))
            other = descend(Q, nearest(rng.normal(size=(15, 3, 3)), True))
            Y = lift(Q, R, 4, rng)
            s = np.linalg.svd(row(Y), compute_uv=False)
            F, _, gap = judge(Q, R)
            low, _, zero = judge(Q, Y)
            low -= max(zero, 0)  # a lower bound even if Y is not done
            rows.append([gap < PROVEN, judge(Q, other)[2] < PROVEN,
                         F, cost(Q, land(Q, Y)), low, gap,
                         s[3] < 1e-3 * s[0]])
        m = np.mean(rows, 0)
        print(f"{deg:4d} deg  {10 * m[0]:7.0f} {10 * m[1]:6.0f}",
              f"{m[2]:8.2f} {m[3]:7.2f} {m[4]:7.2f} {m[5]:5.2f}",
              f"{10 * m[6]:7.0f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
