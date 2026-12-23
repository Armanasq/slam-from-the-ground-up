"""Chapter 12 from scratch: bundle adjustment of one moving camera, with
and without the Schur complement. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.spatial.transform import Rotation

F, CENTRE = 400.0, np.array([320.0, 240])


def hat(v):
    """(n, 3) vectors to (n, 3, 3) cross-product matrices."""
    x, y, z = v.T
    o = np.zeros(len(v))
    return np.array([[o, -z, y], [z, o, -x], [-y, x, o]]).transpose(2, 0, 1)


def project(p):
    """Points in the camera to pixels, and the derivative (n, 2, 3)."""
    x, y, z = p.T
    o = np.zeros(len(p))
    J = np.array([[1 / z, o, -x / z**2], [o, 1 / z, -y / z**2]])
    return F * p[:, :2] / p[:, 2:] + CENTRE, F * J.transpose(2, 0, 1)


def camera_points(state, ci, pi):
    R, t, X = state
    return (R[ci] @ X[pi][..., None])[..., 0] + t[ci]


def residuals(state, obs):
    """r (n, 2) and its derivatives by the pose, A (n, 2, 6), and by the
    point, B (n, 2, 3). Observation k: camera ci[k] saw point pi[k] at
    z[k]. A camera takes world point X to R X + t."""
    (R, t, X), (ci, pi, z) = state, obs
    uv, P = project(camera_points(state, ci, pi))
    B = P @ R[ci]
    return uv - z, np.concatenate([B, -B @ hat(X[pi])], 2), B


def plus(state, dc, dp):
    """Every camera moves by (translation, rotation) in its own axes."""
    R, t, X = state
    t = t + (R @ dc[:, :3, None])[..., 0]
    return R @ Rotation.from_rotvec(dc[:, 3:]).as_matrix(), t, X + dp


def normal_blocks(r, A, B, ci, pi, C, P):
    """U (C, a, a), V (P, b, b), W (C, P, a, b) and the gradients."""
    At, Bt = np.swapaxes(A, 1, 2), np.swapaxes(B, 1, 2)
    a, b, r = A.shape[2], B.shape[2], r[..., None]
    U, V = np.zeros((C, a, a)), np.zeros((P, b, b))
    W = np.zeros((C, P, a, b))
    gc, gp = np.zeros((C, a)), np.zeros((P, b))
    np.add.at(U, ci, At @ A)
    np.add.at(V, pi, Bt @ B)
    np.add.at(W, (ci, pi), At @ B)
    np.add.at(gc, ci, (At @ r)[..., 0])
    np.add.at(gp, pi, (Bt @ r)[..., 0])
    return U, V, W, gc, gp


def spread(D):
    """Blocks (n, a, a) to one block-diagonal matrix."""
    n, a = D.shape[:2]
    M = np.zeros((n, a, n, a))
    M[np.arange(n), :, np.arange(n)] = D
    return M.reshape(n * a, n * a)


def full_matrix(U, V, W):
    C, P, a, b = W.shape
    W = W.transpose(0, 2, 1, 3).reshape(C * a, P * b)
    return np.block([[spread(U), W], [W.T, spread(V)]])


def dense_step(U, V, W, gc, gp, free):
    """Solve H d = -g with everything in one matrix. free marks the
    camera coordinates that may move."""
    keep = np.r_[free, np.ones(gp.size, bool)]
    d = np.zeros(len(keep))
    H = full_matrix(U, V, W)[np.ix_(keep, keep)]
    d[keep] = np.linalg.solve(H, -np.r_[gc.ravel(), gp.ravel()][keep])
    return d[: gc.size].reshape(gc.shape), d[gc.size :].reshape(gp.shape)


def reduced(U, V, W, gc, gp):
    """The camera system S dc = s that is left without the points."""
    C, P, a, b = W.shape
    Y = W @ np.linalg.inv(V)
    S = spread(U) - np.einsum("ipab,jpcb->iajc", Y, W).reshape(C * a, C * a)
    return S, -gc.ravel() + np.einsum("ipab,pb->ia", Y, gp).ravel()


def schur_step(U, V, W, gc, gp, free):
    """The same step: first the cameras, then each point alone."""
    S, s = reduced(U, V, W, gc, gp)
    dc = np.zeros(gc.size)
    dc[free] = np.linalg.solve(S[np.ix_(free, free)], s[free])
    dc = dc.reshape(gc.shape)
    g = gp + np.einsum("ipab,ia->pb", W, dc)
    return dc, -np.linalg.solve(V, g[..., None])[..., 0]


def bundle_adjust(state, obs, free, step=schur_step, iters=60):
    """Levenberg-Marquardt. Returns the state and the costs."""
    C, P = len(state[0]), len(state[2])
    r, A, B = residuals(state, obs)
    costs, mu = [0.5 * (r**2).sum()], 1e-3
    for _ in range(iters):
        U, V, W, gc, gp = normal_blocks(r, A, B, *obs[:2], C, P)
        U, V = U + mu * U * np.eye(6), V + mu * V * np.eye(3)
        dc, dp = step(U, V, W, gc, gp, free)
        new = plus(state, dc, dp)
        r_new, A_new, B_new = residuals(new, obs)
        cost = 0.5 * (r_new**2).sum()
        if camera_points(new, *obs[:2])[:, 2].min() <= 0:
            cost = np.inf  # no camera sees a point behind itself
        small = max(np.abs(dc).max(), np.abs(dp).max()) < 1e-9
        if cost < costs[-1]:
            state, r, A, B, mu = new, r_new, A_new, B_new, mu / 10
            costs.append(cost)
        else:
            mu *= 10
        if small or mu > 1e10:
            break
    return state, costs


def hold(state, scale=True):
    """Camera 0 may not move, and the last camera may not move along the
    coordinate that a change of scale moves most."""
    R, t, _ = state
    free = np.ones((len(R), 6), bool)
    free[0] = False
    if scale:
        free[-1, np.abs(R[-1].T @ t[-1]).argmax()] = False
    return free.ravel()


def triangulate(state, obs):
    """The point nearest to all its viewing rays, for every point, and
    the spread of those rays in degrees. The old points are not used."""
    (R, t, X), (ci, pi, z) = state, obs
    Rt = np.swapaxes(R[ci], 1, 2)
    d = Rt @ np.c_[(z - CENTRE) / F, np.ones(len(z))][..., None]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # distance to a ray: what is left after taking out its direction
    M = np.eye(3) - d @ np.swapaxes(d, 1, 2)
    A, b = np.zeros((len(X), 3, 3)), np.zeros((len(X), 3, 1))
    np.add.at(A, pi, M)
    np.add.at(b, pi, M @ -Rt @ t[ci][..., None])
    sine = np.sqrt(np.linalg.eigvalsh(A)[:, 0] / np.bincount(pi))
    return np.linalg.solve(A, b)[..., 0], np.degrees(np.arcsin(sine))


def scene(C=8, P=60, noise=1.0, seed=0):
    """A camera that drives an arc and looks at a cloud of points.
    Camera 0 is the world frame. Returns the truth and observations."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 0.8, C)
    R = Rotation.from_rotvec(a[:, None] * [0, 1, 0]).as_matrix()
    centre = np.c_[10 * np.sin(a), 0.3 * np.sin(5 * a), 10 - 10 * np.cos(a)]
    X = rng.uniform([-3, -2, 7], [3, 2, 13], (P, 3))
    t = -(R @ centre[..., None])[..., 0]
    ci, pi = np.repeat(np.arange(C), P), np.tile(np.arange(P), C)
    truth = R, t, X
    z = residuals(truth, (ci, pi, np.zeros((C * P, 2))))[0]
    return truth, (ci, pi, z + noise * rng.normal(size=z.shape))


def disturb(state, seed=1, camera=0.02, point=0.3):
    rng = np.random.default_rng(seed)
    dc = camera * rng.normal(size=(len(state[0]), 6))
    dc[0] = 0
    return plus(state, dc, point * rng.normal(size=state[2].shape))


def rescale(state, truth):
    """Give the map the size of the truth, from the last camera's
    distance to camera 0. The images do not know it."""
    s = np.linalg.norm(truth[1][-1]) / np.linalg.norm(state[1][-1])
    return state[0], s * state[1], s * state[2]


def error(state, truth):
    """Median distance of the points from where they are."""
    d = rescale(state, truth)[2] - truth[2]
    return np.median(np.linalg.norm(d, axis=1))


def test_schur_by_hand():
    # two cameras and one point on a line; the prior holds camera 0
    J = np.array([[1.0, 0, 0], [-1, 0, 1], [0, -1, 1]])
    H, g = J.T @ J, J.T @ [0, -1, 0]
    U, V = np.diag(H)[:2].reshape(2, 1, 1), H[2:, 2:, None]
    parts = U, V, H[:2, 2].reshape(2, 1, 1, 1), g[:2, None], g[2:, None]
    np.testing.assert_allclose(full_matrix(*parts[:3]), H)
    S = reduced(*parts)[0]
    np.testing.assert_allclose(S, [[1.5, -0.5], [-0.5, 0.5]])
    for step in (schur_step, dense_step):
        dc, dp = step(*parts, np.ones(2, bool))
        np.testing.assert_allclose(np.r_[dc, dp].ravel(), [0, 1, 1])


def test_derivatives_numerically():
    truth, obs = scene(C=3, P=4)
    state, h = disturb(truth, camera=0.1), 1e-6
    _, A, B = residuals(state, obs)
    for k in range(6 + 3):
        d = np.zeros((2, 9))
        d[:, k] = h, -h
        up, down = (residuals(plus(state, np.tile(e[:6], (3, 1)), e[6:]),
                              obs)[0] for e in d)
        exact = np.concatenate([A, B], 2)[..., k]
        np.testing.assert_allclose(exact, (up - down) / (2 * h), atol=1e-4)


def test_schur_and_dense_agree():
    truth, obs = scene()
    state = disturb(truth)
    parts = normal_blocks(*residuals(state, obs), *obs[:2], 8, 60)
    a = np.concatenate([d.ravel() for d in schur_step(*parts, hold(state))])
    b = np.concatenate([d.ravel() for d in dense_step(*parts, hold(state))])
    np.testing.assert_allclose(a, b, atol=1e-8 * np.abs(b).max())


def flat_directions(parts, free):
    """How many combinations of the unknowns change no pixel."""
    keep = np.r_[free, np.ones(parts[4].size, bool)]
    e = np.linalg.eigvalsh(full_matrix(*parts[:3])[np.ix_(keep, keep)])
    return int((e < 1e-10 * e[-1]).sum())


def test_moving_the_world_changes_no_pixel():
    (R, t, X), obs = scene()
    parts = normal_blocks(*residuals((R, t, X), obs), *obs[:2], 8, 60)
    # six rigid motions of the world, then its size: eq-ba-gauge
    size = np.c_[(np.swapaxes(R, 1, 2) @ t[..., None])[..., 0], 0 * t]
    G = np.block([[np.tile(-np.eye(6), (8, 1)), size.reshape(-1, 1)],
                  [np.tile(np.eye(3), (60, 1)), -hat(X).reshape(-1, 3),
                   X.reshape(-1, 1)]])
    H = full_matrix(*parts[:3])
    assert np.abs(H @ G).max() < 1e-9 * np.abs(H).max()
    assert flat_directions(parts, np.ones(48, bool)) == 7


def test_perfect_pixels_give_the_truth():
    truth, obs = scene(noise=0)
    # start far away, so that some steps go uphill and must be undone
    start = *disturb(truth)[:2], 50 * truth[2] / truth[2][:, 2:]
    out, _ = bundle_adjust(start, obs, hold(start), iters=300)
    for got, want in zip(rescale(out, truth), truth):
        np.testing.assert_allclose(got, want, atol=1e-9)


def test_triangulation_of_perfect_rays():
    truth, obs = scene(noise=0)
    X, apart = triangulate(truth, obs)
    np.testing.assert_allclose(X, truth[2], atol=1e-9)
    # two rays 10 degrees apart lie 5 degrees from their middle
    a = np.radians([-5, 5])
    R = Rotation.from_rotvec(a[:, None] * [0, 1, 0]).as_matrix()
    two = R, np.array([[0, 0, 1.0]] * 2), np.zeros((1, 3))
    obs = np.arange(2), np.zeros(2, int), np.tile(CENTRE, (2, 1))
    X, apart = triangulate(two, obs)
    np.testing.assert_allclose(np.r_[X[0], apart], [0, 0, 0, 5], atol=1e-9)


def test_cost_is_what_the_noise_leaves():
    # rows minus free unknowns: 2 * 480 - (8 * 6 - 7) - 60 * 3 = 739
    twice = []
    for seed in range(10):
        truth, obs = scene(seed=seed)
        start = disturb(truth)
        twice.append(2 * bundle_adjust(start, obs, hold(start))[1][-1])
    assert abs(np.mean(twice) - 739) < 3 * np.sqrt(2 * 739 / 10)


def main():
    print("multiplications for one step       dense       Schur")
    for C, P in ((8, 60), (10, 5000)):
        dense = (6 * C + 3 * P) ** 3 / 3
        schur = (6 * C) ** 3 / 3 + 108 * C**2 * P + 54 * C * P + 27 * P
        print(f"  {C:2d} cameras, {P:4d} points{dense:12.1e}{schur:12.1e}")

    truth, obs = scene()
    start = disturb(truth)
    parts = normal_blocks(*residuals(start, obs), *obs[:2], 8, 60)
    print("held                  flat   cost   camera 0 moved   map error")
    for name, free in (("nothing", np.ones(48, bool)),
                       ("camera 0", hold(start, scale=False)),
                       ("camera 0 and scale", hold(start))):
        out, costs = bundle_adjust(start, obs, free)
        moved = np.linalg.norm(out[1][0])
        flat = flat_directions(parts, free)
        print(f"  {name:20}{flat:3d}{costs[-1]:8.2f}{1e3 * moved:13.1f} mm"
              f"{error(out, truth):9.2f} m")

    print("start                     cost after 20 tries      map error")
    ray = truth[2] / truth[2][:, 2:]
    one = start[2].copy()
    one[0] = 1000 * ray[0]
    for name, X in (("within 0.3 m", start[2]), ("all at 50 m", 50 * ray),
                    ("one of 60 at 1 km", one),
                    ("the same, triangulated",
                     triangulate((*start[:2], one), obs)[0])):
        for iters in (20, 300):
            out, costs = bundle_adjust((*start[:2], X), obs, hold(start),
                                       iters=iters)
            print(f"  {name:23}{iters:3d}{costs[-1]:10.1f}"
                  f"{error(out, truth):12.2f} m")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
