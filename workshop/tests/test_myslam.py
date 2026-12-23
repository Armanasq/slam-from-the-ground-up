"""Tests with answers that do not come from myslam. Run in the folder
that holds myslam/: python -m pytest tests"""

import numpy as np
import scipy.linalg
from myslam.data import ate, rigid_fit
from myslam.frontend import Frame, backproject, project, refine_disparity
from myslam.geometry import (
    act,
    adjoint,
    exp_se3,
    hat,
    inv,
    log_se3,
    renormalise,
)
from myslam.loop import pose_graph
from myslam.mapping import Map, bundle_adjust
from myslam.tracking import match_projected, pose_step, solve_pose

K = np.array([[700.0, 0, 600], [0, 710, 180], [0, 0, 1]])
B = 0.54
# a camera far from the origin and turned: conventions matter there
FAR = exp_se3([30, -2, 80, 0.3, 2.0, -0.2])


def scene(seed=0, n=200):
    r = np.random.default_rng(seed)
    return r, np.column_stack(
        [r.uniform(-8, 8, n), r.uniform(-2, 2, n), r.uniform(5, 30, n)]
    )


def test_exp_is_the_matrix_exponential():
    xi = np.random.default_rng(0).uniform(-1, 1, (50, 6))
    xi[0] *= 1e-9  # the branch near zero
    M = np.zeros((50, 4, 4))
    M[:, :3, :3], M[:, :3, 3] = hat(xi[:, 3:]), xi[:, :3]
    assert np.allclose(
        exp_se3(xi), [scipy.linalg.expm(m) for m in M], atol=1e-12
    )
    assert np.allclose(log_se3(exp_se3(xi)), xi, atol=1e-12)


def test_inverse_and_adjoint():
    xi = np.random.default_rng(1).uniform(-1, 1, (20, 6))
    T = exp_se3(xi)
    assert np.allclose(inv(T), np.linalg.inv(T))
    assert np.allclose(
        T @ exp_se3(xi) @ inv(T),
        exp_se3((adjoint(T) @ xi[..., None])[..., 0]),
    )


def test_renormalise_repairs_a_rotation():
    M = FAR.copy()
    M[:3, :3] *= 1.001  # no longer orthogonal
    assert np.allclose(renormalise(M), FAR, atol=1e-12)


def test_rigid_fit_never_returns_a_mirror():
    r = np.random.default_rng(2)
    # a plane: the mirror image fits as well
    P = np.column_stack([r.normal(size=(30, 2)), np.zeros(30)])
    T = exp_se3([1, 2, 3, 0.3, -0.2, 0.9])
    R, t = rigid_fit(P, act(T, P))
    assert np.allclose(R, T[:3, :3]) and np.allclose(t, T[:3, 3])


def test_ate_ignores_the_choice_of_world():
    T = exp_se3(np.random.default_rng(3).uniform(-1, 1, (40, 6)))
    assert ate(T, exp_se3([5, 1, 2, 0.1, 0.2, 0.3]) @ T) < 1e-12


def test_projection_and_its_derivative():
    _, p = scene()
    z, J = project(p, K, B)
    assert np.allclose(backproject(z, K, B), p)
    for k, h in enumerate(1e-6 * np.eye(3)):
        assert np.allclose(
            (project(p + h, K, B)[0] - project(p - h, K, B)[0]) / 2e-6,
            J[:, :, k],
            atol=1e-5,
        )


def test_refined_disparity_on_a_shifted_image():
    x, y = np.meshgrid(np.arange(300.0), np.arange(60.0))
    image = lambda x: (
        (120 + 50 * np.sin(x / 3) + 40 * np.sin(y / 4 + x / 7))
        .round()
        .astype(np.uint8)
    )
    uv = np.column_stack([np.linspace(60, 240, 40), np.full(40, 30.0)])
    # the right image is d pixels to the left
    for d in np.arange(12, 13, 0.1):
        ur = refine_disparity(image(x), image(x + d), uv, uv[:, 0] - 12)
        assert (
            np.nanmax(np.abs(uv[:, 0] - ur - d)) < 0.15
            and np.isnan(ur).mean() < 0.2
        )


def test_pose_step_converges_quadratically():
    _, p = scene()
    X, z = act(inv(FAR), p), project(p, K, B)[0]
    T, error = exp_se3([0.02, 0.01, -0.02, 0.001, 0.002, -0.001]) @ FAR, []
    for _ in range(3):
        error.append(np.linalg.norm(log_se3(T @ inv(FAR))))
        T, _ = pose_step(T, X, z, np.ones(len(p)), K, B)
    # a slightly wrong Jacobian converges, but not like this
    assert error[1] < error[0] ** 2 and error[2] < 1e-8


def test_solve_pose_with_a_third_of_the_matches_wrong():
    r, p = scene()
    start = exp_se3([0.3, 0.1, 0.5, 0.02, 0.05, -0.01]) @ FAR
    z = project(p, K, B)[0]
    z[:60] += r.uniform(20, 80, (60, 3))
    z[100:120, 2] = np.nan  # 20 points without a stereo match
    T_est, good = solve_pose(start, act(inv(FAR), p), z, np.ones(200), K, B)
    assert np.allclose(T_est, FAR, atol=1e-8)
    assert good.sum() == 140 and not good[:60].any()


def looking_at(p, r):
    """A Frame with one keypoint per point p of the camera frame, in
    shuffled order, and the order used."""
    z, order = project(p, K, B)[0], r.permutation(len(p))
    desc = r.integers(0, 256, (len(p), 32), dtype=np.uint8)
    return (
        Frame(z[order, :2], z[order, 2], desc[order], np.ones(len(p))),
        desc,
        order,
    )


def test_search_finds_each_point_at_its_pixel():
    r, p = scene()
    frame, desc, order = looking_at(p, r)
    z = project(p, K, B)[0]
    seen = (
        (z[:, 0] >= 0) & (z[:, 0] < 1241) & (z[:, 1] >= 0) & (z[:, 1] < 376)
    )
    i, j = match_projected(
        act(inv(FAR), p), desc, frame, FAR, K, B, (376, 1241), radius=5
    )
    assert len(i) == seen.sum() and np.array_equal(order[j], i)


def test_new_points_reproject_where_they_were_measured():
    r, p = scene()
    frame, _, _ = looking_at(p, r)
    m = Map(K, B)
    m.add_keyframe(
        FAR, frame, np.zeros(0, int), np.zeros(0, int), max_depth=100
    )
    assert np.allclose(project(act(FAR, m.X[m.pt]), K, B)[0], m.z)


def test_bundle_adjustment_returns_to_the_truth():
    r, X = scene()
    T = exp_se3([[-0.8 * c, 0, 0, 0, 0.01 * c, 0] for c in range(6)])
    ci, pi = (
        a.ravel() for a in np.meshgrid(range(6), range(200), indexing="ij")
    )
    z = project(act(T[ci], X[pi]), K, B)[0]
    fixed = np.arange(6) == 0
    d = r.normal(size=(6, 6)) * 0.02 * ~fixed[:, None]
    T1, X1, _ = bundle_adjust(
        exp_se3(d) @ T,
        X + 0.2 * r.normal(size=X.shape),
        ci,
        pi,
        z,
        np.ones(len(ci)),
        K,
        B,
        fixed,
        30,
    )
    assert np.allclose(T1, T, atol=1e-9) and np.allclose(X1, X, atol=1e-8)


def test_pose_graph_closes_a_circle():
    r = np.random.default_rng(4)
    T = [np.eye(4)]
    for _ in range(29):
        T.append(T[-1] @ exp_se3([1, 0, 0, 0, 0, 2 * np.pi / 30]))
    T = np.array(T)
    edges = [
        (i, (i + 1) % 30, inv(T[i]) @ T[(i + 1) % 30], np.ones(6))
        for i in range(30)
    ]
    start = T @ exp_se3(
        np.r_[np.zeros((1, 6)), 0.1 * r.normal(size=(29, 6))]
    )
    assert np.allclose(pose_graph(start, edges), T, atol=1e-9)
