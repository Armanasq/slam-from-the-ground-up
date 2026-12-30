"""slamfoundry.direct against independent answers: images rendered analytically from a known warp or a known pose (no
image interpolation in the data), Baker and Matthews' printed inverse of an affine warp, and a known gain and bias."""
import numpy as np

from slamfoundry import direct, lie, pose


def texture(x, y):
    """A smooth band-limited pattern, evaluated exactly at any real coordinates."""
    return 128 + 40 * np.sin(0.21 * x + 0.13 * y) + 30 * np.cos(0.17 * x - 0.29 * y) + 20 * np.sin(0.05 * x * 0.9 + 0.4)


def render(fn, shape=(240, 320)):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    return fn(x, y)


def test_affine_inverse_matches_baker_matthews_eq_35():
    p = np.array([0.03, -0.02, 0.05, -0.04, 2.5, -1.2])
    p1, p2, p3, p4, p5, p6 = p
    d = (1 + p1) * (1 + p4) - p2 * p3
    printed = np.array([-p1 - p1 * p4 + p2 * p3, -p2, -p3, -p4 - p1 * p4 + p2 * p3,
                        -p5 - p4 * p5 + p3 * p6, -p6 - p1 * p6 + p2 * p5]) / d
    assert np.allclose(direct.affine_params(np.linalg.inv(direct.affine_matrix(p))), printed, atol=1e-12)


def test_fa_and_ic_recover_a_known_affine_warp():
    c, size = np.array([160.0, 120.0]), 100
    p_true = np.array([0.02, -0.015, 0.01, -0.025, 2.3, -1.6])
    A = np.linalg.inv(direct.affine_matrix(p_true))
    T = render(texture)
    # I(c + W(x - c)) = T(x): I at y is T at c + W^-1(y - c), rendered exactly
    I = render(lambda x, y: texture(c[0] + A[0, 0] * (x - c[0]) + A[0, 1] * (y - c[1]) + A[0, 2],
                                    c[1] + A[1, 0] * (x - c[0]) + A[1, 1] * (y - c[1]) + A[1, 2]))
    for m in ("fa", "ic"):
        p, n_it = direct.align_affine(T, I, c, size, np.zeros(6), m, levels=0)
        assert direct.corner_rms(p, p_true, size) < 0.02, m
        assert (n_it.stop, n_it.converged) == ("step", True), m
        p, n_it = direct.align_affine(T, I, c, size, np.zeros(6), m, levels=0, iters=1)               # one step is not the end of it
        assert n_it == [1] and (n_it.stop, n_it.converged) == ("max_iter", False), m


def plane_scene(T21, gain=1.0, bias=0.0, shape=(240, 320)):
    """A fronto-parallel textured plane at Z = 8 m seen from camera 1 (identity) and camera 2 (X2 = T21 X1)."""
    K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    T12 = pose.inv_T(T21)

    def view(Tc1):                                         # Tc1: camera -> camera-1 frame
        def fn(x, y):
            d = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1) @ Tc1[:3, :3].T
            s = (8.0 - Tc1[2, 3]) / d[..., 2]
            X = Tc1[:3, 3] + s[..., None] * d
            return texture(40 * X[..., 0], 40 * X[..., 1])
        return render(fn, shape)
    return K, view(np.eye(4)), gain * view(T12) + bias


def test_align_se3_recovers_a_known_pose_and_brightness():
    T21 = pose.make_T(lie.exp_so3(np.array([0.004, -0.006, 0.003])), np.array([0.05, -0.03, 0.12]))
    K, I1, I2 = plane_scene(T21, gain=0.8, bias=12.0)
    rng = np.random.default_rng(1)
    u = np.c_[rng.uniform(20, 300, 600), rng.uniform(20, 220, 600)]
    z = np.full(len(u), 8.0)
    for m in ("ic", "fc"):
        T, (a, b), info = direct.align_se3(I1, I2, u, z, K, levels=2, method=m, iters=50)
        assert (info["stop"], info["converged"]) in (("step", True), ("cost", None)), (m, info["stop"])
        short = direct.align_se3(I1, I2, u, z, K, levels=0, method=m, iters=1)[2]
        assert (short["stop"], short["converged"]) == ("max_iter", False), m
        assert np.linalg.norm(T[:3, 3] - T21[:3, 3]) < 2e-3, m
        assert np.degrees(pose.rotation_angle(T[:3, :3].T @ T21[:3, :3])) < 0.01, m
        assert abs(a - np.log(0.8)) < 2e-3 and abs(b - 12.0) < 0.3, (m, a, b)


def test_ssd_surface_is_zero_at_the_true_shift():
    T = render(texture)
    I = render(lambda x, y: texture(x - 6.0, y + 4.0))      # I(x + (6, -4)) = T(x)
    s = direct.ssd_surface(T, I, (160, 120), 64, [(6.0, -4.0), (0.0, 0.0)], 0)
    assert s[0] < 1e-20 and s[1] > 100


def test_align_affine_stops_when_the_template_leaves_the_image():
    """Smoke run 1 crashed with a singular system: a warp started (or diverged) outside the image leaves no pixels."""
    T = render(texture)
    for m in ("fa", "ic"):
        p, n_it = direct.align_affine(T, T, (160, 120), 64, np.r_[0, 0, 0, 0, 500.0, 0], m, levels=2)
        assert np.all(np.isfinite(p)) and (n_it.stop, n_it.converged) == ("lost", False)



def test_align_se3_says_when_too_few_points_are_left():
    """A start 20 m to the side puts every point outside the second image; from the right start all 600 are used."""
    K, I1, I2 = plane_scene(np.eye(4))
    rng = np.random.default_rng(1)
    u = np.c_[rng.uniform(20, 300, 600), rng.uniform(20, 220, 600)]
    for start, lost in (([0, 0, 0], False), ([20, 0, 0], True)):
        info = direct.align_se3(I1, I2, u, np.full(600, 8.0), K, T21=pose.make_T(np.eye(3), start), levels=2)[2]
        assert info["lost"] is lost
        assert (info["stop"] == "lost") is lost and not (lost and info["converged"])
