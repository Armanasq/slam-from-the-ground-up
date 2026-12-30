"""slamfoundry.factors, design row 2.1. Known answers: central differences for every Jacobian at random and near-singular
points (<= 1e-6), GTSAM 4.2's own factor Jacobians (<= 1e-9), and a planted wrong Jacobian that the checker must catch."""
import gtsam
import numpy as np
import pytest
import lie_reference as ref
from slamfoundry import ba, factors as fa, lie, opt
from slamfoundry.core import lie as cl

M = 200                                                          # instances per case
P = lie.GTSAM_PERM


def unit(rng, n=3):
    a = rng.normal(size=(M, n))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def rotations(G, angle, rng):
    """Tangents of G whose rotation part has the given angles (M,) about random axes, the rest N(0, 1) (scale 0.3)."""
    x = rng.normal(size=(M, G.dim))
    if G.name == "SE(2)":
        x[:, 2] = angle * rng.choice([-1, 1], M)
    else:
        x[:, 3:6] = angle[:, None] * unit(rng)
        x[:, 6:] *= 0.3
    return x


ANGLES = {"random": lambda r: r.uniform(0.1, 3.0, M), "small": lambda r: 10 ** r.uniform(-12, -6, M),
          "near pi": lambda r: np.pi - 10 ** r.uniform(-4, -2, M)}


def pose_cases(G, where, rng):
    """Prior, between and position factors whose residual rotation is of the given kind, and their values."""
    Xi, D = (G.exp(rotations(G, rng.uniform(0.1, 3.0, M), rng)) for _ in range(2))
    E = G.exp(rotations(G, ANGLES[where](rng), rng))               # the residual's group element
    Xj = Xi @ D
    noise = fa.Noise.sigmas(np.ones(G.dim))
    v = {"x": np.concatenate([Xi, Xj])}
    i, j = np.arange(M), np.arange(M, 2 * M)
    fs = [fa.Prior(G, "x", i, Xi @ G.inv(E), noise), fa.Between(G, "x", i, j, D @ G.inv(E), noise)]
    if G.name != "Sim(3)":
        k = 2 if G.name == "SE(2)" else 3
        fs.append(fa.Position(G, "x", i, rng.normal(size=(M, k)), fa.Noise.sigmas(np.ones(k))))
    return fs, v


@pytest.mark.parametrize("where", ANGLES)
@pytest.mark.parametrize("G", [cl.SE2, cl.SE3, cl.Sim3], ids=lambda G: G.name)
def test_pose_factors_against_central_differences(G, where):
    fs, v = pose_cases(G, where, np.random.default_rng([2100, G.dim]))
    for f in fs:
        e = fa.check_factor(f, v, {"x": G})
        print(f"{G.name} {where} {type(f).__name__}: {e:.1e}")
        assert e <= 1e-6, type(f).__name__


def test_the_checker_catches_a_wrong_jacobian():
    class Wrong(fa.Between):
        def error(self, Xi, Xj, jac=True):
            r, (Ji, Jj) = super().error(Xi, Xj)
            Ji = Ji.copy(); Ji[:, 0, 5] *= 1 + 1e-4                # one entry of 72, wrong by 1e-4
            return r, [Ji, Jj]
    rng = np.random.default_rng(2101)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b = fs[1]
    w = Wrong(cl.SE3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), b.noise)
    assert fa.check_factor(b, v, {"x": cl.SE3}) <= 1e-6 < fa.check_factor(w, v, {"x": cl.SE3})


def gtsam_blocks(f, vals, dims):
    """Jacobian blocks of a GTSAM factor in its own key order (unit noise)."""
    A, _ = f.linearize(vals).jacobian()
    return np.split(A, np.cumsum(dims)[:-1], axis=1)


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("where", ANGLES)
def test_se3_factors_against_gtsam(where):
    """Stock GTSAM leaves Jr^-1 out (exact=False); a reference Jr^-1(r) puts it back (exact=True). For random angles
    that reference is GTSAM's Pose3.LogmapDerivative. At small angles and near pi GTSAM 4.2's is itself wrong by up to
    1e-9 and 6e-5 (tools/compare_logmap.py, against mpmath), above this bound, so there it is mpmath's."""
    rng = np.random.default_rng([2102, len(where)])
    fs, v = pose_cases(cl.SE3, where, rng)
    unit6, worst = gtsam.noiseModel.Unit.Create(6), dict(stock=0.0, exact=0.0, position=0.0)
    for f in fs[:2]:
        x = f.gather(v)
        r, J = f.error(*x)
        f.exact = False
        J0 = f.error(*x)[1]
        for m in range(M):
            vals, Z = gtsam.Values(), gtsam.Pose3(cl.inv_se3(f.Zinv[m]))
            for k in range(len(x)):
                vals.insert(k, gtsam.Pose3(x[k][m]))
            g = gtsam.PriorFactorPose3(0, Z, unit6) if len(x) == 1 else gtsam.BetweenFactorPose3(0, 1, Z, unit6)
            A = gtsam_blocks(g, vals, [6] * len(x))
            E = gtsam.Pose3(cl.exp_se3(r[m]))
            Ji = P.T @ gtsam.Pose3.LogmapDerivative(E) @ P if where == "random" else None
            if where != "random" and m % 10 == 0:                      # mpmath takes 50 ms
                Ji = ref.jacobians("SE(3)", r[m])["jr_inv"]
            for k in range(len(x)):
                a = P.T @ A[k] @ P
                worst["stock"] = max(worst["stock"], rel(J0[k][m], a))
                if Ji is not None:
                    worst["exact"] = max(worst["exact"], rel(J[k][m], Ji @ a))
    f, X = fs[2], v["x"][:M]
    for m in range(M):
        vals = gtsam.Values(); vals.insert(0, gtsam.Pose3(X[m]))
        g = gtsam.GPSFactor(0, f.z[m], gtsam.noiseModel.Unit.Create(3))
        worst["position"] = max(worst["position"], rel(f.error(X)[1][0][m], gtsam_blocks(g, vals, [6])[0] @ P))
    print(where, {k: f"{e:.1e}" for k, e in worst.items()})
    assert max(worst.values()) <= 1e-9


def test_sim3_between_at_scale_one_is_the_se3_factor():
    rng = np.random.default_rng(2103)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b = fs[1]
    s = fa.Between(cl.Sim3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), fa.Noise.sigmas(np.ones(7)))
    (r, J), (rs, Js) = b.error(*b.gather(v)), s.error(*s.gather(v))
    assert np.abs(rs[:, :6] - r).max() < 1e-12 and np.abs(rs[:, 6]).max() < 1e-12
    assert all(np.abs(a[:, :6, :6] - c).max() < 1e-11 for a, c in zip(Js, J))


def test_noise_forms_agree_and_reject_a_singular_covariance():
    rng = np.random.default_rng(2104)
    A = rng.normal(size=(5, 3, 3)); C = A @ np.swapaxes(A, 1, 2) + 0.1 * np.eye(3)
    r, J = rng.normal(size=(5, 3)), rng.normal(size=(5, 3, 6))
    want = np.array([x @ np.linalg.solve(c, x) for x, c in zip(r, C)])
    for n in (fa.Noise.cov(C), fa.Noise.info(np.linalg.inv(C))):
        assert np.allclose(np.sum(n.whiten(r) ** 2, 1), want, rtol=1e-10)
        W = n.whiten(J)
        assert np.allclose(np.swapaxes(W, 1, 2) @ W, np.swapaxes(J, 1, 2) @ np.linalg.solve(C, J), rtol=1e-9)
    s = rng.uniform(0.1, 2, (5, 3))
    D = fa.Noise.cov(np.array([np.diag(x**2) for x in s]))
    assert np.allclose(fa.Noise.sigmas(s).whiten(J), D.whiten(J)) and np.allclose(fa.Noise.sigmas(s).whiten(r), D.whiten(r))
    with pytest.raises(np.linalg.LinAlgError):
        fa.Noise.cov(np.diag([1.0, 1.0, 0.0]))


def test_linearize_is_whitened_and_the_kernel_belongs_to_the_factor():
    rng = np.random.default_rng(2105)
    fs, v = pose_cases(cl.SE3, "random", rng)
    b, s = fs[1], np.array([0.1] * 3 + [0.02] * 3)
    f = fa.Between(cl.SE3, "x", b.keys[0][1], b.keys[1][1], cl.SE3.inv(b.Zinv), fa.Noise.sigmas(s), opt.huber(1.345))
    r, J = f.linearize(v)
    raw, Jraw = b.error(*b.gather(v))
    assert np.allclose(r, raw / s) and np.allclose(J[0], Jraw[0] / s[:, None]) and np.array_equal(r, f.residual(v))
    assert f.kernel.name == "Huber(1.345)"


# ---------------- reprojection: pinhole, stereo and BAL ----------------

K = np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1.0]])


def reprojection(kind, where, rng):
    """One factor of M observations; the point is 2 to 40 m ahead ("random") or 0.05 to 0.2 m ("near plane"), within
    30 deg of the optical axis; the camera pose has a rotation up to 3 rad, or below 1e-6 rad ("small")."""
    a = ANGLES["small" if where == "small" else "random"](rng)
    T = cl.exp_se3(rotations(cl.SE3, a, rng))
    d = rng.uniform(0.05, 0.2, M) if where == "near plane" else rng.uniform(2, 40, M)
    Xc = np.c_[d[:, None] * rng.uniform(-0.55, 0.55, (M, 2)), d]
    if kind == "bal":
        Xc[:, 2] *= -1
    X = np.einsum("nij,nj->ni", cl.inv_se3(T)[:, :3, :3], Xc - T[:, :3, 3])
    i, v = np.arange(M), {"T": T, "X": X}
    if kind == "bal":
        v["c"] = np.c_[rng.uniform(400, 900, M), rng.normal(0, 0.1, M), rng.normal(0, 0.05, M)]
        return ba.BalReprojection(i, i, rng.normal(size=(M, 2)), fa.Noise.sigmas(np.ones(2))), v
    z = rng.uniform(0, 600, (M, 3 if kind == "stereo" else 2))
    if kind == "stereo":
        z[::5, 2] = np.nan                                       # no match in the right image: a zero third row
    return ba.Reprojection(i, i, z, fa.Noise.sigmas(np.ones(z.shape[1])), K, 0.54 if kind == "stereo" else None), v


CAMERAS = {"T": cl.SE3, "X": 3, "c": 3}


@pytest.mark.parametrize("where", ["random", "small", "near plane"])
@pytest.mark.parametrize("kind", ["pinhole", "stereo", "bal"])
def test_reprojection_against_central_differences(kind, where):
    f, v = reprojection(kind, where, np.random.default_rng([2110, len(kind), len(where)]))
    e = fa.check_factor(f, v, CAMERAS)
    print(f"{kind} {where}: {e:.1e}")
    assert e <= 1e-6


@pytest.mark.parametrize("where", ["random", "small", "near plane"])
@pytest.mark.parametrize("kind", ["pinhole", "stereo", "bal"])
def test_reprojection_against_gtsam(kind, where):
    """GTSAM moves T_WC, slamfoundry T_CW: T_CW Exp(d) = (T_WC Exp(-Ad(T_CW) d))^-1, so J_CW = -J_WC Ad(T_CW). GTSAM's stereo
    rows are (u_L, u_R, v); its Bundler camera looks along +z, so BAL's axes and the measured y are flipped."""
    f, v = reprojection(kind, where, np.random.default_rng([2120, len(kind), len(where)]))
    x = f.gather(v)
    r, J = f.error(*x)
    F = np.diag([1.0, -1, -1, 1])
    worst = dict(r=0.0, J=0.0)
    for m in range(M):
        T, X, g = x[0][m], x[-1][m], gtsam.Values()
        g.insert(1, X)
        rows, flip = [0, 1], np.eye(2)
        if kind == "bal":
            T, flip = F @ T, np.diag([1.0, -1])
            g.insert(0, gtsam.PinholeCameraCal3Bundler(gtsam.Pose3(cl.inv_se3(T)), gtsam.Cal3Bundler(*x[1][m], 0, 0)))
            gf = gtsam.GeneralSFMFactorCal3Bundler(flip @ f.z[m], gtsam.noiseModel.Unit.Create(2), 0, 1)
        else:
            g.insert(0, gtsam.Pose3(cl.inv_se3(T)))
            if kind == "stereo":
                if np.isnan(f.z[m, 2]):
                    continue
                rows, flip = [0, 2, 1], np.eye(3)
                gf = gtsam.GenericStereoFactor3D(gtsam.StereoPoint2(*f.z[m][rows]), gtsam.noiseModel.Unit.Create(3), 0, 1,
                                                 gtsam.Cal3_S2Stereo(K[0, 0], K[1, 1], 0, K[0, 2], K[1, 2], 0.54))
            else:
                gf = gtsam.GenericProjectionFactorCal3_S2(f.z[m], gtsam.noiseModel.Unit.Create(2), 0, 1,
                                                          gtsam.Cal3_S2(K[0, 0], K[1, 1], 0, K[0, 2], K[1, 2]))
        A, b = gf.linearize(g).jacobian()
        A, b = flip @ A[rows], flip @ b[rows]
        want = [-A[:, :6] @ P @ cl.Ad_se3(T)] + ([A[:, 6:9]] if kind == "bal" else []) + [A[:, -3:]]
        worst["r"] = max(worst["r"], rel(r[m], -b))
        worst["J"] = max(worst["J"], *(rel(j[m], w) for j, w in zip(J, want)))
    print(kind, where, {k: f"{e:.1e}" for k, e in worst.items()})
    assert max(worst.values()) <= 1e-9


def test_check_factor_does_not_pass_a_jacobian_that_is_nan():
    """A distance has no derivative at the point itself: 0 / 0. max(0.0, nan) is 0.0, a perfect score."""
    class Distance:
        keys = [("x", np.array([0]))]

        def gather(self, values):
            return [values["x"][self.keys[0][1]]]

        def error(self, x, jac=True):
            n = np.linalg.norm(x, axis=1)
            with np.errstate(invalid="ignore"):
                return n[:, None], [(x / n[:, None])[:, None, :]] if jac else None
    f, R2 = Distance(), 2                                        # a plain vector with two entries
    assert fa.check_factor(f, {"x": np.array([[3.0, 4.0]])}, {"x": R2}) < 1e-6
    assert fa.check_factor(f, {"x": np.zeros((1, 2))}, {"x": R2}) == np.inf


def test_check_factor_on_a_block_that_is_all_zero():
    """Known answers by hand: a constant residual has the zero block; r = x has not. A zero block is nothing to be relative to, and 0 / 0 in one sample
    once hid the wrong block of another: max(0.0, nan) is 0.0. sqrt has no value within h of 0."""
    class F:
        keys = [("x", np.array([0, 1]))]

        def __init__(self, r, J):
            self.r, self.J = r, np.array(J, float).reshape(2, 1, 1)

        def gather(self, values):
            return [values["x"]]

        def error(self, x, jac=True):
            with np.errstate(invalid="ignore"):
                return self.r(x), [self.J] if jac else None
    x = {"x": np.array([[2.0], [3.0]])}
    assert fa.check_factor(F(lambda x: np.full((2, 1), 5.0), [0, 0]), x, {"x": 1}) == 0
    assert fa.check_factor(F(lambda x: x, [0, 0]), x, {"x": 1}) >= 0.5
    assert fa.check_factor(F(lambda x: np.where(x < 2.5, 5.0, x), [0, 2]), x, {"x": 1}) >= 0.4       # sample 0 right and zero, sample 1 wrong
    assert fa.check_factor(F(np.sqrt, [0, 0]), {"x": np.zeros((2, 1))}, {"x": 1}) == np.inf


def test_noise_refuses_what_is_no_noise():
    C = np.array([[4.0, 1.0], [1.0, 2.0]])
    for s in ([0.05, 0.0], [0.05, -1.0], [0.05, np.nan]):
        with pytest.raises(ValueError, match="positive"):
            fa.Noise.sigmas(s)
    assert np.array_equal(fa.Noise.sigmas([0.5, np.inf]).L, [2.0, 0.0])                         # a row that says nothing
    for make in (fa.Noise.cov, fa.Noise.info):
        with pytest.raises(ValueError, match="symmetric"):
            make(np.linalg.cholesky(C))                                                         # the whitener's own shape
        make(np.linalg.inv(np.linalg.inv(C.astype(np.float32))))                                # symmetric up to rounding
        assert make(np.stack([C, 1e-6 * C])).L.shape == (2, 2, 2)
    with pytest.raises(TypeError, match="Noise.cov"):
        fa.Prior(cl.SE2, "x", [0], np.eye(3)[None], np.eye(3))


@pytest.mark.parametrize("G, k", [(cl.SE2, 2), (cl.SE3, 3)], ids=["SE(2)", "SE(3)"])
def test_position_with_a_lever_arm(G, k):
    """The antenna's place by GTSAM's transformFrom, a body that turns on the spot, and Jacobians by differences."""
    rng = np.random.default_rng(2102)
    X, z, arm = G.exp(rotations(G, rng.uniform(0.1, 3.0, M), rng)), rng.normal(size=(M, k)), rng.normal(size=(M, k))
    unit_noise = fa.Noise.sigmas(np.ones(k))
    f = fa.Position(G, "x", np.arange(M), z, unit_noise, arm=arm)
    pose = (lambda T: gtsam.Pose3(T)) if k == 3 else (lambda T: gtsam.Pose2(T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])))
    antenna = np.array([pose(T).transformFrom(a) for T, a in zip(X, arm)])
    assert abs(f.error(X)[0] - (antenna - z)).max() < 1e-12
    assert fa.check_factor(f, {"x": X}, {"x": G}) <= 1e-6
    one = fa.Position(G, "x", np.arange(M), z, unit_noise, arm=arm[0])                       # one arm for all rows
    assert abs(one.error(X)[0] - [(pose(T).transformFrom(arm[0])) - y for T, y in zip(X, z)]).max() < 1e-12
    with pytest.raises(ValueError, match="arm"):
        fa.Position(G, "x", np.arange(M), z, unit_noise, arm=np.zeros(k + 1))
