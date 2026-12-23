"""Chapter 09 from scratch: the relative pose of two cameras from
matches, some of them wrong. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2  # only to check our answers
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
Ki = np.linalg.inv(K)
T0 = np.array([0.6, 0.1, 0.3])  # camera 2 in the frame of camera 1


def hom(u):
    """(n, 2) points to (n, 3) homogeneous ones."""
    return np.c_[u, np.ones(len(u))]


def spread(u):
    """The matrix that moves the centre to 0, mean distance to sqrt 2."""
    c = u.mean(0)
    s = np.sqrt(2) / np.linalg.norm(u - c, axis=1).mean()
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def rows(u1, u2):
    """The (n, 9) matrix A with A f = 0 for hom(u1) F hom(u2) = 0."""
    return (hom(u1)[:, :, None] * hom(u2)[:, None, :]).reshape(-1, 9)


def eight_point(u1, u2, normalise=True):
    """F (3, 3) of rank 2 from n >= 8 matches (n, 2)."""
    T1, T2 = (spread(u1), spread(u2)) if normalise else (np.eye(3),) * 2
    A = rows((hom(u1) @ T1.T)[:, :2], (hom(u2) @ T2.T)[:, :2])
    U, s, Vt = np.linalg.svd(np.linalg.svd(A)[2][-1].reshape(3, 3))
    F = T1.T @ (U * [s[0], s[1], 0]) @ Vt @ T2
    return F / np.linalg.norm(F)


def distance(F, u1, u2):
    """Pixels from point to epipolar line, the larger of both images."""
    l1, l2 = hom(u2) @ F.T, hom(u1) @ F
    e = np.abs((hom(u1) * l1).sum(1))
    return e / np.minimum(np.linalg.norm(l1[:, :2], axis=1),
                          np.linalg.norm(l2[:, :2], axis=1))


def draws(w, s, p):
    """Samples of s matches until one is clean with probability p, when a
    share w of the matches is right."""
    if w >= 1:
        return 1.0
    return np.log(1 - p) / np.log1p(-(w**s)) if w > 0 else np.inf


def ransac(u1, u2, rng, thr=2.0, p=0.999, most=20000, fit=eight_point,
           off=distance, size=8):
    """F, or another model, its inliers (n,), and the number of samples."""
    best, k, need = np.zeros(len(u1), bool), 0, most
    while k < min(need, most):
        k += 1
        some = rng.choice(len(u1), size, replace=False)
        ok = off(fit(u1[some], u2[some]), u1, u2) < thr
        if ok.sum() > best.sum():
            best, need = ok, draws(ok.mean(), size, p)
    for _ in range(10):  # fit to all inliers until they stay the same
        F, old = fit(u1[best], u2[best]), best
        best = off(F, u1, u2) < thr
        if (best == old).all():
            break
    return F, best, k


def triangulate(R, t, x1, x2):
    """Points (n, 3) in camera 1 from rays (n, 2) in both cameras."""
    P1, P2 = np.eye(3, 4), np.c_[R.T, -R.T @ t]
    A = np.stack([x[:, i, None] * P[2] - P[i]
                  for x, P in ((x1, P1), (x2, P2)) for i in (0, 1)], 1)
    X = np.linalg.svd(A)[2][:, -1]
    return X[:, :3] / X[:, 3:]


def motion(F, u1, u2):
    """R and t of X1 = R X2 + t with |t| = 1, and for each of the four
    candidates how many points it puts in front of both cameras."""
    U, _, Vt = np.linalg.svd(K.T @ F @ K)
    U, Vt = U * np.linalg.det(U), Vt * np.linalg.det(Vt)
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    x1, x2 = ((u - K[:2, 2]) / K[0, 0] for u in (u1, u2))
    four, front = [], []
    for R in (U @ turn @ Vt, U @ turn.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate(R, t, x1, x2)
            four.append((R, t))
            ahead = (X[:, 2] > 0) & (((X - t) @ R)[:, 2] > 0)
            front.append(int(ahead.sum()))
    return *four[np.argmax(front)], front


def cross(t):
    """The matrix with cross(t) v = t x v."""
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def refine(R, t, u1, u2):
    """Minimise the distances to the lines over the 5 numbers of (R, t)."""
    side = np.linalg.svd(t[None])[2][1:]  # both perpendicular to t

    def pose(d):
        s = t + d[3:] @ side
        turn = Rotation.from_rotvec(d[:3]).as_matrix()
        return R @ turn, s / np.linalg.norm(s)

    def r(d):
        Rd, td = pose(d)
        F = Ki.T @ cross(td) @ Rd @ Ki
        l1, l2 = hom(u2) @ F.T, hom(u1) @ F
        size = np.sqrt((l1[:, :2] ** 2).sum(1) + (l2[:, :2] ** 2).sum(1))
        return (hom(u1) * l1).sum(1) / size

    return pose(least_squares(r, np.zeros(5)).x)


def parallax(R, u1, u2):
    """Median motion in pixels that is left when the turn is undone."""
    return np.median(moved(K @ R @ Ki, u1, u2))


def homography(u1, u2):
    """H (3, 3) with hom(u1) ~ H hom(u2), from n >= 4 matches."""
    T1, T2 = spread(u1), spread(u2)
    a, b = hom(u1) @ T1.T, hom(u2) @ T2.T
    o = np.zeros_like(b)
    A = np.r_[np.c_[b, o, -a[:, :1] * b], np.c_[o, b, -a[:, 1:2] * b]]
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    return np.linalg.inv(T1) @ H @ T2


def moved(H, u1, u2):
    """Pixels in image 1 from u1 to where H puts u2."""
    v = hom(u2) @ H.T
    return np.linalg.norm(u1 - v[:, :2] / v[:, 2:], axis=1)


def from_plane(H, u1, u2):
    """All (R, t / d, n) of H = R + t n' / d with a plane, normal n, that
    every match sees in front of camera 2."""
    x1, x2, G = hom(u1) @ Ki.T, hom(u2) @ Ki.T, Ki @ H @ K
    G = G * np.sign((x1 * (x2 @ G.T)).sum())  # depths are positive
    s, V = np.linalg.eigh(G.T @ G)  # smallest first
    G, s = G / np.sqrt(s[1]), s / s[1]
    found = []
    for sign in (1, -1):
        # v2 and w span a plane in which G keeps every length
        w = np.sqrt(1 - s[0]) * V[:, 2] + sign * np.sqrt(s[2] - 1) * V[:, 0]
        A = np.c_[V[:, 1], w / np.linalg.norm(w)]
        A = np.c_[A, np.cross(*A.T)]
        B = G @ A
        R = np.c_[B[:, :2], np.cross(B[:, 0], B[:, 1])] @ A.T
        for n in (A[:, 2], -A[:, 2]):
            if (x2 @ n > 0).all():
                found.append((R, (G - R) @ n, n))
    return found


def decide(u1, u2, rng):
    """The model that the matches support, and its R and t, or None."""
    F, ok, _ = ransac(u1, u2, rng)
    share = 0.45 / 0.55 * ok.mean()  # what a wall must explain at least
    H, on, _ = ransac(u1, u2, rng, most=draws(share, 4, 0.999),
                      fit=homography, off=moved, size=4)
    wall = on.mean() >= share
    a, b = (u[on if wall else ok] for u in (u1, u2))
    G = Ki @ H @ K / np.cbrt(np.linalg.det(H))  # its nearest rotation
    R = Rotation.from_matrix(G).as_matrix() if wall else motion(F, a, b)[0]
    if parallax(R, a, b) < 2:
        return "turn", None, None
    poses = from_plane(H, a, b) if wall else [motion(F, a, b)]
    if len(poses) != 1:
        return "unclear", None, None
    R, t, _ = poses[0]
    R, t = refine(R, t / np.linalg.norm(t), a, b)
    return "wall" if wall else "room", R, t


def scene(t=T0, n=300, wrong=0.3, noise=0.5, flat=False, seed=0):
    """u1, u2, the true R, and which of the matches are right."""
    rng = np.random.default_rng(seed)
    R = Rotation.from_rotvec(np.radians([2, 8, -3])).as_matrix()
    u1 = rng.uniform([40, 40], [600, 440], (n, 2))
    z = rng.uniform(4, 12, n)
    if flat:  # on a plane 1 / z is linear in the pixel
        z = 8 / (1 + 0.001 * (u1[:, 0] - 320))
    X1 = hom(u1) @ Ki.T * z[:, None]
    p = (X1 - t) @ R @ K.T
    u2 = p[:, :2] / p[:, 2:] + rng.normal(0, noise, (n, 2))
    right = np.arange(n) >= wrong * n
    u2[~right] = rng.uniform([0, 0], [640, 480], (n, 2))[~right]
    return u1 + rng.normal(0, noise, (n, 2)), u2, R, right


def angle(a, b):
    """Degrees between unit vectors. arccos(a b) is blind below 1e-6."""
    return np.degrees(2 * np.arcsin(np.linalg.norm(a - b, axis=-1) / 2))


def errors(R, t, R0):
    """Degrees from the true rotation and from the true direction."""
    turn = np.linalg.norm(Rotation.from_matrix(R.T @ R0).as_rotvec())
    return np.degrees(turn), angle(t, T0 / np.linalg.norm(T0))


def test_lines_by_hand():
    def F(t):
        return Ki.T @ cross(t) @ Ki

    # a move to the side, no turn: lines are image rows
    u1, u2 = np.array([[100.0, 50]]), np.array([[80.0, 53]])
    np.testing.assert_allclose(distance(F([1.0, 0, 0]), u1, u2), 3)
    # a move ahead: lines run through the centre. u1 is 100 px from it,
    # u2 200 px in a direction with sine 0.8 to that: 80 and 160 px
    u1, u2 = K[:2, 2] + [[100.0, 0]], K[:2, 2] + [[120.0, 160]]
    np.testing.assert_allclose(distance(F([0, 0, 1.0]), u1, u2), 160)


def test_eight_point_against_opencv():
    # findFundamentalMat reads its points in single precision
    u1, u2 = (u.astype(np.float32) for u in scene(wrong=0)[:2])
    F = eight_point(u1.astype(float), u2.astype(float))
    ref = cv2.findFundamentalMat(u2, u1, cv2.FM_8POINT)[0]
    ref *= np.sign((F * ref).sum()) / np.linalg.norm(ref)
    np.testing.assert_allclose(F, ref, atol=1e-9)


def test_exact_matches_give_the_motion():
    u1, u2, R0, _ = scene(wrong=0, noise=0)
    for sign in (1, -1):  # F has no sign
        R, t, front = motion(sign * eight_point(u1, u2), u1, u2)
        assert max(errors(R, t, R0)) < 1e-9
        assert sorted(front) == [0, 0, 0, 300]
    x1, x2 = ((u - K[:2, 2]) / 500 for u in (u1, u2))
    X = triangulate(R, t, x1, x2)
    for x, v in ((x1, X), (x2, (X - t) @ R)):
        np.testing.assert_allclose(v[:, :2] / v[:, 2:], x, atol=1e-9)


def test_wrong_matches_and_a_poor_start():
    u1, u2, R0, right = scene(noise=0)
    F, ok, k = ransac(u1, u2, np.random.default_rng(0), thr=1e-3)
    np.testing.assert_array_equal(ok, right)
    assert k >= np.log(0.001) / np.log(1 - 0.7**8)
    assert max(errors(*motion(F, u1[ok], u2[ok])[:2], R0)) < 1e-9
    R, start = R0 @ R0, np.array([0.8, 0, 0.6])  # 8.8 degrees too far
    out = refine(R, start, u1[ok], u2[ok])
    assert max(errors(*out, R0)) < 1e-6 < max(errors(R, start, R0))


def test_draws_as_printed():
    assert abs(draws(0.5, 4, 0.9) - 35.7) < 0.05  # Fischler and Bolles
    assert draws(1 / 132, 8, 0.999) > 1e16


def test_plane_leaves_three_directions():
    for flat, rank in ((False, 8), (True, 6)):
        u1, u2, _, _ = scene(wrong=0, noise=0, flat=flat)
        a, b = ((hom(u) @ spread(u).T)[:, :2] for u in (u1, u2))
        s = np.linalg.svd(rows(a, b), compute_uv=False)
        assert (s > 1e-9 * s[0]).sum() == rank


def test_wall_by_hand():
    # scene's wall is n X = 8 in camera 1 with n = (0.5, 0, 1)
    u1, u2, R0, _ = scene(wrong=0, noise=0, flat=True)
    H = homography(u1, u2)
    assert moved(H, u1, u2).max() < 1e-9
    (R, t, n), = from_plane(-H, u1, u2)  # H has no sign either
    n1 = np.array([0.5, 0, 1]) / np.sqrt(1.25)
    d = 8 / np.sqrt(1.25) - n1 @ T0  # from camera 2 to the wall
    np.testing.assert_allclose(np.c_[R, t, n], np.c_[R0, T0 / d, n1 @ R0],
                               atol=1e-10)


def main():
    u1, u2 = scene(wrong=0)[:2]
    ab = [(hom(u) @ spread(u).T)[:, :2] for u in (u1, u2)]
    s = [np.linalg.svd(rows(*u))[1] for u in ((u1, u2), ab)]
    print("condition number in pixels {:.0e}, scaled {:.0e}".format(
        *((x[0] / x[7]) ** 2 for x in s)))
    print("10 scenes   inliers  in front   turn  direction  refined"
          "  unscaled  parallax")
    for name, kw in (("room", {}), ("flat wall", {"flat": True}),
                     ("wall, clean", {"flat": True, "wrong": 0}),
                     ("turn only", {"t": np.zeros(3)})):
        out, told = [], []
        for seed in range(10):
            u1, u2, R0, _ = scene(seed=seed, **kw)
            F, ok, _ = ransac(u1, u2, np.random.default_rng(seed))
            a, b = u1[ok], u2[ok]
            R, t, front = motion(F, a, b)
            raw = motion(eight_point(a, b, normalise=False), a, b)
            out.append((ok.sum(), max(front), *errors(R, t, R0),
                        errors(*refine(R, t, a, b), R0)[1],
                        errors(*raw[:2], R0)[1], parallax(R, a, b)))
            word, *best = decide(u1, u2, np.random.default_rng(seed))
            told.append(word if best[1] is None else
                        f"{word} {errors(*best, R0)[1]:.1f}")
        m = np.median(out, 0)
        m[3:6] *= np.nan if name == "turn only" else 1  # no direction
        print(f"{name:<11} {m[0]:7.0f} {m[1]:9.0f} {m[2]:6.2f} {m[3]:10.1f}"
              f" {m[4]:8.1f} {m[5]:9.1f} {m[6]:6.1f} px")
        print("    decided:", ", ".join(told[:5]))
    t = []
    for F, ok, _ in (ransac(u1, u2, np.random.default_rng(k))
                     for k in range(20)):
        t.append(motion(F, u1[ok], u2[ok])[1])
    apart = np.median(angle(np.array(t[:10]), np.array(t[10:])))
    print(f"turn only, same matches, 10 pairs of RANSAC seeds: directions "
          f"{apart:.0f} degrees apart")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
