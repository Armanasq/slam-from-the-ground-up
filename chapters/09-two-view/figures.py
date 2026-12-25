"""The drawings of chapter 09: geometry, one simulation, and two pairs of KITTI 00. Usage: python chapters/09-two-view/figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import camera as cam, datasets, features as ft, pose, twoview as tv

R = Results(__file__)
K = datasets.kitti_calib("00")["P0"][:, :3]
Ki = np.linalg.inv(K)
cv2.setNumThreads(1)


def ry(deg):
    return pose.rotvec_to_R(np.radians([0, deg, 0]))


def matches(i, j, cam_j=0):
    """SIFT matches of two KITTI 00 images as in the lab: 2000 features, ratio test at 0.8."""
    im = [cv2.imread(str(datasets.kitti_dir() / f"image_{c}" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for k, c in ((i, 0), (j, cam_j))]
    s = cv2.SIFT_create(2000)
    (k1, d1), (k2, d2) = s.detectAndCompute(im[0], None), s.detectAndCompute(im[1], None)
    m = [a for a, b in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if a.distance < 0.8 * b.distance]
    return im[0], np.array([k1[a.queryIdx].pt for a in m]), np.array([k2[a.trainIdx].pt for a in m])


def camera_mark(ax, c, Rc, col, size=0.3):
    """A camera seen from above: the triangle of its field of view. c = (x, z) of the centre, Rc its orientation."""
    p = np.array([[0, 0, 0], [-0.6, 0, 1], [0.6, 0, 1], [0, 0, 0]]) * size @ Rc.T
    ax.plot(c[0] + p[:, 0], c[1] + p[:, 2], color=col, lw=1.8, zorder=4)


def epipolar_lines():
    """The epipolar lines of real matches: a sideways baseline and a forward one."""
    T = datasets.kitti_poses("00")
    fwd = pose.inv_T(T[1000]) @ T[1002]
    side = np.eye(4)
    side[0, 3] = cam.stereo_from_P(datasets.kitti_calib("00")["P0"], datasets.kitti_calib("00")["P1"])[1]
    f, ax = plt.subplots(2, 1, figsize=(8, 5.4))
    for a, j, c, T12, title in ((ax[0], 1000, 1, side, "left and right camera, one instant"), (ax[1], 1002, 0, fwd, "one camera, two frames later")):
        img, u1, u2 = matches(1000, j, c)
        F = Ki.T @ pose.hat(T12[:3, 3]) @ T12[:3, :3] @ Ki
        ok = np.flatnonzero(ft.epipolar_distance(F, u1, u2) < 1)
        keep = []                                                         # spread the few that are drawn
        for q in np.random.default_rng(3).permutation(ok):
            if all(np.linalg.norm(u1[q] - u1[p]) > 95 for p in keep) and np.linalg.norm(u1[q] - u2[q]) > 6:
                keep.append(q)
        a.imshow(img, cmap="gray", alpha=0.45, vmin=0, vmax=255)
        for q in keep:
            l = F @ np.r_[u2[q], 1]
            x = np.array([0, 1240.0])
            a.plot(x, -(l[0] * x + l[2]) / l[1], color=C[1], lw=0.9)
            a.plot(*np.stack([u1[q], u2[q]]).T, color=C[0], lw=2)
            a.plot(*u1[q], "o", color=C[0], ms=4.5)
        a.set_xlim(0, 1240); a.set_ylim(375, 0); a.set_title(title, loc="left"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    e = K @ (fwd[:3, 3] / fwd[2, 3])
    assert np.abs(e[:2] - [611.8, 172.6]).max() < 0.1                     # the epipole worked out by hand in the text
    ax[1].plot(*e[:2], "*", color=REF, ms=13, mec="white", zorder=5)
    f.tight_layout()
    R.fig(f, "epipolar-lines")


def four_poses():
    """The four poses of one essential matrix, seen from above, with one match triangulated under each."""
    T = pose.make_T(ry(-14), [1.0, 0, 0.1])
    X = np.array([[1.2, 0, 1.5]])
    X2 = (X - T[:3, 3]) @ T[:3, :3]
    x1, x2 = X[:, :2] / X[:, 2:], X2[:, :2] / X2[:, 2:]
    f, ax = plt.subplots(figsize=(9, 3.9))
    votes = []
    for k, (Rc, t) in enumerate(tv.decompose_essential(pose.hat(T[:3, 3]) @ T[:3, :3])[i] for i in (1, 0, 3, 2)):
        Tc = pose.make_T(Rc, t * np.linalg.norm(T[:3, 3]))
        P = tv.triangulate_linear(Tc, x1, x2)
        front = [d[0] > 0 for d in tv.depths(Tc, P)]
        votes.append(sum(front))
        o = np.array([3.1 * k - (Tc[0, 3] - 1) / 2, 0])                                  # centre the pair in its column
        c2, q = Tc[[0, 2], 3], P[0, [0, 2]]
        ax.plot(*np.stack([o, o + c2]).T, color="#666666", lw=1, ls=":")
        camera_mark(ax, o, np.eye(3), C[0])
        camera_mark(ax, o + c2, Rc, C[1])
        for c, col, ok in ((o, C[0], front[0]), (o + c2, C[1], front[1])):
            ax.plot(*np.stack([c, o + q]).T, color=col, lw=1.4, ls="-" if ok else "--")
        ax.plot(*(o + q), "o", color=REF, ms=7, mfc=REF if all(front) else "white", zorder=5)
        if k == 0:
            for c, name, dx in ((o, "camera 1", -12), (o + c2, "camera 2", 16)):
                ax.annotate(name, c, textcoords="offset points", xytext=(dx, -14), ha="center", va="center", color=REF)
        ax.annotate(["behind both", "in front of one", "in front of both"][sum(front)], (3.1 * k + 0.5, 2.05), ha="center", color=REF)
    assert sorted(votes) == [0, 1, 1, 2]                                  # Hartley and Zisserman's four cases: both, neither, one, one
    ax.set_aspect("equal"); ax.set_ylim(-1.75, 2.35); ax.set_xlim(-1.0, 11.0)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    R.fig(f, "four-poses")


def twin_planes():
    """The wall worked by hand and the second plane and pose that give the same homography."""
    H = np.array([[1, 0, 0.25], [0, 1, 0], [0, 0, 1.0]])
    x2 = np.c_[np.array([0.1, 0.3, 0.5, 0.7]), np.zeros(4)]
    (R1, t1, n1), (R2, t2, n2) = sorted(tv.decompose_homography(H, x2), key=lambda q: q[2][0])
    assert np.allclose(n2, np.array([8, 0, 1]) / np.sqrt(65)) and abs(np.degrees(pose.rotation_angle(R2)) - 14.25) < 0.01     # by hand in the text
    f, ax = plt.subplots(1, 2, figsize=(7.4, 4.7), sharey=True, sharex=True)
    for a, Rc, t, n, d, name in ((ax[0], R1, t1, n1, 2.0, "the wall"), (ax[1], R2, t2, n2, 0.8, "the other plane")):
        P = np.c_[x2, np.ones(4)]
        P *= (d / (P @ n))[:, None]                                       # camera 2 at the origin, points on n . X = d
        P1 = P @ Rc.T + t * d
        assert np.allclose(P1[:, :2] / P1[:, 2:], x2 + [0.25, 0])         # the same pixels in camera 1
        c1 = -Rc.T @ t * d
        e = np.array([-n[2], 0, n[0]]) if n[0] > 0.5 else np.array([1.0, 0, 0])
        L = np.stack([n * d + s * e for s in np.linspace(-9, 9, 2)])
        a.plot(L[:, 0], L[:, 2], color="#666666", lw=5, alpha=0.35, solid_capstyle="butt")
        for q in P:
            a.plot([0, q[0]], [0, q[2]], color=C[1], lw=1)
            a.plot([c1[0], q[0]], [c1[2], q[2]], color=C[0], lw=1, ls="--")
        a.plot(P[:, 0], P[:, 2], "o", color=REF, ms=5, zorder=5)
        camera_mark(a, np.zeros(2), np.eye(3), C[1], 0.35)
        camera_mark(a, c1[[0, 2]], Rc.T, C[0], 0.35)
        for c, text, off in ((c1, "1", (0, -9)), (np.zeros(3), "2", (0, -9) if a is ax[0] else (-18, 16))):
            a.annotate(text, c[[0, 2]], textcoords="offset points", xytext=off, ha="center", va="center", color=REF)
        a.set_aspect("equal"); a.set_title(name); a.set_xlabel("x (m)")
        a.set_xlim(-1.2, 2.2); a.set_ylim(-0.7, 4.2)
    ax[0].set_ylabel("z (m)")
    f.tight_layout()
    R.fig(f, "twin-planes")


def equal_singular_values():
    """One stereo pair: the distance of each match from its epipolar line before and after the singular values are made equal."""
    _, u1, u2 = matches(3100, 3100, 1)
    ok = (np.abs(u1[:, 1] - u2[:, 1]) < 0.5) & (u1[:, 0] - u2[:, 0] > 1)
    u1, u2 = u1[ok], u2[ok]
    x1, x2 = (cam.pixel_to_normalised(u, K) for u in (u1, u2))
    f, ax = plt.subplots(figsize=(7.4, 3.6))
    med = []
    for essential, c, m in ((False, C[0], "o"), (True, C[1], "^")):
        E = tv.eight_point(x1, x2, essential=essential)
        E = E / E[2, 1]                                                   # the block of the text: [[d, -1], [1, c]]
        if not essential:
            shift = K[0, 0] * abs(E[1, 1] - E[2, 2]) / 2
        l = np.c_[u2, np.ones(len(u2))] @ (Ki.T @ E @ Ki).T
        dist = (np.c_[u1, np.ones(len(u1))] * l).sum(1) / np.hypot(l[:, 0], l[:, 1])
        med.append(np.median(dist))
        ax.plot(u1[:, 1], dist, m, color=c, ms=3.5, mew=0, alpha=0.7, zorder=3)
    assert abs(abs(med[1] - med[0]) - shift) < 0.4                         # f |d - c| / 2, to the 0.4 px quoted in the text
    ax.axhspan(-1, 1, color="#eeeeee", lw=0, zorder=0)
    ax.annotate("inliers: within 1 px", (372, -0.82), ha="right", va="center", color=REF)
    ax.annotate("the refit, rank 2", (372, 0.6), ha="right", va="center", color=REF)
    ax.annotate("singular values\nmade equal", (372, 2.15), ha="right", va="center", color=REF)
    ax.set_xlim(0, 376); ax.set_ylim(-1.2, 3.1); ax.set_xlabel("row v in the left image (px)"); ax.set_ylabel("distance from the line (px)")
    f.tight_layout()
    R.fig(f, "equal-singular-values")


def direction_valley():
    """RMS distance to the epipolar lines against the direction of t, with the right rotation, for three baselines."""
    rng = np.random.default_rng(0)
    n = 300
    z = rng.uniform(5, 50, n)
    X = np.c_[np.stack([rng.uniform(0, 1240, n), rng.uniform(0, 375, n), np.ones(n)], 1) @ Ki.T * z[:, None]]
    N1, N2 = rng.normal(0, 0.5, (2, n, 2))
    phi = np.radians(np.arange(-90, 90.5, 0.5))
    f, ax = plt.subplots(figsize=(7.4, 3.8))
    for b, c, ls in ((1.0, C[0], "-"), (0.1, C[1], "--"), (0.0, REF, ":")):
        u1, u2 = (cam.project(P, K) + N for P, N in ((X, N1), (X - [0, 0, b], N2)))
        y = []
        for p in phi:
            F = Ki.T @ pose.hat([np.sin(p), 0, np.cos(p)]) @ Ki
            y.append(np.sqrt(np.mean(tv.sampson(F, u1, u2)**2)))
        ax.semilogy(np.degrees(phi), y, color=c, ls=ls, lw=2)
        ax.annotate({1.0: "baseline 1 m", 0.1: "10 cm", 0.0: "none"}[b], (88, y[-1]), textcoords="offset points", xytext=(0, 14 if b == 1 else 8 if b else -7), ha="right",
                    va="bottom" if b else "top", color=REF)
    ax.set_xticks(range(-90, 91, 30)); ax.set_xlim(-90, 90); ax.set_ylim(0.35, 12)
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
    ax.set_xlabel("assumed direction of t, from straight ahead (°)"); ax.set_ylabel("RMS Sampson distance (px)")
    f.tight_layout()
    R.fig(f, "direction-valley")


for draw in (epipolar_lines, four_poses, twin_planes, equal_singular_values, direction_valley):
    draw()
