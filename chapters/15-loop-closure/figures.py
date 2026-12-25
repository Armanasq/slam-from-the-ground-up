"""The drawings of chapter 15 that need no data. Usage: python chapters/15-loop-closure/figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, Results, plt
from slamfoundry import lie, place, twoview

R = Results(__file__)
GREY = "#666666"


def tree_2d(P, k, rng):
    """One node of a vocabulary for points in the plane: k-means with random seeds."""
    c = P[rng.choice(len(P), k, replace=False)]
    for _ in range(30):
        lab = np.argmin(((P[:, None] - c)**2).sum(-1), 1)
        c = np.array([P[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return c


def vocabulary():
    """Left: a two-level tree over descriptors with two numbers. Right: what a larger vocabulary costs, on simulated bits."""
    rng = np.random.default_rng(4)
    P = np.concatenate([rng.normal(m, 0.75, (60, 2)) for m in rng.uniform(1, 9, (14, 2))])
    top = tree_2d(P, 3, rng)
    near = lambda Q, c: np.argmin(((Q[:, None] - c)**2).sum(-1), 1)
    sub = [tree_2d(P[near(P, top) == j], 3, rng) for j in range(3)]

    def word(Q):
        a = near(Q, top)
        return 3 * a + np.array([near(q[None], sub[j])[0] for q, j in zip(Q, a)])
    s = np.linspace(0, 10, 260)
    gx, gy = np.meshgrid(s, s)
    W = word(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    f, ax = plt.subplots(1, 2, figsize=(8.8, 4.0))
    ax[0].plot(*P.T, ".", color="#bbbbbb", ms=4)
    for w in range(9):
        ax[0].contour(gx, gy, (W == w).astype(float), [0.5], colors=[GREY], linewidths=0.9)
    for j in range(3):
        ax[0].contour(gx, gy, (W // 3 == j).astype(float), [0.5], colors=[REF], linewidths=2.2)
    a = rng.uniform(0.6, 9.4, (400, 2))
    b = a + rng.normal(0, 0.35, a.shape)
    same = word(a) == word(b)
    clear = lambda Q, d: np.all([word(np.clip(Q + e, 0, 10)) == word(Q) for e in ([d, 0], [-d, 0], [0, d], [0, -d])], 0)
    keep = []                                                           # a few pairs that do not touch each other or a border
    for i in np.flatnonzero(clear(a, 0.2) & clear(b, 0.2) & (np.hypot(*(a - b).T) > 0.4) & (b > 0.3).all(1) & (b < 9.7).all(1)):
        if all(np.hypot(*(a[i] - a[j])) > 1.7 for j in keep) and sum(same[j] == same[i] for j in keep) < (6 if same[i] else 3):
            keep.append(i)
    for i in keep:
        c = C[0] if same[i] else C[1]
        ax[0].plot(*np.array([a[i], b[i]]).T, color=c, lw=1.2)
        ax[0].plot(*a[i], "o", color=c, ms=6); ax[0].plot(*b[i], "o" if same[i] else "X", mfc="white", mec=c, ms=6 if same[i] else 7, mew=1.4)
    ax[0].set_aspect("equal"); ax[0].set_xlim(0, 10); ax[0].set_ylim(0, 10); ax[0].grid(False)
    ax[0].set_xlabel("first number"); ax[0].set_ylabel("second number"); ax[0].set_title("9 words, and one corner seen twice")

    corner = rng.integers(0, 2, (3000, 256), dtype=np.uint8)
    seen = lambda i: np.packbits(corner[i] ^ (rng.random((len(i), 256)) < 0.1), axis=1)
    D = seen(rng.integers(3000, size=20000))
    i = rng.integers(3000, size=4000)
    A, B, U = seen(i), seen(i), seen(rng.permutation(i))
    n, hit, miss = [], [], []
    for L in (1, 2, 3):
        voc = place.Vocabulary(D, 10, L, np.random.default_rng(0), iters=5)
        wa, wb, wu = voc.transform(A), voc.transform(B), voc.transform(U)
        n.append(voc.W); hit.append(100 * (wa == wb).mean()); miss.append(100 * (wa == wu).mean())
        share = np.bincount(voc.transform(D), minlength=voc.W) / len(D)
        assert abs(miss[-1] - 100 * (share**2).sum()) < 1.5             # two unrelated corners meet with probability sum p_w^2
    for y, c, ls, m, name, xy in ((hit, C[0], "-", "o", "the same corner,\nseen twice", (60, 32)), (miss, C[1], "--", "s", "two different\ncorners", (22, 8))):
        ax[1].semilogx(n, y, color=c, ls=ls, marker=m, ms=6); ax[1].annotate(name, xy, color=REF)
    ax[1].set_ylim(-1, 50); ax[1].set_xlabel("words in the vocabulary"); ax[1].set_ylabel("pairs with one word (%)"); ax[1].set_title("simulated descriptors of 256 bits")
    f.tight_layout()
    R.fig(f, "vocabulary")


def two_documents():
    """The bag-of-words vectors of the example solved by hand, and their overlap."""
    idf = np.log(100 / np.array([40, 20, 20, 10, 10]))
    a, b = place.bow(np.array([0, 0, 1, 3]), idf), place.bow(np.array([0, 1, 2, 4]), idf)
    m = np.minimum(a, b)
    assert np.isclose(m.sum(), 0.3923, atol=5e-5) and np.isclose(place.l1_score(a, b), m.sum())    # by hand in the text
    x = np.arange(1, 6)
    f, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.bar(x - 0.19, a, 0.36, color="white", edgecolor=C[0], lw=1.6, label="image A")
    ax.bar(x + 0.19, b, 0.36, color="white", edgecolor=C[1], lw=1.6, ls="--", label="image B")
    ax.bar(x - 0.19, m, 0.36, color=C[0], alpha=0.35); ax.bar(x + 0.19, m, 0.36, color=C[1], alpha=0.35)
    for k in np.flatnonzero(m):
        ax.annotate(f"{m[k]:.3f}", (x[k] + (0.19 if a[k] > b[k] else -0.19), m[k]), textcoords="offset points", xytext=(0, 4), ha="center", color=REF, fontsize=9)
    ax.set_xticks(x, [f"word {k}\nidf {v:.2f}" for k, v in zip(x, idf)]); ax.set_ylabel("weight in the vector"); ax.grid(False, axis="x")
    ax.legend(loc="upper left", bbox_to_anchor=(0.36, 1.0)); ax.set_ylim(0, 0.45)
    R.fig(f, "two-documents")


def verification():
    """What a spatial check sees: matches of a revisit, matches of two unrelated images, and the inlier counts of many of each."""
    rng = np.random.default_rng(2)
    K, size = np.array([[718., 0, 620], [0, 718, 188], [0, 0, 1]]), np.array([1240, 376])
    T = np.eye(4); T[:3, :3] = lie.exp_so3(np.radians([0, 2.0, 0])); T[:3, 3] = [0.4, 0, -1.5]     # camera 1 to camera 2

    def revisit(n_true=60, n_wrong=30):
        z = rng.uniform(6, 40, 4000)
        u1 = rng.uniform([0, 0], size, (4000, 2))
        X = np.c_[(u1 - K[:2, 2]) / 718.0 * z[:, None], z] @ T[:3, :3].T + T[:3, 3]
        u2 = X[:, :2] / X[:, 2:] * 718.0 + K[:2, 2] + rng.normal(0, 0.4, (4000, 2))
        ok = np.flatnonzero((X[:, 2] > 1) & (u2 > 0).all(1) & (u2 < size).all(1))[:n_true]
        return np.r_[u1[ok], rng.uniform([0, 0], size, (n_wrong, 2))], np.r_[u2[ok], rng.uniform([0, 0], size, (n_wrong, 2))]

    unrelated = lambda n=90: (rng.uniform([0, 0], size, (n, 2)), rng.uniform([0, 0], size, (n, 2)))

    def inliers(u1, u2):
        x1, x2 = ((u - K[:2, 2]) / 718.0 for u in (u1, u2))
        try:
            return twoview.ransac_essential(x1, x2, K, thr=1.0, max_iter=2000, rng=rng)[1]
        except ValueError:
            return np.zeros(len(u1), bool)
    f, ax = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for a, (u1, u2), name in zip(ax, (revisit(), unrelated()), ("a revisit, 1.5 m further on", "two unrelated images")):
        inl = inliers(u1, u2)
        for ok, c, lw in ((False, C[1], 0.7), (True, C[0], 1.8)):
            for p, q in zip(u1[inl == ok], u2[inl == ok]):
                a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7, ls="-" if ok else "--"))
        a.set_xlim(0, size[0]); a.set_ylim(size[1], 0); a.set_aspect("equal"); a.grid(False)
        a.set_title(f"{name}: {inl.sum()} of {len(u1)} matches fit one motion"); a.set_ylabel("v (px)")
        assert inl.sum() >= 55 if a is ax[0] else inl.sum() < 12        # 60 matches share a motion; the gate of the text is 12
    ax[1].set_xlabel("u (px)")
    f.tight_layout()
    R.fig(f, "verification")


def scan(pose, walls):
    """A simulated lidar at pose (x, y, yaw): for every direction the ground, then the first wall it meets, up to its top."""
    x, y, yaw = pose
    P = []
    for a in np.radians(np.arange(0, 360, 1.0)) + 1e-4:
        d = np.array([np.cos(a + yaw), np.sin(a + yaw)])
        hit = (80.0, 0.0)
        for (p, q, top) in walls:
            e = np.subtract(q, p)
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) > 1e-9:
                r, s = np.linalg.solve(M, np.subtract(p, (x, y)))
                if r > 0 and 0 <= s <= 1 and r < hit[0]:
                    hit = (r, top)
        r, top = hit
        P += [(g * np.cos(a), g * np.sin(a), -1.73 + 0.05) for g in np.arange(4, min(r, 30), 3.0)]
        if top:
            P += [(r * np.cos(a), r * np.sin(a), h - 1.73) for h in np.linspace(0.3, top, 6)]
    return np.array(P)


def scan_context():
    """A street corner scanned twice with a heading difference of 90 degrees, and the distance at every column shift."""
    walls = [((-60, 8), (-12, 8), 9), ((-12, 8), (-12, 45), 9), ((5, 45), (5, 9), 5), ((5, 9), (50, 9), 5), ((-60, -7), (20, -7), 2), ((20, -7), (20, -40), 7),
             ((32, -40), (32, -7), 7), ((32, -7), (60, -7), 7), ((9, 5), (13.5, 5), 1.5), ((-30, -5), (-25.5, -5), 1.5)]
    car = [((14, 5), (18.5, 5), 1.5)]
    A, B = scan((0, 0, 0), walls), scan((0.6, 0.4, np.pi / 2), walls + car)
    qa, qb = (place.scan_context(P, z_offset=1.73) for P in (A, B))
    ua, ub = (q / np.where(np.linalg.norm(q, axis=0) > 0, np.linalg.norm(q, axis=0), 1) for q in (qa, qb))
    d = np.array([1 - (ua * np.roll(ub, -n, axis=1)).sum() / 60 for n in range(60)])
    best, n = place.sc_distance(qa, qb)
    assert np.isclose(best, d.min()) and n == 45 and np.isclose(np.degrees(place.shift_to_yaw(n)), 90)     # turned by +90 degrees
    f = plt.figure(figsize=(9, 4.3))
    gs = f.add_gridspec(2, 2, width_ratios=[1, 1.15])
    a = f.add_subplot(gs[:, 0])
    for p, q, top in walls:
        a.plot(*np.array([p, q]).T, color=REF, lw=0.6 + 0.3 * top)
    for r in range(8, 49, 8):
        t = np.linspace(0, 2 * np.pi, 200); a.plot(r * np.cos(t), r * np.sin(t), color="#cccccc", lw=0.6)
    for t in np.radians(np.arange(0, 360, 30)):
        a.plot([0, 48 * np.cos(t)], [0, 48 * np.sin(t)], color="#cccccc", lw=0.6)
    for (x, y, yaw), c, name in (((0, 0, 0), C[0], "x axis of the query"), ((0.6, 0.4, np.pi / 2), C[1], "x axis of the candidate")):
        a.annotate("", (x + 13 * np.cos(yaw), y + 13 * np.sin(yaw)), (x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, shrinkA=0, shrinkB=0))
        a.plot([], [], color=c, lw=2.2, label=name)
    a.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none")
    a.set_aspect("equal"); a.set_xlim(-48, 48); a.set_ylim(-42, 46); a.grid(False); a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_title("one corner, two headings")
    for row, (q, name) in enumerate(((qa, "query"), (qb, "candidate"))):
        b = f.add_subplot(gs[row, 1])
        im = b.imshow(q, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=9); b.grid(False)
        b.axvline((0, n)[row] - 0.5, color=C[0], lw=2, ls="--")
        b.set_title(name + ("" if row == 0 else f", best shift {n}")); b.set_ylabel("ring"); b.set_xticks(range(0, 60, 15))
        if row:
            b.set_xlabel("sector (6° each)")
        f.colorbar(im, ax=b, label="height (m)", pad=0.02)
    f.tight_layout()
    R.fig(f, "scan-context")


for draw in (vocabulary, two_documents, verification, scan_context):
    draw()
