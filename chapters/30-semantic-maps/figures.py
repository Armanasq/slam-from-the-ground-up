"""Teaching figures of chapter 30. Everything here is computed on small simulated scenes or on the hand example of
the text. Run: python chapters/30-semantic-maps/figures.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np                                      # noqa: E402
from matplotlib.patches import Ellipse, Rectangle       # noqa: E402
from _common import C, REF, Results, plt                # noqa: E402
import scratch as s                                     # noqa: E402

R = Results(__file__)


# ---------- an ellipsoid and its box ----------

F, W, H = 500.0, 640, 480


def camera(eye, look):
    """3x4 projection of a level camera at eye looking at look; world x right, y ahead, z up."""
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    A = np.stack([x, np.cross(z, x), z])
    return np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]]) @ np.c_[A, -A @ eye]


def outline(P, centre, axes, yaw):
    """Dual conic P Q* P^T of an ellipsoid: its box (left, top, right, bottom) and 200 points of the outline."""
    c, si = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = [[c, -si, 0], [si, c, 0], [0, 0, 1]], centre
    D = P @ T @ np.diag([*np.square(axes), -1.0]) @ T.T @ P.T
    D = D / D[2, 2]
    m = D[:2, 2]
    S = np.outer(m, m) - D[:2, :2]                      # the ellipse is m + sqrt(S) times the unit circle
    h = np.sqrt(np.diag(S))
    t = np.linspace(0, 2 * np.pi, 200)
    return np.r_[m - h, m + h], m + (np.linalg.cholesky(S) @ [np.cos(t), np.sin(t)]).T


def same_box():
    # a ball of radius r straight ahead at distance d has an outline of radius f r / sqrt(d^2 - r^2)
    b, _ = outline(camera(np.zeros(3), np.array([0, 1.0, 0])), [0, 5.0, 0], [1.0, 1, 1], 0.3)
    np.testing.assert_allclose(b[2] - W / 2, F / np.sqrt(24))

    eye1, eye2 = np.array([0, 0, 1.5]), np.array([7.0, 4, 1.5])
    near = np.array([0.0, 8, 0.75])
    P1, P2 = camera(eye1, near), camera(eye2, np.array([0, 5.8, 0.9]))
    things = [("the car", near, np.array([2.1, 0.9, 0.75]), C[0], "-"),
              ("half as large, half as far", eye1 + (near - eye1) / 2, np.array([2.1, 0.9, 0.75]) / 2, C[1], "--")]
    yaw = 0.5
    boxes = [[outline(P, c, a, yaw)[0] for P in (P1, P2)] for _, c, a, _, _ in things]
    np.testing.assert_allclose(boxes[0][0], boxes[1][0])
    assert np.abs(boxes[0][1] - boxes[1][1]).max() > 50

    f, ax = plt.subplots(1, 3, figsize=(9, 3.3), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    for name, c, a, col, ls in things:
        ax[0].add_patch(Ellipse(c[:2], 2 * a[0], 2 * a[1], angle=np.degrees(yaw), fill=False, ec=col, ls=ls, lw=2, zorder=3,
                                label=name))
    for k, e in enumerate((eye1, eye2), 1):
        ax[0].plot(*e[:2], "^", color=REF, ms=8)
        ax[0].annotate(f"camera {k}", e[:2], xytext=(0, -14), textcoords="offset points", ha="center", fontsize=9)
    ax[0].set(xlim=(-3.2, 9), ylim=(-1.8, 12.6), aspect="equal", xlabel="x (m)", ylabel="y (m)", title="from above")
    ax[0].legend(loc="upper left", fontsize=8)
    for k, P in enumerate((P1, P2)):
        for n, (_, c, a, col, ls) in enumerate(things):
            b, o = outline(P, c, a, yaw)
            ax[k + 1].plot(*o.T, color=col, ls=ls, lw=2.4 - n * 0.4)
            ax[k + 1].add_patch(Rectangle(b[:2], *(b[2:] - b[:2]), fill=False, ec=col, ls=ls, lw=1.2, zorder=3))
        ax[k + 1].set(xlim=(0, W), ylim=(H, 0), aspect="equal", xlabel="u (px)", title=f"image of camera {k + 1}")
    ax[1].set_ylabel("v (px)")
    f.tight_layout()
    R.fig(f, "same-box")


# ---------- three views by hand ----------

def three_views():
    p = np.array([[0.5400, 0.4553], [0.5156, 0.4817], [0.0045, 0.9951]])        # the table of the text
    votes = np.where(p[:, 1] > p[:, 0], 1, -1) * np.log(0.9 * 4 / 0.1)
    softs = np.log(p[:, 1] / p[:, 0])
    np.testing.assert_allclose([votes.sum(), softs.sum()], [-3.584, 5.160], atol=2e-3)     # the sums done by hand

    f, ax = plt.subplots(figsize=(6.4, 3.6))
    k = np.arange(4)
    ax.axhspan(0, 8, color="0.95", lw=0)
    ax.axhline(0, color=REF, lw=1)
    ax.plot(k, np.r_[0, np.cumsum(votes)], "s--", color=C[1], label="counting votes")
    ax.plot(k, np.r_[0, np.cumsum(softs)], "o-", color=C[0], label="adding log-probabilities")
    ax.text(0.05, 7.2, "the map says car", va="center", fontsize=9)
    ax.text(0.05, -7.2, "the map says background", va="center", fontsize=9)
    ax.set(xticks=k, xticklabels=["before", "frame 677", "frame 684", "frame 704"], ylim=(-8, 8), xlim=(-0.1, 3.2),
           ylabel="log-odds, car against\nbackground")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.86))
    f.tight_layout()
    R.fig(f, "three-views")


# ---------- votes that repeat ----------

def majority_wrong(n, a, repeat=0.0):
    """Exact chance that most of n (odd) labels are wrong, when each repeats the one before with chance repeat and is
    a new draw, right with chance a, otherwise."""
    q = np.zeros((n + 1, 2))                            # number of wrong labels so far, the last one wrong or not
    q[0, 0], q[1, 1] = a, 1 - a
    for _ in range(n - 1):
        new = repeat * q + (1 - repeat) * np.outer(q.sum(1), [a, 1 - a])
        q = np.c_[new[:, 0], np.r_[0, new[:-1, 1]]]
    return q[(n + 1) // 2:].sum()


def repeated_votes():
    np.testing.assert_allclose(majority_wrong(3, 0.8), 3 * 0.8 * 0.04 + 0.008)     # two or three of three wrong
    n = np.arange(1, 32, 2)
    free = np.array([majority_wrong(k, 0.8) for k in n])
    sticky = np.array([majority_wrong(k, 0.8, 0.8) for k in n])
    # one object in ten is misread in every view; the others are read well enough to give 0.8 in all
    stuck = np.array([0.1 + 0.9 * majority_wrong(k, 0.8 / 0.9) for k in n])
    np.testing.assert_allclose([free[0], sticky[0], stuck[0]], 0.2)

    f, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.semilogy(n, 100 * stuck, "^-.", color=C[2], label="one object in ten misread in every view")
    ax.semilogy(n, 100 * sticky, "s--", color=C[1], label="a view repeats the last label with chance 0.8")
    ax.semilogy(n, 100 * free, "o-", color=C[0], label="independent views")
    ax.set(xlabel="number of views", ylabel="majority is wrong (%)", ylim=(5e-3, 400), xlim=(0, 32),
           yticks=[0.01, 0.1, 1, 10, 100], yticklabels=["0.01", "0.1", "1", "10", "100"])
    ax.legend(loc="upper right", fontsize=9)
    f.tight_layout()
    R.fig(f, "repeated-votes")


# ---------- two neighbours ----------

def recorded(seed, gap, exclusive):
    """s.drive, with the detections kept."""
    seen, plain = [], s.observe

    def keep(objects, Z, labels, eye, frame, exclusive=True):
        seen.extend(Z)
        plain(objects, Z, labels, eye, frame, exclusive)
    s.observe = keep
    try:
        X, _, o = s.drive(np.random.default_rng(seed), gap, exclusive)
    finally:
        s.observe = plain
    return X, np.array(seen), o


def neighbours():
    runs = [recorded(0, 0.5, e) for e in (False, True)]
    np.testing.assert_array_equal(runs[0][1], runs[1][1])      # both rules get the same detections
    group = np.array([[13.0, 4], [13.5, 4], [14, 4]])           # placed by hand in s.street
    np.testing.assert_allclose(runs[0][0][6:9], group)
    f, ax = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True)
    for a, (_, Z, objects), title in zip(ax, runs, ("nearest object", "one to one")):
        a.plot(*Z.T, ".", color="0.6", ms=5, label="detections of 60 frames")
        eye = np.array([5.5, 0])
        v, U = np.linalg.eigh(s.noise(group[1], eye))
        a.add_patch(Ellipse(group[1], *(2 * np.sqrt(v)), angle=np.degrees(np.arctan2(U[1, 0], U[0, 0])), fill=False,
                            ec=C[0], ls="--", lw=1.6, label="1σ of one detection from 9 m away"))
        mine = [o for o in objects if np.linalg.norm(o["x"] - group, axis=1).min() < 2 and o["x"][1] > 0]
        a.plot(*np.array([o["x"] for o in mine]).T, "o", mfc="none", mec=C[1], ms=17, mew=2, label="objects of the map")
        for o in mine:
            a.annotate(str(len(o["frames"])), o["x"], xytext=(0, 13), textcoords="offset points", ha="center",
                       fontsize=10, color=REF, zorder=5,
                       bbox={"fc": "white", "ec": "none", "pad": 0.8})
        a.plot(*group.T, "x", color=REF, ms=8, mew=2, label="the three things")
        a.set(aspect="equal", title=title, xlabel="x (m)", xlim=(12, 15.2), ylim=(2.7, 6.2))
    near, one = [sum(np.linalg.norm(o["x"] - g) < 0.2 for g in group for o in r[2]) for r in runs]
    assert (near, one) == (1, 3)                               # what the caption says
    ax[0].set_ylabel("y (m)")
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, columnspacing=1.2, markerscale=0.7)
    f.tight_layout(rect=(0, 0.07, 1, 1))
    R.fig(f, "neighbours")


if __name__ == "__main__":
    same_box()
    three_views()
    repeated_votes()
    neighbours()
