"""Diagnostic (2026-12-22, post hoc): why is C6r's NEES 18.8 in frames 2300 to 3499 and 1.97 elsewhere? Not a check.

C6r's own 200 steps, estimated again by the correlative matcher and by 3D ICP, plus a sensor C6r did not use: the
heading change seen by the left camera (KLT tracks, essential matrix). Three tests:
  who is wrong   on the steps where the matchers and the ground truth part, which side does the camera take?
  flat turns     runs of 5 or more ground-truth steps in a turn (over 0.5 deg per step) whose heading change repeats to
                 0.01 deg per step. A driven turn does not do that; an interpolation does. Found from the ground truth
                 alone, over all held-out frames, without looking at any estimate
  swap           C6r took its floor from the even steps and its NEES from the odd ones. The other way round is as good
Known answer: the first row must be C6r itself (floor 1.63 cm, 2.81 cm, 123 mdeg; NEES 3.12; 18.8 and 1.97 inside and
outside, each half with its own floor). C6r is not changed, and no step is dropped from it.
Run: python chapters/25-lidar-2d/c6r_cause.py   (about 3 min on 6 processes; writes c6r_cause.json, the cr_ values of
results.json and a figure)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import C, REF, diagnostic, plt
from slamfoundry import datasets, maps
from slamfoundry import grid as gd
from slamfoundry import registration as rg

cv2.setNumThreads(1)
T = datasets.kitti_poses("00")
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
K = datasets.kitti_calib("00")["P0"][:3, :3]
X2 = gd.to_2d(maps.sensor_poses(T, Tcv, T_ref=T[100]))
GT = np.array([gd.between(X2[k], X2[k + 1]) for k in range(len(X2) - 1)])
H0 = 1700
S6 = H0 + np.linspace(0, 2839, 200).astype(int)
FIG = np.arange(1945, 1975)
MDEG = 1e3 * 180 / np.pi


def camera_yaw(i):
    a, b = [(datasets.kitti_image(k, 0) * 255).astype(np.uint8) for k in (i, i + 1)]
    q = cv2.goodFeaturesToTrack(a, 2000, 0.005, 8)
    lk = dict(winSize=(21, 21), maxLevel=4)
    q1, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, q, None, **lk)
    q0, s0, _ = cv2.calcOpticalFlowPyrLK(b, a, q1, None, **lk)
    ok = (s1.ravel() > 0) & (s0.ravel() > 0) & (np.linalg.norm(q0 - q, axis=2).ravel() < 0.3)
    cv2.setRNGSeed(1)
    E, m = cv2.findEssentialMat(q[ok], q1[ok], K, cv2.RANSAC, 0.9999, 0.5)
    Rc = cv2.recoverPose(E, q[ok], q1[ok], K, mask=m)[1]             # x1 = Rc x0 + t
    Rv = Tcv[:3, :3].T @ Rc.T @ Tcv[:3, :3]
    return np.arctan2(Rv[1, 0], Rv[0, 0])


def one(i):
    sc = lambda k: gd.scan_2d(datasets.kitti_velodyne(k), (-0.75, 0.75))[0]
    x, P, _ = gd.match(gd.thin(sc(i), 0.1), gd.thin(sc(i + 1), 0.25), np.zeros(3), res=0.1, sigma=0.2, d_max=0.6,
                       win_xy=2.0, win_th=np.radians(6.0), coarse=8)

    def cloud(k):
        X = datasets.kitti_velodyne(k)[:, :3].astype(float)
        return rg.Cloud(rg.voxel_downsample(X[np.linalg.norm(X, axis=1) > 2.5], 0.5))
    T3 = rg.register(cloud(i + 1), cloud(i), rg.kitti_velo_relative(T, Tcv, i, i + 1), "point_to_plane", max_dist=1.0)[0]
    return x, P, gd.to_2d(T3[None])[0], camera_yaw(i)


def diff(a, b):
    e = a - b
    e[:, 2] = gd.wrap(e[:, 2])
    return e


def flat_turns():
    """(first, last) step of every run of at least 5 held-out ground-truth steps that repeat their heading change."""
    y, runs, k0 = np.degrees(GT[:, 2]), [], None
    for k, v in enumerate(np.r_[np.abs(np.diff(y)) < 0.01, False]):
        if v and k0 is None:
            k0 = k
        elif not v and k0 is not None:
            if k - k0 >= 4 and np.abs(y[k0:k + 1]).mean() > 0.5 and k0 >= H0:
                runs.append((k0, k))
            k0 = None
    return runs


if __name__ == "__main__":
    with Pool(6) as p:
        r = p.map(one, [int(i) for i in S6], chunksize=2)
        rf = p.map(one, [int(i) for i in FIG], chunksize=2)
    csm, P, icp, cam = (np.array(x) for x in zip(*r))
    gt = GT[S6]
    e = diff(csm, gt)
    runs = flat_turns()
    flat = np.any([(S6 >= a) & (S6 <= b) for a, b in runs], 0)
    turn, even, win = np.abs(np.degrees(gt[:, 2])) > 0.5, np.arange(200) % 2 == 0, (S6 >= 2300) & (S6 < 3499)

    def floor(m):
        return (np.var(diff(gt, csm)[m], 0) + np.var(diff(gt, icp)[m], 0) - np.var(diff(csm, icp)[m], 0)) / 2

    def nees(m, Q):
        assert (Q > 0).all()
        return np.array([x @ np.linalg.solve(c + np.diag(Q), x) for x, c in zip(e[m], P[m])])
    V = {}

    def row(key, f, t):
        Q = floor(f)
        n = nees(t, Q)
        V[f"{key}_q_th_mdeg"], V[f"{key}_nees"] = f"{MDEG * np.sqrt(Q[2]):.0f}", f"{n.mean():.1f}"
        V[f"{key}_nees_med"], V[f"{key}_n"] = f"{np.median(n):.1f}", len(n)
        for part, m in (("in", win[t]), ("out", ~win[t])):
            V[f"{key}_{part}"] = f"{n[m].mean():.1f}" if m.any() else "none"
        w = int(np.argmax(n))
        print(f"{key:<14} floor {100 * np.sqrt(Q[0]):.2f} cm {100 * np.sqrt(Q[1]):.2f} cm {MDEG * np.sqrt(Q[2]):.1f} mdeg, "
              f"NEES {n.mean():.2f} (median {np.median(n):.2f}; frames 2300-3499 {V[key + '_in']}, rest {V[key + '_out']}), "
              f"largest {n[w]:.0f} at frame {S6[t][w]}")
        return n.max(), int(S6[t][w])
    row("cr_asrun", even, ~even)
    mx, at = row("cr_inside", even & win, ~even & win)               # the ledger's 18.8
    V["cr_inside_max"], V["cr_inside_max_frame"] = f"{mx:.0f}", at
    Qo = floor(even & ~win)
    V["cr_outside_nees"] = f"{nees(~even & ~win, Qo).mean():.1f}"    # the ledger's 1.97
    V["cr_outside_q_th_mdeg"], V["cr_inside_q_th_mdeg"] = (f"{MDEG * np.sqrt(q[2]):.0f}" for q in (Qo, floor(even & win)))
    row("cr_swap", ~even, even)
    row("cr_noflat", even & ~flat, ~even & ~flat)
    row("cr_noflatswap", ~even & ~flat, even & ~flat)
    rms = lambda x, m: f"{MDEG * np.sqrt((gd.wrap(x)[m] ** 2).mean()):.0f}"
    for key, m in (("flat", flat), ("turn", turn & ~flat), ("straight", ~turn & ~flat)):
        V[f"cr_{key}_n"] = int(m.sum())
        V[f"cr_{key}_csm_mdeg"], V[f"cr_{key}_icp_mdeg"] = rms(e[:, 2], m), rms(icp[:, 2] - gt[:, 2], m)
        V[f"cr_{key}_cam_mdeg"], V[f"cr_{key}_csmcam_mdeg"] = rms(cam - gt[:, 2], m), rms(csm[:, 2] - cam, m)
    V["cr_runs"], V["cr_run_steps"] = len(runs), int(sum(b - a + 1 for a, b in runs))
    V["cr_run_list"] = "; ".join(f"{a} to {b}" for a, b in runs)
    for f in (1956, 2969):
        k = int(np.nonzero(S6 == f)[0][0])
        V[f"cr_f{f}_csm_deg"], V[f"cr_f{f}_icp_deg"] = f"{MDEG * e[k, 2] / 1e3:+.2f}", f"{MDEG * gd.wrap(icp[k, 2] - gt[k, 2]) / 1e3:+.2f}"
        V[f"cr_f{f}_cam_deg"], V[f"cr_f{f}_set"] = f"{MDEG * gd.wrap(cam[k] - gt[k, 2]) / 1e3:+.2f}", "floor" if even[k] else "NEES"
    print(json.dumps(V, indent=1))
    diagnostic(__file__, V)

    f, a = plt.subplots(figsize=(7, 3.4))
    for y, lab, col, ls, mk in ((GT[FIG, 2], "ground truth", REF, "-", None), ([x[0][2] for x in rf], "correlative matcher", C[0], "--", "o"),
                                ([x[2][2] for x in rf], "3D ICP", C[1], ":", "s"), ([x[3] for x in rf], "camera", C[2], "none", "^")):
        a.plot(FIG, np.degrees(y), color=col, ls=ls, marker=mk, ms=4, label=lab)
    a.axvspan(*[x for x in runs if x[0] <= 1956 <= x[1]][0], color="#cccccc", alpha=0.4, lw=0)
    a.set_xlabel("frame"); a.set_ylabel("heading change per step (deg)"); a.legend()
    f.savefig(HERE / "figures" / "gt-flat-turn.png")
