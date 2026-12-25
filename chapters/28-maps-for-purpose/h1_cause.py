"""Diagnostic for check H1 (2026-12-22): why do a third of the held-out hit voxels read free? Not a check.

H1's own scans and split. Each row rebuilds H1's map with ONE input changed and scores the same
held-out voxels, per class: "hit" = share of held-out hit voxels that read occupied, "crossed" = share of crossed voxels
that read free, both among the voxels the map knows. A candidate cause is confirmed when removing it moves "hit".

  base        H1 as it is. Known answer: 93.24 % in total, 95.2 % crossed, 64.9 % hit (ledger, separate code)
  static      points that SemanticKITTI labels as moving removed from the map's scans and from the held-out hits
  no clamp    log-odds not clamped
  short       beams that end on the ground stop clearing 1.5 voxels above their endpoint: at 20 m a beam meets the road at
              5 deg and passes through the road's own voxel layer for about 2 m before it ends
  revisit     no change; hits near the street driven twice against the rest (ground-truth poses disagree there)
  elevation   every beam raised by 0.205 deg, the correction KISS-ICP's KITTI reader applies (chapter 26)
  window      only the 4 integrated scans within 10 frames of each held-out scan, with ground-truth poses and with the same
              scans registered onto the held-out one by ICP: if pose error inside a pass mattered, the two would differ.
              Six numbers per scan are fitted to about 4,500 voxels, so the fit cannot buy much agreement by itself
  in-sample   the integrated scans scored against the map they built: what the representation itself loses
  voxel       H1 at 0.1 and 0.4 m
Run: python chapters/28-maps-for-purpose/h1_cause.py [--smoke]   (writes h1_cause.json and the h1c_ values of results.json)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import datasets, lio, maps, pose

SMOKE = "--smoke" in sys.argv
A0, A1, STRIDE = 2300, 3420, 20 if SMOKE else 5
RMIN, RMAX, V = 3.0, 50.0, 0.2
GROUND = [40, 44, 48, 49, 60, 72]                       # road, parking, sidewalk, other ground, lane marking, terrain
G = datasets.kitti_poses("00")[A0:A1]
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
S = maps.sensor_poses(G, Tcv, T_ref=G[0])
LAB = Path(os.environ["SLAM_EXTRA"]) / "semantickitti/sequences/00/labels"
used = np.arange(0, A1 - A0, STRIDE)
hold = used[4::5]
kept = np.setdiff1d(used, hold)


def scan(k, elev=False):
    X = datasets.kitti_velodyne(A0 + k)[:, :3].astype(float)
    lab = np.fromfile(LAB / f"{A0 + k:06d}.label", np.uint32) & 0xFFFF
    assert len(lab) == len(X)
    r = np.linalg.norm(X, axis=1)
    ok = (r > RMIN) & (r < RMAX)
    return (lio.kitti_vertical_correction(X[ok]) if elev else X[ok]), lab[ok]


def update(a):
    """maps.scan_update plus, per hit voxel, the label, range and elevation of its first point."""
    k, T, v, static, short, elev = a
    X, lab = scan(k, elev)
    if static:
        X, lab = X[lab < 252], lab[lab < 252]
    P = X @ T[:3, :3].T + T[:3, 3]
    hit, first = np.unique(maps.voxel_keys(P, v), return_index=True)
    ends, l1 = P[first].copy(), lab[first]
    if short:
        o = T[:3, 3]
        dz = o[2] - ends[:, 2]
        g = np.isin(l1, GROUND) & (dz > 1.5 * v)
        ends[g] = o + (ends[g] - o) * (1 - 1.5 * v / dz[g])[:, None]
    free = np.setdiff1d(np.unique(maps.traverse(T[:3, 3], ends, v)), hit, assume_unique=True)
    X1 = X[first]
    return hit, free, l1, np.linalg.norm(X1, axis=1)


def build(poses, idx, v=V, static=False, short=False, elev=False):
    m = maps.OccupancyMap(v)
    for hit, free, *_ in POOL.imap(update, [(k, poses[k], v, static, short, elev) for k in idx]):
        m.integrate(hit, free)
    return m


def score(m, evidence):
    """(hit agreeing, hit known, crossed agreeing, crossed known) and the state of every held-out hit voxel."""
    n, st = np.zeros(4, int), []
    for hit, free, *_ in evidence:
        a, b = m.state(hit), m.state(free)
        n += [(a == 1).sum(), (a != 0).sum(), (b == -1).sum(), (b != 0).sum()]
        st.append(a)
    return n, np.concatenate(st)


OUT = {}


def who(st, E):
    """Hit agreement split by what the held-out point is (SemanticKITTI label) and, for the ground, its range."""
    lab, rng = (np.concatenate([e[i] for e in E]) for i in (2, 3))
    known, grd, mov = st != 0, np.isin(lab, GROUND), lab >= 252
    parts = {"moving": mov, "ground, under 10 m": grd & (rng < 10), "ground, 10 to 20 m": grd & (rng >= 10) & (rng < 20),
             "ground, over 20 m": grd & (rng >= 20), "vegetation": np.isin(lab, [70, 71]), "building, fence": np.isin(lab, [50, 51])}
    parts["other"] = ~np.any(list(parts.values()), 0)
    wrong = known & (st == -1)
    return {k: dict(share_of_hits=round(100 * (p & known).sum() / known.sum(), 1),
                    share_of_misread=round(100 * (p & wrong).sum() / wrong.sum(), 1),
                    hit=round(100 * (p & (st == 1)).sum() / max((p & known).sum(), 1), 1)) for k, p in parts.items()}


def row(name, n):
    OUT[name] = dict(hit=round(100 * n[0] / n[1], 2), crossed=round(100 * n[2] / n[3], 2),
                     total=round(100 * (n[0] + n[2]) / (n[1] + n[3]), 2), all_free=round(100 * n[3] / (n[1] + n[3]), 2),
                     n_hit=int(n[1]), n_crossed=int(n[3]))
    print(f"{name:<34}", OUT[name], flush=True)


if __name__ == "__main__":
    POOL = Pool(6)
    ev = lambda v=V, static=False, idx=hold, elev=False: POOL.map(update, [(k, S[k], v, static, False, elev) for k in idx])
    E = ev()
    m = build(S, kept)
    n, st = score(m, E)
    row("base", n)
    OUT["who"] = who(st, E)
    print(json.dumps(OUT["who"], indent=1), flush=True)
    # the street driven twice: held-out scans with a pose of the other pass within 5 m
    twice = [bool((np.linalg.norm(S[np.abs(np.arange(len(S)) - k) > 300, :3, 3] - S[k, :3, 3], axis=1) < 5).any()) for k in hold]
    for nm, w in (("revisit: driven twice", True), ("revisit: driven once", False)):
        row(nm, score(m, [e for e, t in zip(E, twice) if t == w])[0])
    row("in-sample", score(m, ev(idx=kept))[0])
    Es = ev(static=True)
    row("base, moving hits left out", score(m, Es)[0])
    row("static", score(build(S, kept, static=True), Es)[0])
    row("short", score(build(S, kept, short=True), E)[0])
    Ee = ev(elev=True)
    row("elevation", score(build(S, kept, elev=True), Ee)[0])
    lims, maps.L_MIN, maps.L_MAX = (maps.L_MIN, maps.L_MAX), -np.inf, np.inf
    row("no clamp", score(build(S, kept), E)[0])
    maps.L_MIN, maps.L_MAX = lims
    for v in (0.4,) if SMOKE else (0.1, 0.4):
        row(f"voxel {v}", score(build(S, kept, v), ev(v))[0])
        row(f"voxel {v}, short", score(build(S, kept, v, short=True), ev(v))[0])
    # pose error inside one pass: neighbours only, ground truth against scan-to-scan ICP (chapter 28's odometry settings)
    import open3d as o3d
    reg = o3d.pipelines.registration

    def cloud(k, elev):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan(k, elev)[0])).voxel_down_sample(0.2)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
        return c

    def registered(k, nb, elev):
        """Poses of the neighbours nb, each registered onto held-out scan k (point-to-plane, 1 m then 0.3 m)."""
        Q, tgt = S.copy(), cloud(k, elev)
        for j in nb:
            T, src = pose.inv_T(S[k]) @ S[j], cloud(j, elev)
            for d in (1.0, 0.3):
                T = reg.registration_icp(src, tgt, d, T, reg.TransformationEstimationPointToPlane()).transformation
            Q[j] = S[k] @ T
        return Q
    names = ["window, ground truth", "window, ICP poses", "window, ICP poses, short", "window, ICP poses, short, elevation"]
    tot, states, moved = {n: np.zeros(4, int) for n in names}, {n: [] for n in names}, []
    for k, e, ee in zip(hold, E, Ee):
        nb = [j for j in kept if abs(j - k) <= 2 * STRIDE]
        Q, Qe = registered(k, nb, False), registered(k, nb, True)
        for j in nb:                                             # what the correction does to a point 20 m ahead
            x = np.array([20.0, 0, 0, 1])
            moved.append((Q[j] @ x - S[j] @ x)[:3])
        for nm, P, ev_, kw in zip(names, (S, Q, Q, Qe), (e, e, e, ee), ({}, {}, dict(short=True), dict(short=True, elev=True))):
            n, st = score(build(P, nb, **kw), [ev_])
            tot[nm] += n
            states[nm].append(st)
    OUT["who_window"] = who(np.concatenate(states[names[2]]), E)
    print(json.dumps(OUT["who_window"], indent=1))
    moved = np.array(moved)
    OUT["icp_moves_20m_cm"] = dict(horizontal=round(100 * float(np.median(np.linalg.norm(moved[:, :2], axis=1))), 1),
                                   vertical=round(100 * float(np.median(np.abs(moved[:, 2]))), 1))
    print(OUT["icp_moves_20m_cm"])
    for nm, x in tot.items():
        row(nm, x)
    POOL.close()
    V = {}
    slug = lambda x: re.sub("[^a-z0-9]+", "_", x.lower()).strip("_")
    for k, x in OUT.items():
        for a, b in x.items():
            for c, d in (b.items() if isinstance(b, dict) else [("", b)]):
                V["_".join(filter(None, ("h1c", slug(k), slug(a), c)))] = f"{d:.1f}" if isinstance(d, float) else d
    if SMOKE:
        print(json.dumps(V, indent=1))
    else:
        diagnostic(__file__, V)
