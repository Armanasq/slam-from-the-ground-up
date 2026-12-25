"""Chapter 25 lab: 2D LiDAR SLAM on KITTI 00 with scans cut from the Velodyne's near-horizontal rings.

Stretch: frames 100 to 1699 of KITTI 00 (frames 0 to 13 are avoided: chapter 24 found their ground truth wrong). The car
returns at frames 1560 to 1642 to the street it drove at frames 111 to 204. Ground truth is the Velodyne pose in the frame
of scan 100 (z up), projected to (x, y, yaw).

Settings, fixed before the first run (2026-12-17). A prototype on the same data was run first: it found the thinning
bias described below and showed single-pair errors of 1 to 3 cm, so the bounds of C3 are derived (half a table cell,
one rotation step), not guessed from that prototype.
  2D scan: rings whose far-field elevation lies within +-0.75 deg, returns 3 to 80 m from the sensor
  matching: reference scan thinned to 0.1 m cell centroids, query scan to 0.25 m; table cell 0.1 m, sigma 0.2 m,
  floor at 0.6 m; window +-2 m and +-6 deg around the identity (no motion prior); rotation step eq-dtheta for the
  query's farthest point; two levels with f = 8; sub-cell refinement and covariance from the 3x3x3 score surface
  odometry: every frame matched to the previous one; loop closures: keyframes every 10th frame, a candidate is the
  nearest keyframe at least 300 frames earlier within 15 m of the odometry estimate; window +-8 m, +-8 deg, f = 16;
  accepted when the mean point log-likelihood exceeds -2.0 and the result is not on the window's edge
  pose graph: GTSAM Pose2, odometry and loop covariances from the score surface plus the variance of one lattice cell
  (r^2/12, r^2/12, dth^2/12); loop edges with a Huber kernel of width 1.345; pose 0 fixed by a prior
  grids: 0.2 m cells, every 5th scan, OctoMap's inverse sensor model and clamp (chapter 28's constants)

Checks, each with an answer independent of this code:
  G1 every sampled scan splits into 64 rings (KITTI: 64 beams, Geiger et al. pdf p. 2), and under 1 % of the 2D-scan
     points lie within 0.43 m of the road (z < -1.3 m; geometry: a ring 0.75 deg down meets a flat road 132 m away)
  C1 the two-level search with the sliding-box bound returns the brute-force pose and score on every test pair, with
     no bound violation (answer: exhaustive search)
  C2 the same search with fixed-block maxima, the lower-resolution grid of Olson's description, violates the bound on
     at least one block of the test pairs (answer: the derivation of eq-bound)
  C3 consecutive scans: median error against ground truth below 0.05 m (half a table cell) and 0.07 deg (about one
     rotation step)
  C4 chapter 24's point-to-point ICP and Open3D 0.19's on the same 2D points from the identity, max distance 1 m:
     median difference below 0.01 m and 0.05 deg
  C5 basin: from starts displaced by up to 1.5 m and 5 deg (inside the window) the correlative matcher ends within
     0.1 m and 0.2 deg of ground truth for at least 98 % of starts (Olson, pdf p. 5: error independent of the start)
  C6 the score-surface covariance is consistent: mean NEES of the odometry steps against ground truth within [1.5, 6]
     (chi-square with 3 degrees of freedom has mean 3)
  C7 a pose graph of the odometry edges alone returns the dead-reckoned odometry to 1e-6 m and 1e-7 rad (a chain has
     one solution)
  C8 at least 90 % of the accepted loop closures lie within 0.5 m and 1 deg of the ground-truth relative pose
  C9 pose-graph ATE RMSE below a third of the odometry's (after the same 2D alignment)
  C10 occupied-cell IoU with the ground-truth grid: pose graph above odometry
  N1 no NaN in any trajectory, covariance or grid (RuntimeWarnings are raised as errors)
Registered after the decision of 2026-12-20 (C6 and C9 retired; derivations at the code), on held-out frames
1700 to 4540 of KITTI 00, which this chapter had not used:
  C6r mean NEES within [1.5, 6] with the ground truth's per-step error, measured by a three-cornered hat on 100 other
      steps, added to the covariance under test
  C9r pose-graph ATE RMSE at most the 95th percentile of 100 Monte Carlo oracle graphs (ground-truth loop edges plus
      draws from each edge's own covariance)
Post hoc measurements (added after C6, C8 and C9 failed in the first smoke run; they are not checks):
  three-cornered hat on the test pairs (correlative matcher, 3D ICP, ground truth; pairwise variances, independent errors
  assumed) and the NEES of the correlative covariance against 3D ICP; every accepted loop re-estimated by chapter 24's
  3D point-to-plane ICP on the full scans, started from ground truth; an oracle pose graph whose loop edges are the
  ground-truth relative poses
Smoke: the same stretch for odometry, loops and the graph (the revisits are 800 and 1450 frames apart); 12 instead of 48 test
pairs, 4 instead of 16 brute-force pairs, 3 instead of 8 basin pairs, the first-point odometry on frames 100 to 399 only.
Run: python chapters/25-lidar-2d/validate.py [--smoke]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np

warnings.simplefilter("error", RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, GRID, SMOKE, Results, plt
from slamfoundry import datasets, maps
from slamfoundry import eval as ev
from slamfoundry import grid as gd
from slamfoundry import registration as rg

R = Results(__file__)
HERE = Path(__file__).resolve().parent
t_start = time.time()
A0, A1 = 100, 1700
RES, SIG, DMAX, WXY, WTH, F = 0.1, 0.2, 0.6, 2.0, np.radians(6.0), 8
LOOP = dict(win_xy=8.0, win_th=np.radians(8.0), coarse=16)
BAND = (-0.75, 0.75)
GRES, GSTRIDE = 0.2, 5
NP = min(24, os.cpu_count() or 1)      # results do not depend on it (ledger.md, 2026-12-21: 8 and 24 workers give identical outputs)

T_all = datasets.kitti_poses("00")
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
X2 = gd.to_2d(maps.sensor_poses(T_all, Tcv, T_ref=T_all[A0]))          # 2D truth of every frame, frame of scan 100
frames = np.arange(A0, A1)
GT = X2[A0:A1]


def raw(i):
    return datasets.kitti_velodyne(i)


def scan(i, band=BAND):
    return gd.scan_2d(raw(i), band)[0]


def matcher(ref, Q, x0, **kw):
    return gd.match(ref, Q, x0, res=RES, sigma=SIG, d_max=DMAX, **({"win_xy": WXY, "win_th": WTH, "coarse": F} | kw))


def step_err(est, gt):
    e = np.asarray(est) - np.asarray(gt)
    e[..., 2] = gd.wrap(e[..., 2])
    return e


# ---------------- G1: rings and what the 2D scan contains ----------------
def ring_stats(i):
    X = raw(i)[:, :3].astype(float)
    ring = gd.ring_index(X)
    el = gd.ring_elevations(X, ring)
    P, use = gd.scan_2d(X, BAND)
    r_all = np.hypot(X[:, 0], X[:, 1])
    m = np.isin(ring, use) & (r_all > 3.0) & (r_all < 80.0)
    az = np.degrees(np.arctan2(X[:, 1], X[:, 0]))
    steps = np.concatenate([np.abs(np.diff(az[ring == k])) for k in use])
    r = np.linalg.norm(P, axis=1)
    return dict(n_rings=int(ring.max() + 1), el=el, use=use, ground=float((X[m, 2] < -1.3).mean()), n=len(P),
                step=float(np.median(steps[steps < 5])), r50=float(np.median(r)), r95=float(np.percentile(r, 95)),
                rmax=float(r.max()), f30=float((r > 30).mean()), zspread=float(np.percentile(X[m, 2], 95) - np.percentile(X[m, 2], 5)),
                per_ring=float(np.mean([np.sum(ring == k) for k in use])))


def pmap(fn, items, chunksize=1):
    """A fresh pool per stage: workers fork with every function and array defined so far."""
    with Pool(NP) as p:
        return p.map(fn, items, chunksize=chunksize)


sample = np.linspace(A0, A1 - 1, 10 if SMOKE else 40).astype(int)
rs = pmap(ring_stats, sample)
ground = max(s["ground"] for s in rs)
R.check("G1 64 rings per scan, under 1 % road returns in the 2D scan", all(s["n_rings"] == 64 for s in rs) and ground < 0.01,
        f"rings per scan {sorted({s['n_rings'] for s in rs})}; largest road share {100 * ground:.3f} %")
nuse = [len(s["use"]) for s in rs]
R["g_rings_med"] = int(np.median(nuse))
R["g_rings_min"], R["g_rings_max"] = int(min(nuse)), int(max(nuse))
R["g_ground_pct"] = f"{100 * ground:.2f}"
R["g_pts"] = f"{np.median([s['n'] for s in rs]):.0f}"
R["g_per_ring"] = f"{np.median([s['per_ring'] for s in rs]):.0f}"
R["g_az_step_deg"] = f"{np.median([s['step'] for s in rs]):.3f}"
R["g_r50"], R["g_r95"] = f"{np.median([s['r50'] for s in rs]):.1f}", f"{np.median([s['r95'] for s in rs]):.0f}"
R["g_rmax"] = f"{np.median([s['rmax'] for s in rs]):.0f}"
R["g_f30_pct"] = f"{100 * np.median([s['f30'] for s in rs]):.0f}"
R["g_zspread_m"] = f"{np.median([s['zspread'] for s in rs]):.2f}"
R["g_spacing_30m_cm"] = f"{100 * 30 * np.radians(np.median([s['step'] for s in rs])):.0f}"
EL = np.array([s["el"] for s in rs])
R["g_el_top"], R["g_el_bottom"] = f"{np.median(EL[:, 0]):.1f}", f"{np.median(EL[:, -1]):.1f}"
R["g_el_spacing"] = f"{np.median(np.abs(np.diff(EL[:, :16], axis=1))):.2f}"
print("G1 done", time.time() - t_start)

# ---------------- test pairs: accuracy, thinning, rings, ICP against Open3D ----------------
NPAIR = 12 if SMOKE else 48
pairs = np.linspace(A0 + 5, A1 - 10, NPAIR).astype(int)


def ring_band_single(X):
    """The one ring whose elevation is nearest 0 deg, as a band for scan_2d."""
    X = np.asarray(X, float)[:, :3]
    el = gd.ring_elevations(X, gd.ring_index(X))
    e0 = el[np.argmin(np.abs(el))]
    return (e0 - 1e-6, e0 + 1e-6)


def pair_one(i):
    import open3d as o3d
    gt = gd.between(X2[i], X2[i + 1])
    A, B = raw(i), raw(i + 1)
    out = {}
    for name, band, rule in [("base", BAND, "centroid"), ("first", BAND, "first"),
                             ("one", None, "centroid"), ("wide", (-2.0, 2.0), "centroid")]:
        bA = ring_band_single(A) if band is None else band
        bB = ring_band_single(B) if band is None else band
        P0, P1 = gd.scan_2d(A, bA)[0], gd.scan_2d(B, bB)[0]
        ref, Q = gd.thin(P0, 0.1, rule), gd.thin(P1, 0.25, rule)
        t0 = time.time()
        pose, cov, info = matcher(ref, Q, np.zeros(3))
        out[name] = step_err(pose, gt)
        if name == "base":
            out["t_csm"] = time.time() - t0
            out["frac"] = info["evaluated"] / info["full"]
            Q3, r3 = np.c_[Q, np.zeros(len(Q))], np.c_[ref, np.zeros(len(ref))]
            Ts, _ = rg.register(rg.Cloud(Q3), rg.Cloud(r3), None, "point_to_point", max_dist=1.0)
            reg = o3d.pipelines.registration
            To = np.asarray(reg.registration_icp(
                o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q3)), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(r3)),
                1.0, np.eye(4), reg.TransformationEstimationPointToPoint(),
                reg.ICPConvergenceCriteria(relative_fitness=1e-10, relative_rmse=1e-10, max_iteration=60)).transformation)
            ps = gd.se2_params(Ts[[0, 1, 3]][:, [0, 1, 3]])
            po = gd.se2_params(To[[0, 1, 3]][:, [0, 1, 3]])
            out["icp"], out["o3d_diff"] = step_err(ps, gt), step_err(ps, po)
            # added after the prototype (a measurement, not a check): chapter 24's 3D point-to-plane ICP on the full
            # scans, from ground truth, to see whether the forward excess of the 2D odometry is shared
            def cloud(X):
                X = np.asarray(X, float)[:, :3]
                return rg.Cloud(rg.voxel_downsample(X[np.linalg.norm(X, axis=1) > 2.5], 0.5))
            Tg = rg.kitti_velo_relative(T_all, Tcv, i, i + 1)
            T3, _ = rg.register(cloud(B), cloud(A), Tg, "point_to_plane", max_dist=1.0)
            E3 = np.linalg.inv(Tg) @ T3
            out["icp3d"] = np.array([E3[0, 3], E3[1, 3], np.arctan2(E3[1, 0], E3[0, 0])])
            out["gtfwd"] = Tg[0, 3]
    return out


pr = pmap(pair_one, pairs)
E = {k: np.array([p[k] for p in pr]) for k in ("base", "first", "one", "wide", "icp", "o3d_diff")}
tn = lambda e: np.hypot(e[:, 0], e[:, 1])
mt, mr = np.median(tn(E["base"])), np.degrees(np.median(np.abs(E["base"][:, 2])))
R.check("C3 consecutive scans against ground truth", mt < 0.05 and mr < 0.07,
        f"median {100 * mt:.2f} cm, {mr:.4f} deg over {len(pairs)} pairs")
R["c3_t_cm"], R["c3_r_deg"], R["n_pairs"] = f"{100 * mt:.1f}", f"{mr:.3f}", len(pairs)
od = E["o3d_diff"]
R.check("C4 slamfoundry point-to-point ICP agrees with Open3D on the 2D points",
        np.median(tn(od)) < 0.01 and np.degrees(np.median(np.abs(od[:, 2]))) < 0.05,
        f"median {1000 * np.median(tn(od)):.3f} mm, {np.degrees(np.median(np.abs(od[:, 2]))):.5f} deg; largest {1000 * tn(od).max():.1f} mm")
R["c4_med_um"], R["c4_max_um"] = f"{1e6 * np.median(tn(od)):.2g}", f"{1e6 * tn(od).max():.2g}"
R["icp_t_cm"], R["icp_r_deg"] = f"{100 * np.median(tn(E['icp'])):.1f}", f"{np.degrees(np.median(np.abs(E['icp'][:, 2]))):.3f}"
for k in ("one", "wide", "first"):
    R[f"band_{k}_t_cm"] = f"{100 * np.median(tn(E[k])):.1f}"
    R[f"band_{k}_r_deg"] = f"{np.degrees(np.median(np.abs(E[k][:, 2]))):.3f}"
for k in ("base", "first"):
    R[f"yawbias_{k}_mdeg"] = f"{1000 * np.degrees(E[k][:, 2].mean()):+.1f}"
    R[f"yawbias_{k}_sem_mdeg"] = f"{1000 * np.degrees(E[k][:, 2].std(ddof=1) / np.sqrt(len(pairs))):.1f}"
I3 = np.array([p["icp3d"] for p in pr])
fwd = np.mean([p["gtfwd"] for p in pr])
R["icp3d_bias_x_pct"] = f"{100 * I3[:, 0].mean() / fwd:+.1f}"
R["csm_bias_x_pct"] = f"{100 * E['base'][:, 0].mean() / fwd:+.1f}"
R["icp3d_yawbias_mdeg"] = f"{1000 * np.degrees(I3[:, 2].mean()):+.1f}"
R["icp3d_yawbias_sem_mdeg"] = f"{1000 * np.degrees(I3[:, 2].std(ddof=1) / np.sqrt(len(pairs))):.1f}"
R["csm_ms"] = f"{1000 * np.median([p['t_csm'] for p in pr]):.0f}"
R["csm_frac_pct"] = f"{100 * np.median([p['frac'] for p in pr]):.1f}"
print("pairs done", time.time() - t_start)

# ---------------- C1, C2: the two-level search against brute force ----------------
NB = 4 if SMOKE else 16
bpairs = pairs[np.linspace(0, len(pairs) - 1, NB).astype(int)]


def brute_one(i):
    ref, Q = gd.thin(scan(i), 0.1), gd.thin(scan(i + 1), 0.25)
    dth = gd.angle_step(RES, np.linalg.norm(Q, axis=1).max())
    lo, hi = np.minimum(ref.min(0), Q.min(0)) - WXY - 1, np.maximum(ref.max(0), Q.max(0)) + WXY + 1
    tab = gd.Table(ref, RES, SIG, DMAX, np.r_[lo, hi])
    t0 = time.time()
    pb, sb, ib = gd.correlate(tab, Q, np.zeros(3), WXY, WTH, dth)
    tb = time.time() - t0
    t0 = time.time()
    pc, sc, ic = gd.correlate(tab, Q, np.zeros(3), WXY, WTH, dth, coarse=F)
    tc = time.time() - t0
    pa, sa, ia = gd.correlate(tab, Q, np.zeros(3), WXY, WTH, dth, coarse=F, aligned=True)
    return dict(same=ib["index"] == ic["index"] and abs(sb - sc) < 1e-6, viol=ic["bound_violations"],
                aviol=ia["bound_violations"], asame=ib["index"] == ia["index"], adiff=step_err(pa, pb), tb=tb, tc=tc,
                frac=ic["evaluated"] / ib["evaluated"], afrac=ia["evaluated"] / ib["evaluated"])


br = pmap(brute_one, bpairs)
R.check("C1 two-level search (sliding-box bound) equals brute force", all(b["same"] for b in br) and sum(b["viol"] for b in br) == 0,
        f"{sum(b['same'] for b in br)}/{len(br)} identical, {sum(b['viol'] for b in br)} bound violations")
R.check("C2 fixed-block maxima violate the bound somewhere", sum(b["aviol"] for b in br) > 0,
        f"{sum(b['aviol'] for b in br)} violating blocks over {len(br)} pairs; results differ from brute force on "
        f"{sum(not b['asame'] for b in br)} pairs")
R["c1_pairs"] = len(br)
R["c2_viol"], R["c2_differ"] = sum(b["aviol"] for b in br), sum(not b["asame"] for b in br)
ad = np.array([b["adiff"] for b in br])
R["c2_maxdiff_cm"] = f"{100 * tn(ad).max():.0f}"
R["c2_maxdiff_deg"] = f"{np.degrees(np.abs(ad[:, 2]).max()):.3f}"
R["brute_s"], R["two_level_s"] = f"{np.median([b['tb'] for b in br]):.1f}", f"{np.median([b['tc'] for b in br]):.2f}"
R["two_level_frac_pct"] = f"{100 * np.median([b['frac'] for b in br]):.1f}"
R["aligned_frac_pct"] = f"{100 * np.median([b['afrac'] for b in br]):.1f}"
print("brute done", time.time() - t_start)

# ---------------- C5: basin of the correlative matcher and of ICP ----------------
NBAS = 3 if SMOKE else 8
bas_pairs = pairs[np.linspace(0, len(pairs) - 1, NBAS).astype(int)]
DTS, YAWS = [0.0, 0.5, 1.0, 1.5], [0.0, 2.5, 5.0]
rngb = np.random.default_rng(25)
starts = [(int(i), dt, yw, rngb.uniform(0, 2 * np.pi), int(rngb.choice([-1, 1]))) for i in bas_pairs
          for dt in DTS for yw in YAWS for _ in range(2)]


def basin_one(a):
    i, dt, yw, th, sg = a
    gt = gd.between(X2[i], X2[i + 1])
    x0 = gt + np.array([dt * np.cos(th), dt * np.sin(th), sg * np.radians(yw)])
    ref, Q = gd.thin(scan(i), 0.1), gd.thin(scan(i + 1), 0.25)
    pose, _, _ = matcher(ref, Q, x0)
    T0 = np.eye(4)
    T0[:2, :2] = gd.se2(*x0)[:2, :2]
    T0[:2, 3] = x0[:2]
    Ti, _ = rg.register(rg.Cloud(np.c_[Q, np.zeros(len(Q))]), rg.Cloud(np.c_[ref, np.zeros(len(ref))]), T0,
                        "point_to_point", max_dist=1.0)
    return step_err(pose, gt), step_err(gd.se2_params(Ti[[0, 1, 3]][:, [0, 1, 3]]), gt)


bres = pmap(basin_one, starts)
ok_c = np.array([np.hypot(*e[:2]) < 0.1 and abs(e[2]) < np.radians(0.2) for e, _ in bres])
ok_i = np.array([np.hypot(*e[:2]) < 0.1 and abs(e[2]) < np.radians(0.2) for _, e in bres])
R.check("C5 correlative matcher succeeds from every start inside its window", ok_c.mean() >= 0.98,
        f"{ok_c.sum()}/{len(ok_c)} starts within 0.1 m and 0.2 deg; ICP {ok_i.sum()}/{len(ok_i)}")
sdt = np.array([s[1] for s in starts])
syw = np.array([s[2] for s in starts])
R["c5_csm_pct"], R["c5_icp_pct"], R["c5_starts"] = f"{100 * ok_c.mean():.0f}", f"{100 * ok_i.mean():.0f}", len(starts)
R["c5_icp_far_pct"] = f"{100 * ok_i[(sdt == 1.5) & (syw == 5.0)].mean():.0f}"
R["c5_icp_near_pct"] = f"{100 * ok_i[(sdt == 0.0) & (syw == 0.0)].mean():.0f}"
print("basin done", time.time() - t_start)


# ---------------- odometry ----------------
def odo_one(a):
    i, rule = a
    ref, Q = gd.thin(scan(i), 0.1, rule), gd.thin(scan(i + 1), 0.25, rule)
    pose, cov, info = matcher(ref, Q, np.zeros(3))
    return pose, (np.full((3, 3), np.nan) if cov is None else cov), info["score"], len(Q), info["edge"], info["dth"], \
        info["olson_cov"]


def chain(x_start, rel):
    x = [np.asarray(x_start, float)]
    for d in rel:
        x.append(gd.compose(x[-1], d))
    return np.array(x)


od = pmap(odo_one, [(int(i), "centroid") for i in frames[:-1]], chunksize=4)
REL = np.array([o[0] for o in od])
COV = np.array([o[1] for o in od])
SCORE = np.array([o[2] / o[3] for o in od])                       # mean log-likelihood per query point
DTH = np.median([o[5] for o in od])
GTREL = np.array([gd.between(X2[i], X2[i + 1]) for i in frames[:-1]])
ERR = step_err(REL, GTREL)
ODO = chain(GT[0], REL)
R["odo_edge"] = int(sum(o[4] for o in od))
R["odo_cov_none"] = int(np.isnan(COV[:, 0, 0]).sum())
R["dth_deg"] = f"{np.degrees(DTH):.3f}"
first_frames = frames[:300] if SMOKE else frames
odf = pmap(odo_one, [(int(i), "first") for i in first_frames[:-1]], chunksize=4)
ODO_FIRST = chain(GT[0], np.array([o[0] for o in odf]))
n_f = len(ODO_FIRST)
R["first_heading_drift_deg"] = f"{np.degrees(gd.wrap(ODO_FIRST[-1, 2] - GT[n_f - 1, 2])):+.1f}"
R["centroid_heading_drift_deg"] = f"{np.degrees(gd.wrap(ODO[n_f - 1, 2] - GT[n_f - 1, 2])):+.1f}"
R["first_pos_drift_m"] = f"{np.hypot(*(ODO_FIRST[-1, :2] - GT[n_f - 1, :2])):.1f}"
R["centroid_pos_drift_m"] = f"{np.hypot(*(ODO[n_f - 1, :2] - GT[n_f - 1, :2])):.1f}"
R["first_frames"] = n_f
R["odo_bias_x_cm"] = f"{100 * ERR[:, 0].mean():+.2f}"
R["odo_bias_x_pct"] = f"{100 * ERR[:, 0].mean() / GTREL[:, 0].mean():+.1f}"
# (post hoc, after the heading-error curve jumped and came back near frame 350) the longest run of ground-truth steps
# that repeat to 1e-3 deg in yaw and 2 mm forward: an interpolated stretch, not a measured one
same = (np.abs(np.diff(np.degrees(GTREL[:, 2]))) < 1e-3) & (np.abs(np.diff(GTREL[:, 0])) < 2e-3)
runs, k0 = [], None
for k, v in enumerate(np.r_[same, False]):
    if v and k0 is None:
        k0 = k
    elif not v and k0 is not None:
        runs.append((k0, k + 1))
        k0 = None
r0, r1 = max(runs, key=lambda r: r[1] - r[0])
R["gt_flat_from"], R["gt_flat_to"], R["gt_flat_n"] = int(frames[r0]), int(frames[r1 - 1]), r1 - r0
R["gt_flat_dyaw_deg"], R["gt_flat_fwd_m"] = f"{np.degrees(GTREL[r0, 2]):+.3f}", f"{GTREL[r0, 0]:.2f}"
R["gt_flat_yaw_gt_deg"] = f"{np.degrees(GTREL[r0:r1, 2].sum()):+.2f}"
R["gt_flat_yaw_csm_deg"] = f"{np.degrees(REL[r0:r1, 2].sum()):+.2f}"
R["gt_flat_csm_dyaw_lo"], R["gt_flat_csm_dyaw_hi"] = (f"{np.degrees(REL[r0:r1, 2].min()):+.2f}",
                                                       f"{np.degrees(REL[r0:r1, 2].max()):+.2f}")
print("odometry done", time.time() - t_start)

# C6: is the score-surface covariance consistent?
okc = ~np.isnan(COV[:, 0, 0])
nees = np.array([e @ np.linalg.solve(c, e) for e, c in zip(ERR[okc], COV[okc])])
R.check("C6 score-surface covariance is consistent (mean NEES in [1.5, 6])", 1.5 <= nees.mean() <= 6,
        f"mean NEES {nees.mean():.1f}, median {np.median(nees):.1f} over {len(nees)} steps")
R["c6_nees_mean"], R["c6_nees_med"] = f"{nees.mean():.0f}", f"{np.median(nees):.1f}"
sd = np.sqrt(np.array([np.diag(c) for c in COV[okc]]))
R["c6_sd_x_cm"], R["c6_sd_y_cm"] = f"{100 * np.median(sd[:, 0]):.2f}", f"{100 * np.median(sd[:, 1]):.2f}"
R["c6_sd_th_deg"] = f"{np.degrees(np.median(sd[:, 2])):.4f}"
R["c6_err_x_cm"], R["c6_err_y_cm"] = f"{100 * np.std(ERR[:, 0]):.2f}", f"{100 * np.std(ERR[:, 1]):.2f}"
R["c6_err_th_deg"] = f"{np.degrees(np.std(ERR[:, 2])):.4f}"
OLS = np.array([o[6] for o in od])
R["olson_sd_x_cm"] = f"{100 * np.median(np.sqrt(np.maximum(OLS[:, 0, 0], 0))):.3f}"
R["olson_sd_th_deg"] = f"{np.degrees(np.median(np.sqrt(np.maximum(OLS[:, 2, 2], 0)))):.5f}"
# (post hoc) three-cornered hat on the test pairs: with independent errors, var(a - b) = var(a) + var(b) for each pair
# of the correlative matcher, 3D ICP and ground truth, so the three variances follow from the three differences
D3 = step_err(E["base"], I3)
v_cg, v_ig, v_ci = E["base"].var(0), I3.var(0), D3.var(0)
HAT = {"gt": (v_cg + v_ig - v_ci) / 2, "csm": (v_cg + v_ci - v_ig) / 2, "icp": (v_ig + v_ci - v_cg) / 2}
for k, v in HAT.items():
    s3 = np.sqrt(np.maximum(v, 0.0))
    R[f"hat_{k}_x_cm"], R[f"hat_{k}_y_cm"] = f"{100 * s3[0]:.2f}", f"{100 * s3[1]:.2f}"
    R[f"hat_{k}_th_mdeg"] = f"{1000 * np.degrees(s3[2]):.0f}"
covp = COV[pairs - A0]
okp = ~np.isnan(covp[:, 0, 0])
R["c6_nees_gt_pairs"] = f"{np.mean([e @ np.linalg.solve(c, e) for e, c in zip(E['base'][okp], covp[okp])]):.1f}"
R["c6_nees_icp_pairs"] = f"{np.mean([e @ np.linalg.solve(c, e) for e, c in zip(D3[okp], covp[okp])]):.1f}"

# ---------------- the bad match: located by the score alone ----------------
kbad = int(np.argmin(SCORE))
FBAD = int(frames[kbad])
terr = tn(ERR)
R["bad_frame"] = FBAD
R["bad_score"], R["score_med"] = f"{SCORE[kbad]:.2f}", f"{np.median(SCORE):.2f}"
R["bad_err_cm"], R["bad_err_deg"] = f"{100 * terr[kbad]:.0f}", f"{np.degrees(abs(ERR[kbad, 2])):.2f}"
R["bad_rank"] = int((terr > terr[kbad]).sum()) + 1
R["worst_frame"], R["worst_err_cm"] = int(frames[np.argmax(terr)]), f"{100 * terr.max():.0f}"
R["err_p99_cm"], R["err_med_cm"] = f"{100 * np.percentile(terr, 99):.1f}", f"{100 * np.median(terr):.1f}"
low = SCORE < np.percentile(SCORE, 1)
R["lowscore_err_med_cm"] = f"{100 * np.median(terr[low]):.1f}"
print(f"bad match at {FBAD}: score {SCORE[kbad]:.2f}, error {100 * terr[kbad]:.1f} cm")
# (post hoc) the step with the largest error is shown as the failure; what makes it fail: points of the query scan that
# miss the reference by over 0.4 m under the true motion, and the steepness of the surface they lie on (3D normals)
kw = int(np.argmax(terr))
FW = int(frames[kw])
R["worst_err_x_cm"], R["worst_err_y_cm"] = f"{100 * ERR[kw, 0]:+.0f}", f"{100 * ERR[kw, 1]:+.0f}"
R["worst_err_deg"] = f"{np.degrees(ERR[kw, 2]):+.2f}"
R["worst_score"] = f"{SCORE[kw]:.2f}"
R["worst_cov_sd_cm"] = f"{100 * np.sqrt(np.linalg.eigvalsh(COV[kw, :2, :2]).max()):.1f}"


def horiz_one(i):
    import open3d as o3d
    from scipy.spatial import cKDTree
    X = raw(i + 1)[:, :3].astype(float)
    _, use = gd.scan_2d(X, BAND)
    r = np.hypot(X[:, 0], X[:, 1])
    m = np.isin(gd.ring_index(X), use) & (r > 3.0) & (r < 80.0)       # the mask of gd.scan_2d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(30))
    nz = np.abs(np.asarray(pc.normals)[m, 2])
    ref, gt = gd.thin(scan(i), 0.1), gd.between(X2[i], X2[i + 1])
    mis = cKDTree(ref).query(gd.transform(gt, X[m, :2]))[0] > 0.4
    pose_v, _, _ = matcher(ref, gd.thin(X[m, :2][nz <= 0.7], 0.25), np.zeros(3))
    pose_3, _ = rg.register(*(rg.Cloud(rg.voxel_downsample(Y[np.linalg.norm(Y, axis=1) > 2.5], 0.5))
                              for Y in (X, raw(i)[:, :3].astype(float))),
                            rg.kitti_velo_relative(T_all, Tcv, i, i + 1), "point_to_plane", max_dist=1.0)
    return dict(mis=mis.mean(), r_mis=np.median(r[m][mis]), nz_mis=np.median(nz[mis]), nz_fit=np.median(nz[~mis]),
                hz_mis=(nz[mis] > 0.7).mean(), hz_fit=(nz[~mis] > 0.7).mean(), err_v=step_err(pose_v, gt),
                err_3=step_err(gd.to_2d(pose_3[None])[0], gt))


HZ = dict(zip(("w", "good"), pmap(horiz_one, [FW, 1000])))
for k, h in HZ.items():
    R[f"hz_{k}_mis_pct"], R[f"hz_{k}_r_mis"] = f"{100 * h['mis']:.0f}", f"{h['r_mis']:.0f}"
    R[f"hz_{k}_nz_mis"], R[f"hz_{k}_nz_fit"] = f"{h['nz_mis']:.2f}", f"{h['nz_fit']:.2f}"
    R[f"hz_{k}_hz_mis_pct"], R[f"hz_{k}_hz_fit_pct"] = f"{100 * h['hz_mis']:.0f}", f"{100 * h['hz_fit']:.0f}"
    R[f"hz_{k}_errv_cm"] = f"{100 * np.hypot(*h['err_v'][:2]):.1f}"
    R[f"hz_{k}_errv_deg"] = f"{np.degrees(abs(h['err_v'][2])):.3f}"
    R[f"hz_{k}_err3_cm"] = f"{100 * np.hypot(*h['err_3'][:2]):.1f}"

# ---------------- loop closures ----------------
KEY = np.arange(0, len(frames), 10)
cand = []
for j in KEY:
    prev = KEY[KEY <= j - 300]
    if len(prev) == 0:
        continue
    d = np.hypot(*(ODO[prev, :2] - ODO[j, :2]).T)
    if d.min() < 15.0:
        cand.append((int(prev[np.argmin(d)]), int(j)))


def loop_one(a):
    i, j = a
    ref, Q = gd.thin(scan(frames[i]), 0.1), gd.thin(scan(frames[j]), 0.25)
    pose, cov, info = matcher(ref, Q, gd.between(ODO[i], ODO[j]), **LOOP)
    return pose, cov, info["score"] / len(Q), info["edge"]


lres = pmap(loop_one, cand)
loops = [(i, j, p, c) for (i, j), (p, c, s, e) in zip(cand, lres) if s > -2.0 and not e and c is not None]
lerr = np.array([step_err(p, gd.between(GT[i], GT[j])) for i, j, p, c in loops]) if loops else np.zeros((0, 3))
lok = (tn(lerr) < 0.5) & (np.abs(lerr[:, 2]) < np.radians(1.0)) if loops else np.zeros(0, bool)
R.check("C8 accepted loop closures agree with ground truth", len(loops) > 0 and lok.mean() >= 0.9,
        f"{len(loops)} accepted of {len(cand)} candidates; {lok.sum()} within 0.5 m and 1 deg; errors "
        f"{', '.join(f'{100 * t:.0f}' for t in tn(lerr))} cm")
R["loops_cand"], R["loops_acc"] = len(cand), len(loops)
R["loops_ok"] = int(lok.sum())
if loops:
    R["loop_err_med_cm"], R["loop_err_max_cm"] = f"{100 * np.median(tn(lerr)):.0f}", f"{100 * tn(lerr).max():.0f}"
    R["loop_err_max_deg"] = f"{np.degrees(np.abs(lerr[:, 2]).max()):.2f}"
    R["loop_offset_m"] = f"{np.median([np.hypot(*gd.between(ODO[i], ODO[j])[:2] - p[:2]) for i, j, p, c in loops]):.1f}"
    R["loop_frames"] = f"{frames[loops[0][1]]} to {frames[loops[-1][1]]}"


# (post hoc) each accepted loop re-estimated by 3D point-to-plane ICP on the full scans, started from ground truth
def loop_icp3d(a):
    fi, fj = a
    Tg = rg.kitti_velo_relative(T_all, Tcv, fi, fj)
    cl = lambda X: rg.Cloud(rg.voxel_downsample(np.asarray(X, float)[np.linalg.norm(X[:, :3], axis=1) > 2.5, :3], 0.5))
    return gd.to_2d(rg.register(cl(raw(fj)), cl(raw(fi)), Tg, "point_to_plane", max_dist=1.0)[0][None])[0]


if loops:
    L3 = np.array(pmap(loop_icp3d, [(int(frames[i]), int(frames[j])) for i, j, p, c in loops]))
    d_ci = step_err(np.array([p for i, j, p, c in loops]), L3)
    d_ig = step_err(L3, np.array([gd.between(GT[i], GT[j]) for i, j, p, c in loops]))
    R["loop_icp_med_cm"], R["loop_icp_max_cm"] = f"{100 * np.median(tn(d_ci)):.1f}", f"{100 * tn(d_ci).max():.1f}"
    R["loop_icp_max_deg"] = f"{np.degrees(np.abs(d_ci[:, 2]).max()):.2f}"
    R["loop_icpgt_med_cm"], R["loop_icpgt_max_cm"] = f"{100 * np.median(tn(d_ig)):.0f}", f"{100 * tn(d_ig).max():.0f}"
    R["loop_icpgt_max_deg"] = f"{np.degrees(np.abs(d_ig[:, 2]).max()):.2f}"
    groups = [[loops[0]]]
    for lp in loops[1:]:
        if frames[lp[1]] - frames[groups[-1][-1][1]] <= 30:
            groups[-1].append(lp)
        else:
            groups.append([lp])
    R["loop_ngroups"] = len(groups)
    R["loop_groups"] = "; ".join(f"{min(frames[l[0]] for l in g)} to {max(frames[l[0]] for l in g)} against "
                                 f"{min(frames[l[1]] for l in g)} to {max(frames[l[1]] for l in g)}" for g in groups)
FL = np.array(pmap(loop_icp3d, [(int(frames[k]), int(frames[k + 1])) for k in range(r0, r1)]))
R["gt_flat_yaw_icp_deg"] = f"{np.degrees(FL[:, 2].sum()):+.2f}"                      # (post hoc) 3D ICP over that stretch
print("loops done", time.time() - t_start, len(cand), len(loops))

# ---------------- the pose graph ----------------
floor = np.diag([RES ** 2 / 12, RES ** 2 / 12, DTH ** 2 / 12])
cov_use = np.where(np.isnan(COV), 0.0, COV) + floor
odo_edges = [(k, k + 1, REL[k], cov_use[k], False) for k in range(len(REL))]
chain_only = gd.pose_graph(ODO, odo_edges)
dev = np.abs(chain_only - ODO)
dev[:, 2] = np.abs(gd.wrap(chain_only[:, 2] - ODO[:, 2]))
R.check("C7 odometry-only graph reproduces dead reckoning", dev[:, :2].max() < 1e-6 and dev[:, 2].max() < 1e-7,
        f"largest difference {dev[:, :2].max():.2e} m, {dev[:, 2].max():.2e} rad")
loop_edges = [(i, j, p, c + floor, True) for i, j, p, c in loops]
PG = gd.pose_graph(ODO, odo_edges + loop_edges, huber=1.345)


def score(est):
    G4, E4 = gd.to_4x4(GT), gd.to_4x4(est)
    A, _ = ev.align(G4, E4, "yaw")
    e, ate = ev.ate(G4, A)
    rt, rr = ev.rpe(G4, E4, 10)
    kt, kr = ev.kitti_score(G4, E4)
    return dict(ate=ate, ate_max=e.max(), rpe_t=np.sqrt(np.mean(rt ** 2)), rpe_r=np.degrees(np.sqrt(np.mean(rr ** 2))),
                kt=100 * kt, kr=np.degrees(kr) * 100, end=np.hypot(*(est[-1, :2] - GT[-1, :2])))


SC = {"odo": score(ODO), "pg": score(PG)}
for k, s in SC.items():
    R[f"{k}_ate_m"], R[f"{k}_ate_max_m"] = f"{s['ate']:.2f}", f"{s['ate_max']:.2f}"
    R[f"{k}_rpe_t_cm"], R[f"{k}_rpe_r_deg"] = f"{100 * s['rpe_t']:.1f}", f"{s['rpe_r']:.3f}"
    R[f"{k}_kitti_pct"], R[f"{k}_kitti_deg"] = f"{s['kt']:.2f}", f"{s['kr']:.3f}"
R.check("C9 loop closures cut the ATE to below a third", SC["pg"]["ate"] < SC["odo"]["ate"] / 3,
        f"ATE RMSE odometry {SC['odo']['ate']:.2f} m, pose graph {SC['pg']['ate']:.2f} m")
# (post hoc) oracle: the same graph with every loop edge set to the ground-truth relative pose, held tight
orc = [(i, j, gd.between(GT[i], GT[j]), np.diag([1e-4, 1e-4, 1e-6]), False) for i, j, p, c in loops]
R["oracle_ate_m"] = f"{score(gd.pose_graph(ODO, odo_edges + orc))['ate']:.2f}"
R["length_m"] = f"{ev.path_length(gd.to_4x4(GT))[-1]:.0f}"
R["n_frames"] = len(frames)
print("graph done", time.time() - t_start)

# ---------------- grids ----------------
gidx = np.arange(0, len(frames), GSTRIDE)
box = np.r_[GT[:, :2].min(0) - 82, GT[:, :2].max(0) + 82]
G0 = gd.Grid(*box, GRES)


def cells_one(k):
    return G0.cells(CUR[k], scan(frames[k]))


def grid_from(poses, idx=gidx, clamp=True):
    kw = {} if clamp else dict(l_min=-np.inf, l_max=np.inf)
    g = gd.Grid(*box, GRES, **kw)
    global CUR
    CUR = poses
    with Pool(NP) as p:
        for hit, free in p.imap(cells_one, [int(k) for k in idx], chunksize=2):
            g.l[hit[:, 0], hit[:, 1]] = np.clip(g.l[hit[:, 0], hit[:, 1]] + g.l_occ, g.l_min, g.l_max)   # eq-logodds-2d
            g.l[free[:, 0], free[:, 1]] = np.clip(g.l[free[:, 0], free[:, 1]] + g.l_free, g.l_min, g.l_max)
    return g


GRIDS = {"gt": grid_from(GT), "odo": grid_from(ODO), "pg": grid_from(PG)}
occ_gt = GRIDS["gt"].occupied_keys()
for k in ("odo", "pg"):
    R[f"{k}_iou"] = f"{maps.iou(GRIDS[k].occupied_keys(), occ_gt):.3f}"
    R[f"{k}_chamfer_m"] = f"{maps.chamfer(GRIDS[k].occupied_xy(), GRIDS['gt'].occupied_xy())[0]:.2f}"
R.check("C10 the pose-graph grid is closer to the ground-truth grid than the odometry grid",
        float(R.values["pg_iou"]) > float(R.values["odo_iou"]), f"IoU pose graph {R.values['pg_iou']}, odometry {R.values['odo_iou']}")
R["grid_scans"] = len(gidx)
R["grid_cells_M"] = f"{GRIDS['gt'].l.size / 1e6:.1f}"
R["grid_MB"] = f"{GRIDS['gt'].l.nbytes / 1e6:.0f}"
R["rbpf_30_MB"] = f"{30 * GRIDS['gt'].l.nbytes / 1e6:.0f}"                  # one float32 grid per particle, 30 particles
# clamping: the same evidence without the clamp
g_nc = grid_from(GT, clamp=False)
s_c, s_n = np.sign(GRIDS["gt"].l), np.sign(g_nc.l)
R["clamp_changed"] = int((s_c != s_n).sum())
R["clamp_occ_to_free"] = int(((s_n > 0) & (s_c < 0)).sum())
R["clamp_occ_gt"] = int((s_c > 0).sum())
R["clamp_l_max_unclamped"] = f"{g_nc.l.max():.0f}"
R["clamp_l_min_unclamped"] = f"{g_nc.l.min():.0f}"
R["clamp_flip_after_max"] = int(np.ceil(maps.L_MAX / -maps.L_FREE))
R["clamp_hits_to_max"] = int(np.ceil(maps.L_MAX / maps.L_OCC))
print("grids done", time.time() - t_start)

# ---------------- the smear of the bad match ----------------
win = np.arange(max(kw - 60, 0), min(kw + 61, len(frames)))
local_odo = chain(GT[win[0]], REL[win[0]:win[-1]])
fixed_rel = REL[win[0]:win[-1]].copy()
fixed_rel[kw - win[0]] = GTREL[kw]
local_fix = chain(GT[win[0]], fixed_rel)
PO, PF, PGt = (np.zeros((len(frames), 3)) for _ in range(3))
PO[win], PF[win], PGt[win] = local_odo, local_fix, GT[win]
widx = win[::2]
loc = {"bad": grid_from(PO, widx), "fixed": grid_from(PF, widx), "gt": grid_from(PGt, widx)}
lk = {k: g.occupied_keys() for k, g in loc.items()}
R["smear_iou_bad"], R["smear_iou_fixed"] = f"{maps.iou(lk['bad'], lk['gt']):.3f}", f"{maps.iou(lk['fixed'], lk['gt']):.3f}"
R["smear_chamfer_bad_cm"] = f"{100 * maps.chamfer(loc['bad'].occupied_xy(), loc['gt'].occupied_xy())[0]:.1f}"
R["smear_chamfer_fixed_cm"] = f"{100 * maps.chamfer(loc['fixed'].occupied_xy(), loc['gt'].occupied_xy())[0]:.1f}"
R["smear_end_cm"] = f"{100 * np.hypot(*(local_odo[-1, :2] - local_fix[-1, :2])):.0f}"
R["smear_30m_cm"] = f"{100 * (terr[kw] + 30 * abs(ERR[kw, 2])):.0f}"
print("smear done", time.time() - t_start)

# ---------------- C6r, C9r (registered after the decision of 2026-12-20) ----------------
# Held-out data, declared before the first run of this section: frames 1700 to 4540 of KITTI 00 (H0, H1). Neither the
# odometry, the loops nor the graph of this chapter touched them before; the replacements' author had not looked at them.
# The same matcher, loop rule and graph settings as above; loop candidates only within the held-out stretch. Smoke and
# full run compute these two checks identically (fewer pairs or draws would be fewer runs of a statistic).
H0, H1 = 1700, 4541
HF = np.arange(H0, H1)
GT_H = X2[H0:H1]
N6, NMC = 200, 100                     # C6r test steps (100 floor + 100 NEES), C9r Monte Carlo draws


def hat_var(a, b, c):
    """Three-cornered hat: variance of a's error from the pairwise differences a-b, a-c, b-c (independent errors)."""
    return (np.var(a - b, 0) + np.var(a - c, 0) - np.var(b - c, 0)) / 2


def nees_mean(e, S):
    return float(np.mean([x @ np.linalg.solve(c, x) for x, c in zip(e, S)]))


# rule 8: the C6r machinery on cases with known outcomes (seeded, no data)
_rg = np.random.default_rng(2026_12_20)
_P, _Q = np.diag([0.9e-2, 0.8e-2, 2.2e-4]) ** 2, np.diag([1.4e-2, 1.3e-2, 3.0e-4]) ** 2
_e = _rg.multivariate_normal(np.zeros(3), _P + _Q, 100)
assert 1.5 <= nees_mean(_e, [_P + _Q] * 100) <= 6, "C6r self-test: a consistent covariance must pass"
assert not 1.5 <= nees_mean(_e, [(_P + _Q) / 10] * 100) <= 6, "C6r self-test: a 10x optimistic covariance must fail"
_g, _a, _b = (_rg.normal(0, s, (4000, 3)) for s in (1.0, 2.0, 0.5))
assert np.allclose(hat_var(_g, _a, _b), 1.0, rtol=0.15), "C6r self-test: the hat must recover a known variance"

odh = pmap(odo_one, [(int(i), "centroid") for i in HF[:-1]], chunksize=4)
REL_H = np.array([o[0] for o in odh])
COV_H = np.array([o[1] for o in odh])
GTREL_H = np.array([gd.between(X2[i], X2[i + 1]) for i in HF[:-1]])
ODO_H = chain(GT_H[0], REL_H)

# C6r. Claim: the score-surface covariance P of an odometry step is consistent once the reference's own error is
# counted. Derivation: with e = csm - gt, independent errors and P correct, e ~ N(0, P + Q) with Q the ground truth's
# per-step error covariance, so E[e^T (P + Q)^-1 e] = 3 (chi-square, 3 dof); the interval [1.5, 6] is C6's (a
# covariance off by up to a factor 2). Q is not assumed: it is measured as the instrument floor by a three-cornered hat
# (correlative matcher, chapter 24's 3D point-to-plane ICP on the full scans, ground truth) on 100 steps (set A), and
# the NEES is taken on 100 other steps (set B, interleaved with A, both evenly spread over the held-out stretch).
# Answerability: with 100 steps the mean NEES has a standard error of about sqrt(6/100) = 0.25, small against the
# interval. Premise checked in the check: every hat variance of the ground truth is positive (else Q is undefined and
# the check fails). Residual risk, stated before the run: both matchers read the same scans, so a shared scan error is
# booked to Q, which lowers the NEES.
S6 = np.linspace(0, len(REL_H) - 1, N6).astype(int)
I6 = np.array(pmap(loop_icp3d, [(int(HF[k]), int(HF[k + 1])) for k in S6]))
e_c = step_err(REL_H[S6], GTREL_H[S6])
A6, B6 = np.arange(0, N6, 2), np.arange(1, N6, 2)
Qv = hat_var(GTREL_H[S6][A6], REL_H[S6][A6], I6[A6])           # the ground truth's per-step error variance
okB = ~np.isnan(COV_H[S6[B6], 0, 0])
nees6 = nees_mean(e_c[B6][okB], COV_H[S6[B6]][okB] + np.diag(np.maximum(Qv, 0))) if okB.any() else np.inf
R.check("C6r score-surface covariance is consistent against ground truth with its measured floor, held-out frames "
        "(registered after the decision of 2026-12-20)", bool((Qv > 0).all()) and 1.5 <= nees6 <= 6,
        f"floor sd {100 * np.sqrt(max(Qv[0], 0)):.2f} cm, {100 * np.sqrt(max(Qv[1], 0)):.2f} cm, "
        f"{1000 * np.degrees(np.sqrt(max(Qv[2], 0))):.1f} mdeg (set A); mean NEES {nees6:.2f} over {okB.sum()} steps (set B)")
R["c6r_q_x_cm"], R["c6r_q_y_cm"] = f"{100 * np.sqrt(max(Qv[0], 0)):.2f}", f"{100 * np.sqrt(max(Qv[1], 0)):.2f}"
R["c6r_q_th_mdeg"] = f"{1000 * np.degrees(np.sqrt(max(Qv[2], 0))):.0f}"
R["c6r_nees"], R["c6r_n"] = f"{nees6:.1f}", int(okB.sum())
R["c6r_nees_noq"] = f"{nees_mean(e_c[B6][okB], COV_H[S6[B6]][okB]):.1f}" if okB.any() else "nan"
sdh = np.sqrt(np.array([np.diag(c) for c in COV_H[S6[B6]][okB]]))
R["c6r_sd_x_cm"], R["c6r_sd_th_mdeg"] = f"{100 * np.median(sdh[:, 0]):.2f}", f"{1000 * np.degrees(np.median(sdh[:, 2])):.0f}"
R.add_diagnostic("c6r_cause")               # why its NEES differs by stretch: c6r_cause.py (post hoc, not a check)
print("C6r done", time.time() - t_start)

# C9r. Claim: the measured loop closures do as much for the graph as perfect loop edges at the same frames, corrupted
# only by the noise each edge claims. Bound (rule 6, Monte Carlo, not first order): the oracle graph takes every
# accepted loop edge from ground truth, adds a draw from that edge's own covariance (score surface plus lattice floor,
# as the graph uses it), and is solved with the same odometry edges and Huber kernel; NMC = 100 seeded draws give a
# distribution of ATE. The pose graph with the measured loop edges passes if its ATE RMSE is at most that
# distribution's 95th percentile (a 5 % false-failure rate if the edges are as good as they claim). No accepted loop,
# no answer: the check fails. Rule 8: before the real comparison, the unperturbed oracle must pass and the oracle with
# every loop edge turned by 5 deg must fail (asserted).
KEY_H = np.arange(0, len(HF), 10)
cand_h = []
for j in KEY_H:
    prev = KEY_H[KEY_H <= j - 300]
    if len(prev):
        d = np.hypot(*(ODO_H[prev, :2] - ODO_H[j, :2]).T)
        if d.min() < 15.0:
            cand_h.append((int(prev[np.argmin(d)]), int(j)))


def loop_one_h(a):
    i, j = a
    ref, Q = gd.thin(scan(HF[i]), 0.1), gd.thin(scan(HF[j]), 0.25)
    pose, cov, info = matcher(ref, Q, gd.between(ODO_H[i], ODO_H[j]), **LOOP)
    return pose, cov, info["score"] / len(Q), info["edge"]


lres_h = pmap(loop_one_h, cand_h) if cand_h else []
loops_h = [(i, j, p, c) for (i, j), (p, c, s, e) in zip(cand_h, lres_h) if s > -2.0 and not e and c is not None]
cov_use_h = np.where(np.isnan(COV_H), 0.0, COV_H) + floor
odo_edges_h = [(k, k + 1, REL_H[k], cov_use_h[k], False) for k in range(len(REL_H))]


def ate_h(est):
    G4 = gd.to_4x4(GT_H)
    return ev.ate(G4, ev.align(G4, gd.to_4x4(est), "yaw")[0])[1]


def oracle_draw(seed):
    rng = np.random.default_rng(seed)
    edges = [(i, j, gd.between(GT_H[i], GT_H[j]) + rng.multivariate_normal(np.zeros(3), c + floor), c + floor, True)
             for i, j, p, c in loops_h]
    return ate_h(gd.pose_graph(ODO_H, odo_edges_h + edges, huber=1.345))


R["c9r_loops_cand"], R["c9r_loops_acc"] = len(cand_h), len(loops_h)
R["c9r_odo_ate_m"] = f"{ate_h(ODO_H):.2f}"
if loops_h:
    lerr_h = np.array([step_err(p, gd.between(GT_H[i], GT_H[j])) for i, j, p, c in loops_h])
    R["c9r_loop_err_med_cm"] = f"{100 * np.median(tn(lerr_h)):.0f}"
    R["c9r_loop_err_max_cm"] = f"{100 * tn(lerr_h).max():.0f}"
    R["c9r_loop_frames"] = "; ".join(f"{HF[i]}-{HF[j]}" for i, j, p, c in loops_h[:12])
    mc = np.array(pmap(oracle_draw, list(range(NMC))))
    p95 = float(np.percentile(mc, 95))

    def graph_with(rel_of):
        return ate_h(gd.pose_graph(ODO_H, odo_edges_h + [(i, j, rel_of(i, j, p), c + floor, True)
                                                         for i, j, p, c in loops_h], huber=1.345))
    a_orc = graph_with(lambda i, j, p: gd.between(GT_H[i], GT_H[j]))
    a_bad = graph_with(lambda i, j, p: gd.between(GT_H[i], GT_H[j]) + np.array([0, 0, np.radians(5.0)]))
    assert a_orc <= p95, f"C9r self-test: the unperturbed oracle must pass ({a_orc:.2f} > {p95:.2f} m)"
    assert a_bad > p95, f"C9r self-test: loop edges turned by 5 deg must fail ({a_bad:.2f} <= {p95:.2f} m)"
    a_pg = graph_with(lambda i, j, p: p)
    R["c9r_mc_med_m"], R["c9r_p95_m"] = f"{np.median(mc):.2f}", f"{p95:.2f}"
    R["c9r_oracle_m"], R["c9r_bad_m"], R["c9r_pg_m"] = f"{a_orc:.2f}", f"{a_bad:.2f}", f"{a_pg:.2f}"
else:
    p95, a_pg = np.nan, np.nan
R.check("C9r pose-graph ATE within the oracle graph's Monte Carlo 95th percentile, held-out frames "
        "(registered after the decision of 2026-12-20)", bool(loops_h) and a_pg <= p95,
        f"{len(loops_h)} loops accepted of {len(cand_h)} candidates; ATE pose graph {a_pg:.2f} m, oracle draws p95 "
        f"{p95:.2f} m, odometry {ate_h(ODO_H):.2f} m")
print("C9r done", time.time() - t_start)

# ---------------- N1 ----------------
finite = all(np.isfinite(a).all() for a in (ODO, PG, REL, ODO_FIRST, ODO_H, REL_H)) and all(np.isfinite(g.l).all() for g in GRIDS.values())
R.check("N1 no NaN, no RuntimeWarning", finite, f"trajectories and grids finite: {finite}")

# ---------------- data for the interactive figure: score surfaces ----------------
def surface(i, half=2.0, nth=10, every=2):
    ref, Q = gd.thin(scan(i), 0.1), gd.thin(scan(i + 1), 0.25)
    pose, _, info = matcher(ref, Q, np.zeros(3), refine=False)
    dth = info["dth"]
    lo, hi = np.minimum(ref.min(0), Q.min(0)) - half - 2, np.maximum(ref.max(0), Q.max(0)) + half + 2
    tab = gd.Table(ref, RES, SIG, DMAX, np.r_[lo, hi])
    gt = gd.between(X2[i], X2[i + 1])
    w = int(round(half / RES))
    shifts = np.arange(-w, w + 1)
    centre = np.array([np.round(gt[0] / RES) * RES, np.round(gt[1] / RES) * RES, pose[2]])
    out = []
    for m in range(-nth, nth + 1):
        th = centre[2] + m * every * dth
        ij = tab.index(gd.transform((centre[0], centre[1], th), Q))
        S = gd._score(tab.L, ij[:, 0], ij[:, 1], shifts, shifts)
        bounds = {}
        for f in (2, 4, 8, 16):
            M = gd.bound_table(tab.L, f)
            st = shifts[::f]
            bounds[f] = np.round(gd._score(M, ij[:, 0], ij[:, 1], st, st), 1).tolist()
        out.append({"dth_deg": round(float(np.degrees(m * every * dth)), 3), "S": np.round(S, 1).tolist(), "B": bounds})
    return {"frame": int(i), "res": RES, "half": half, "x0": round(float(centre[0]), 2), "y0": round(float(centre[1]), 2),
            "gt": [round(float(gt[0] - centre[0]), 3), round(float(gt[1] - centre[1]), 3)], "n": len(Q), "slices": out}


SURF = pmap(surface, [1000, FW])
R.data("surface", SURF)
R["surf_good_frame"] = 1000
S0 = np.array(SURF[0]["slices"][len(SURF[0]["slices"]) // 2]["S"])
pk = np.unravel_index(np.argmax(S0), S0.shape)
R["surf_drop"] = f"{S0[pk] - max(S0[pk[0] + 1, pk[1]], S0[pk[0] - 1, pk[1]], S0[pk[0], pk[1] + 1], S0[pk[0], pk[1] - 1]):.0f}"
R["surf_n"] = SURF[0]["n"]

# ---------------- exercise: the book's numbers ----------------
ex_idx = np.arange(1000 - A0, 1040 - A0, 2)
gex = gd.Grid(*np.r_[GT[ex_idx, :2].min(0) - 82, GT[ex_idx, :2].max(0) + 82], 0.4)
for k in ex_idx:
    gex.integrate(GT[k], scan(frames[k]))
R["ex_occ"], R["ex_free"] = int((gex.l > 0).sum()), int((gex.l < 0).sum())
for i in (1000, 1300):
    ref, Q = gd.thin(scan(i), 0.1), gd.thin(scan(i + 1), 0.25)
    tab = gd.Table(ref, RES, SIG, DMAX, np.r_[np.minimum(ref.min(0), Q.min(0)) - 2, np.maximum(ref.max(0), Q.max(0)) + 2])
    p, s, _ = gd.correlate(tab, Q, np.zeros(3), 2.0, np.radians(2.0), np.radians(0.1))
    R[f"ex_{i}_x"], R[f"ex_{i}_y"], R[f"ex_{i}_th_deg"], R[f"ex_{i}_score"] = \
        f"{p[0]:.2f}", f"{p[1]:.2f}", f"{np.degrees(p[2]):.2f}", f"{s:.1f}"

# ---------------- figures ----------------
# rings
f, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
s0 = rs[len(rs) // 2]
k = np.arange(64)
ax[0].plot(k, s0["el"], "o", ms=3, color=C[0])
ax[0].axhspan(*BAND, color=C[1], alpha=0.2, lw=0)
ax[0].text(12, BAND[1] + 0.5, "rings used: elevation within ±0.75°", fontsize=8, color=REF)
ax[0].set_xlabel("ring (storage order)")
ax[0].set_ylabel("elevation of far returns (deg)")
ax[0].set_xlim(-1, 40)
ax[0].set_ylim(-10, 4)
X = raw(int(sample[len(sample) // 2]))[:, :3]
P2 = scan(int(sample[len(sample) // 2]))
sel = np.abs(X[:, :2]).max(1) < 40
ax[1].scatter(X[sel, 0], X[sel, 1], s=0.2, color="#bdbdbd", label="all 64 rings")
sel2 = np.abs(P2).max(1) < 40
ax[1].scatter(P2[sel2, 0], P2[sel2, 1], s=0.6, color=C[0], label="2D scan")
ax[1].plot(0, 0, marker=(3, 0, -90), ms=10, color=REF)
ax[1].set_aspect("equal")
ax[1].set_xlabel("x forward (m)")
ax[1].set_ylabel("y left (m)")
ax[1].set_title(f"scan {int(sample[len(sample) // 2])}, top view", fontsize=9)
ax[1].legend(loc="upper right", markerscale=12, fontsize=8)
R.fig(f, "rings")

# trajectories and loop closures
f, ax = plt.subplots(figsize=(7.5, 6))
ax.plot(GT[:, 0], GT[:, 1], color=REF, lw=1.2, label="ground truth (projected)")
ax.plot(ODO[:, 0], ODO[:, 1], color=C[1], ls="--", label="scan-matching odometry")
ax.plot(PG[:, 0], PG[:, 1], color=C[0], ls="-", lw=1.0, label="pose graph with loop closures")
for i, j, p, c in loops:
    ax.plot([PG[i, 0], PG[j, 0]], [PG[i, 1], PG[j, 1]], color=C[2], lw=2)
ax.plot(*GT[0, :2], "o", color=REF)
ax.annotate("start (frame 100)", GT[0, :2], xytext=(10, -12), textcoords="offset points", fontsize=8)
ax.annotate(f"worst match, frame {FW}", GT[kw, :2], xytext=(12, 8), textcoords="offset points", fontsize=8,
            arrowprops=dict(arrowstyle="-", color=REF, lw=0.6))
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.legend(fontsize=8, loc="best")
R.fig(f, "trajectories")

# heading drift of the two thinning rules
f, ax = plt.subplots(figsize=(7, 3))
ax.plot(frames[:n_f], np.degrees(gd.wrap(ODO_FIRST[:, 2] - GT[:n_f, 2])), color=C[1], ls="--", label="first point of each cell")
ax.plot(frames, np.degrees(gd.wrap(ODO[:, 2] - GT[:, 2])), color=C[0], label="centroid of each cell")
ax.axhline(0, color=REF, lw=0.6)
ax.set_xlabel("frame")
ax.set_ylabel("heading error (deg)")
ax.legend(fontsize=8)
R.fig(f, "thinning")


def show(a, g, title, xl=None, yl=None):
    p = gd.prob(g.l)
    img = np.where(g.l == 0, 0.5, p)
    a.imshow(1 - img.T, origin="lower", cmap="gray", vmin=0, vmax=1, interpolation="nearest",
             extent=[g.origin[0], g.origin[0] + g.l.shape[0] * g.res, g.origin[1], g.origin[1] + g.l.shape[1] * g.res])
    a.set_title(title, fontsize=9)
    a.grid(False)
    if xl is not None:
        a.set_xlim(*xl)
        a.set_ylim(*yl)


# grids at the revisit
rv = np.arange(1560 - A0, 1643 - A0)
cx, cy = GT[rv, 0].mean(), GT[rv, 1].mean()
xl, yl = (cx - 60, cx + 60), (cy - 60, cy + 60)
f, ax = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
for a, (k, t) in zip(ax, [("gt", "ground-truth poses"), ("odo", f"odometry (IoU {R.values['odo_iou']})"),
                          ("pg", f"pose graph (IoU {R.values['pg_iou']})")]):
    show(a, GRIDS[k], t, xl, yl)
    a.set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
R.fig(f, "grids-revisit")

# whole grid from the pose graph
f, ax = plt.subplots(figsize=(8, 6.5))
show(ax, GRIDS["pg"], "pose-graph grid, 0.2 m cells", (GT[:, 0].min() - 40, GT[:, 0].max() + 40),
     (GT[:, 1].min() - 40, GT[:, 1].max() + 40))
ax.plot(PG[:, 0], PG[:, 1], color=C[0], lw=0.8)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
R.fig(f, "grid-full")

# smear: the whole stretch, and two pieces of wall enlarged until single cells show
bx, by = GT[kw, 0], GT[kw, 1]
f, ax = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
show(ax[0], loc["gt"], "ground-truth grid", (bx - 40, bx + 40), (by - 40, by + 40))
for x, y, name in ((92, 163, "A"), (103, 109, "B")):
    ax[0].add_patch(plt.Rectangle((x, y), 12, 12, fill=False, ec=REF, lw=1.5))
    ax[0].annotate(name, (x + 12.5, y + 9), fontsize=11, fontweight="bold", color=REF)
for a, x, y, name in ((ax[1], 92, 163, "A: seen mostly before the bad step"), (ax[2], 103, 109, "B: seen mostly after it")):
    for k, c, mk, ms, lab in (("gt", "#a8a8a8", "s", 4.4, "ground truth"), ("bad", C[1], "s", 3.4, f"odometry with the match at {FW}"),
                              ("fixed", C[0], "o", 1.9, "the same, that one step from ground truth")):
        a.plot(*loc[k].occupied_xy().T, mk, color=c, ms=ms, mfc="none" if k == "bad" else c, mew=0.9 if k == "bad" else 0, label=lab)
    a.set(xlim=(x, x + 12), ylim=(y, y + 12), aspect="equal", title=name)
for a, c, ls, P in ((ax[0], REF, "-", PGt), (ax[0], C[1], "--", PO), (ax[0], C[0], ":", PF)):
    a.plot(*P[win, :2].T, color=c, ls=ls, lw=1.4)
ax[0].plot(bx, by, "*", color=REF, ms=10)
for a in ax:
    a.set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
f.legend(*ax[2].get_legend_handles_labels(), loc="outside lower center", ncol=3, markerscale=2)
R.fig(f, "smear")

# score along the stretch
f, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
ax[0].plot(frames[:-1], SCORE, color=C[0], lw=0.8)
ax[0].plot(FBAD, SCORE[kbad], "o", mfc="none", color=C[1], ms=9)
ax[0].set_ylabel("mean log-likelihood\nper point")
ax[1].plot(frames[:-1], 100 * terr, color=C[0], lw=0.8)
ax[1].plot(FBAD, 100 * terr[kbad], "o", mfc="none", color=C[1], ms=9)
ax[1].plot(FW, 100 * terr[kw], "s", mfc="none", color=C[2], ms=9)
ax[1].annotate(f"lowest score, frame {FBAD}", (FBAD, 100 * terr[kbad]), xytext=(-8, 0), textcoords="offset points",
               fontsize=8, ha="right")
ax[1].annotate(f"largest error, frame {FW}", (FW, 100 * terr[kw]), xytext=(8, 0), textcoords="offset points", fontsize=8)
ax[1].set_ylabel("error against\nground truth (cm)")
ax[1].set_xlabel("frame")
R.fig(f, "score-along")

# static score surface (PDF fallback)
f, ax = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
for a, (sv, lab) in zip(ax[:2], [(SURF[0], f"good pair, frame {SURF[0]['frame']}"), (SURF[1], f"worst match, frame {FW}")]):
    S = np.array(sv["slices"][len(sv["slices"]) // 2]["S"])
    h = sv["half"]
    im = a.imshow(np.maximum(S - S.max(), -400).T, origin="lower", extent=[-h, h, -h, h], cmap="viridis", vmin=-400, vmax=0)
    a.plot(*sv["gt"], "+", color="white", ms=12, mew=2)
    a.set_title(lab, fontsize=9)
    a.set_xlabel("x offset (m)")
    a.grid(False)
ax[0].set_ylabel("y offset (m)")
f.colorbar(im, ax=ax, fraction=0.03, label="score - best")
sv = SURF[0]
mid = sv["slices"][len(sv["slices"]) // 2]
Bf = np.array(mid["B"]["8"] if "8" in mid["B"] else mid["B"][8])
Bf = np.repeat(np.repeat(Bf, 8, 0), 8, 1)[:len(mid["S"]), :len(mid["S"])]          # one value per cell of its block
im2 = ax[2].imshow((Bf - np.array(mid["S"]).max()).T, origin="lower", extent=[-sv["half"], sv["half"], -sv["half"], sv["half"]],
                   cmap="viridis", vmin=-400, vmax=0)       # bounds at or above the best score: opened
ax[2].set_title("good pair: bound of 8 x 8 blocks", fontsize=9)
ax[2].plot(*sv["gt"], "+", color="white", ms=12, mew=2)
ax[2].set_xlabel("x offset (m)")
ax[2].grid(False)
R.fig(f, "surface")

# ---------------- video: odometry and pose-graph grids built scan by scan ----------------
from matplotlib.animation import FFMpegWriter
vidx = gidx[::2]
fig, axv = plt.subplots(1, 2, figsize=(10, 5))
writer = FFMpegWriter(fps=8, metadata={"title": "2D occupancy grids of KITTI 00, odometry and pose graph"})
xlv = (GT[:, 0].min() - 30, GT[:, 0].max() + 30)
ylv = (GT[:, 1].min() - 30, GT[:, 1].max() + 30)
gv = {k: gd.Grid(*box, GRES) for k in ("odo", "pg")}
with writer.saving(fig, str(R.out("media") / "grid-building.mp4"), dpi=70):
    for n, k in enumerate(vidx):
        for name, poses in (("odo", ODO), ("pg", PG)):
            gv[name].integrate(poses[k], scan(frames[k]))
        if n % 2 == 0 or n == len(vidx) - 1:
            for a, name, t in ((axv[0], "odo", "odometry"), (axv[1], "pg", "pose graph")):
                a.clear()
                show(a, gv[name], f"{t}, frame {frames[k]}", xlv, ylv)
                a.plot(*(ODO if name == "odo" else PG)[k, :2], "o", color=C[1], ms=4)
                a.set_xticks([]); a.set_yticks([])
            writer.grab_frame()
    for _ in range(12):
        writer.grab_frame()
plt.close(fig)
R["video_mb"] = f"{(HERE / 'media' / 'grid-building.mp4').stat().st_size / 1e6:.1f}"
R["runtime_s"] = f"{time.time() - t_start:.0f}"
R.write()
