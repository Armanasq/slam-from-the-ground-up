"""Chapter 24 lab: registering KITTI 00 Velodyne scans, and measuring where registration stops working.

Criteria, written before the first run (2026-12-17). Clouds: scans cropped at 2.5 m, target voxel 0.5 m, source
voxel 1.0 m, normals and covariances from 20 neighbours, max correspondence distance 2.0 m, NDT cell 2.0 m.
A pair "converged" when its error against ground truth is below 0.5 m and 2 deg.
  R1 scan 0 moved by a known transform (1.0, -0.5, 0.1) m, yaw 3 deg, roll 1 deg, with exact correspondences:
     point-to-point, point-to-plane and GICP recover it within 1e-6 m and 1e-6 rad; NDT within 0.02 m and 0.1 deg
  R2 Barfoot Example 9.1 (pdf p. 411): the closed form (Umeyama, chapter 02) returns C = diag(-1, -1, 1) and J = 4
     to 1e-12, the printed answer
  R3 KITTI 00, gap 1, identity start: point-to-plane median error against ground truth < 0.10 m and < 0.2 deg
  R4 Open3D 0.19 registration_icp / registration_generalized_icp on the same clouds, same start, same max distance:
     over pairs where both converged, median difference < 0.01 m and < 0.05 deg, separately for point-to-point,
     point-to-plane and GICP
  R5 synthetic corridor (walls y = +-2 m, floor and ceiling, 80 m long, two independent samplings): from a start
     1.0 m off along the axis and 0.3 m across, point-to-plane ICP leaves more than 0.5 m of the axial error and
     less than 0.02 m across (hand answer: no normal has an axial component, so nothing pulls along the axis)
  R6 at the KITTI 00 pair with the smallest translation information, Gaussian noise sigma = 0.05 m on the source
     points, 30 runs: the spread of the estimate along the weakest direction is within [0.67, 1.5] times the
     Gauss-Newton prediction sigma / sqrt(lambda_min) of eq-crlb
  R7 skew detector power: adding one sweep of constant-velocity skew to both scans (alpha = -1) moves the
     residual-minimising alpha of the seam-180 family by +1 +- 0.3
Registered after the decision of 2026-12-20 (R6 retired; derivation at the code):
  R6r with the associations held fixed at the converged pose, 300 noise draws (sigma = 0.05 m, seeds 20261220 + k)
      on the held-out pairs (2005, 2006), (3005, 3006), (4005, 4006): spread along the weakest direction within
      1 +- 3 / sqrt(2 * 299) of sigma / sqrt(lambda_min)
Measurements without a pass/fail bound: success rates against gap, the basin of convergence, lambda_min/N along
KITTI 00 (pre-declared: "clearly degenerate" means lambda_min/N < 0.01), the slide test, and the de-skew decision
(pre-declared: "not compensated" if the best family has |alpha*| >= 0.5 and its residual is at least 5 % below the
residual at alpha = 0; "compensated" if |alpha*| < 0.25 in both families).
Smoke: 3 start frames instead of 12, every 100th frame for the degeneracy scan instead of every 10th, 3 skew pairs
instead of 10; the basin, the Monte Carlo and the corridor are run in full.
Run: python chapters/24-registration/validate.py [--smoke]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose
from slamfoundry import registration as rg
from slamfoundry.eval import umeyama

R = Results(__file__)
HERE = Path(__file__).resolve().parent
TC = datasets.kitti_poses("00")
TIMES = datasets.kitti_times("00")
TR = datasets.kitti_calib("00")["T_cam0_velo"]
MAXD, CELL, CONV = 2.0, 2.0, (0.5, np.radians(2.0))
NAMES = {"point_to_point": "point-to-point", "point_to_plane": "point-to-plane", "gicp": "GICP", "ndt": "NDT"}
o3r = o3d.pipelines.registration


def raw(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    return X[np.linalg.norm(X, axis=1) > 2.5]


def clouds(i, j, Xi=None, Xj=None):
    """Target = scan i (0.5 m voxels), source = scan j (1.0 m voxels), plus the NDT map of the target."""
    tgt = rg.Cloud(rg.voxel_downsample(raw(i) if Xi is None else Xi, 0.5))
    src = rg.Cloud(rg.voxel_downsample(raw(j) if Xj is None else Xj, 1.0))
    return tgt, src, rg.NDTMap(tgt.P, CELL)


def run(method, src, tgt, ndt, T0):
    return rg.register(src, ndt if method == "ndt" else tgt, T0, method, max_dist=MAXD)[0]


def deg(x):
    return np.degrees(x)


# ---- R1: a known transform of a real scan ----
P0 = rg.voxel_downsample(raw(0), 1.0)
T_known = pose.make_T(pose.euler_zyx_to_R(np.radians(3), 0, np.radians(1)), [1.0, -0.5, 0.1])
tgt1, src1 = rg.Cloud(pose.transform(T_known, P0)), rg.Cloud(P0)
r1 = {}
for m in rg.METHODS:
    T = rg.register(src1, rg.NDTMap(tgt1.P, CELL) if m == "ndt" else tgt1, None, m, MAXD, max_iter=200, tol=1e-10)[0]
    r1[m] = rg.pose_error(T, T_known)
ok1 = all(r1[m][0] < 1e-6 and r1[m][1] < 1e-6 for m in rg.METHODS[:3]) and r1["ndt"][0] < 0.02 and r1["ndt"][1] < np.radians(0.1)
R.check("R1 known transform recovered", ok1, ", ".join(f"{m} {r1[m][0]:.1e} m {r1[m][1]:.1e} rad" for m in rg.METHODS))
R["r1_ndt_cm"], R["r1_ndt_deg"] = f"{100 * r1['ndt'][0]:.2f}", f"{deg(r1['ndt'][1]):.3f}"
R["r1_points"] = len(P0)

# ---- R2: Barfoot's Example 9.1 ----
e = np.eye(3)
pb = np.array([3 * e[0], 2 * e[1], e[2], -3 * e[0], -2 * e[1], -e[2]])
_, Cb, _ = umeyama(pb, -pb, with_scale=False)
Jb = 0.5 * ((-pb - pb @ Cb.T) ** 2).sum()
U, _, Vt = np.linalg.svd((-pb).T @ pb)
Rg = U @ Vt
Rg = -Rg if np.linalg.det(Rg) < 0 else Rg                     # Gao's rule, pdf p. 185
Jg = 0.5 * ((-pb - pb @ Rg.T) ** 2).sum()
R.check("R2 Barfoot Example 9.1", np.abs(Cb - np.diag([-1, -1, 1])).max() < 1e-12 and abs(Jb - 4) < 1e-12,
        f"C diag {np.diag(Cb).round(12)}, J = {Jb:.12f}; Gao's -R rule: J = {Jg:.3f}")
R["r2_J"], R["r2_J_gao"] = f"{Jb:.0f}", f"{Jg:.0f}"

# ---- pairs at growing gaps: ours and Open3D ----
GAPS = (1, 2, 5, 10)
starts = np.linspace(0, len(TC) - 11, 3 if SMOKE else 12).astype(int)
crit = o3r.ICPConvergenceCriteria(relative_fitness=1e-10, relative_rmse=1e-10, max_iteration=60)


def o3d_cloud(P, normals=False):
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    if normals:
        c.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    return c


rows = []      # (start, gap, method, t_err, r_err, o3d t diff, o3d r diff, o3d converged)
for i in starts:
    for g in GAPS:
        tgt, src, ndt = clouds(i, i + g)
        Tg = rg.kitti_velo_relative(TC, TR, i, i + g)
        ot, os_ = o3d_cloud(tgt.P, True), o3d_cloud(src.P)
        o3 = {"point_to_point": o3r.registration_icp(os_, ot, MAXD, np.eye(4), o3r.TransformationEstimationPointToPoint(), crit),
              "point_to_plane": o3r.registration_icp(os_, ot, MAXD, np.eye(4), o3r.TransformationEstimationPointToPlane(), crit),
              "gicp": o3r.registration_generalized_icp(os_, o3d_cloud(tgt.P), MAXD, np.eye(4),
                                                       o3r.TransformationEstimationForGeneralizedICP(1e-3), crit)}
        for m in rg.METHODS:
            T = run(m, src, tgt, ndt, np.eye(4))
            te, re = rg.pose_error(T, Tg)
            if m in o3:
                To = np.asarray(o3[m].transformation)
                dt, dr = rg.pose_error(To, T)
                oc = all(a < b for a, b in zip(rg.pose_error(To, Tg), CONV))
            else:
                dt = dr = np.nan; oc = False
            rows.append((i, g, m, te, re, dt, dr, oc))
        if i == 0 and g in (1, 2):
            te, re = rg.pose_error(run("point_to_plane", src, tgt, ndt, np.eye(4)), Tg)
            R[f"ex_g{g}_terr_m"], R[f"ex_g{g}_rerr_deg"] = f"{te:.4f}", f"{deg(re):.4f}"
pairs = np.array([(r[0], r[1], rg.METHODS.index(r[2]), *r[3:7], r[7]) for r in rows], float)
conv = (pairs[:, 3] < CONV[0]) & (pairs[:, 4] < CONV[1])
sel = (pairs[:, 1] == 1) & (pairs[:, 2] == 1)
med_t, med_r = np.median(pairs[sel, 3]), deg(np.median(pairs[sel, 4]))
R.check("R3 point-to-plane, gap 1", med_t < 0.10 and med_r < 0.2, f"median {med_t:.3f} m, {med_r:.3f} deg over {sel.sum()} pairs")
R["g1_p2pl_med_cm"], R["g1_p2pl_med_deg"], R["n_starts"] = f"{100 * med_t:.1f}", f"{med_r:.3f}", len(starts)
for k, m in enumerate(rg.METHODS):
    for g in GAPS:
        s = (pairs[:, 1] == g) & (pairs[:, 2] == k)
        R[f"succ_{m}_g{g}"] = f"{100 * conv[s].mean():.0f}"
        R[f"med_{m}_g{g}_cm"] = f"{100 * np.median(pairs[s & conv, 3]):.1f}" if (s & conv).any() else "none"
    if m == "ndt":
        continue
    both = (pairs[:, 2] == k) & conv & (pairs[:, 7] > 0)
    mt, mr = np.median(pairs[both, 5]), deg(np.median(pairs[both, 6]))
    R.check(f"R4 Open3D agrees, {NAMES[m]}", both.sum() > 0 and mt < 0.01 and mr < 0.05,
            f"median {1000 * mt:.2f} mm, {mr:.4f} deg; max {1000 * pairs[both, 5].max():.2f} mm over {both.sum()} pairs")
    R[f"o3d_{m}_med_mm"], R[f"o3d_{m}_max_mm"], R[f"o3d_{m}_n"] = f"{1000 * mt:.2f}", f"{1000 * pairs[both, 5].max():.1f}", int(both.sum())
    R[f"o3d_{m}_med_deg"] = f"{mr:.4f}"
R["gap_m"] = ", ".join(f"{np.median([np.linalg.norm(rg.kitti_velo_relative(TC, TR, i, i + g)[:3, 3]) for i in starts]):.1f}" for g in GAPS)

# ---- basin of convergence on one pair ----
BF = 1000
btgt, bsrc, bndt = clouds(BF, BF + 1)
BT = rg.kitti_velo_relative(TC, TR, BF, BF + 1)
DTS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
YAWS = [0, 5, 10, 20, 30, 45, 60, 90]
NREP = 4
rng = np.random.default_rng(24)
draws = [(dt, yw, rng.uniform(0, 2 * np.pi), int(rng.choice([-1, 1]))) for dt in DTS for yw in YAWS for _ in range(NREP)]
starts_b = [(m, *d) for d in draws for m in rg.METHODS]      # every method gets the same starts


def basin_one(a):
    m, dt, yw, th, sg = a
    T0 = pose.make_T(pose.euler_zyx_to_R(sg * np.radians(yw), 0, 0), [dt * np.cos(th), dt * np.sin(th), 0]) @ BT
    T, info = rg.register(bsrc, bndt if m == "ndt" else btgt, T0, m, max_dist=MAXD)
    return (*rg.pose_error(T, BT), info["iterations"])


with Pool(8) as pool:
    bres = pool.map(basin_one, starts_b)
R.data("basin", [{"m": NAMES[a[0]], "dt": a[1], "yaw": a[2], "te": round(b[0], 4), "re": round(deg(b[1]), 4), "it": b[2]}
                 for a, b in zip(starts_b, bres)])
bres = np.array(bres)
bm = np.array([rg.METHODS.index(a[0]) for a in starts_b])
bdt, byw = np.array([a[1] for a in starts_b]), np.array([a[2] for a in starts_b])
bok = (bres[:, 0] < 0.2) & (bres[:, 1] < np.radians(1.0))
for k, m in enumerate(rg.METHODS):
    z = bok[(bm == k) & (byw == 0)].reshape(len(DTS), NREP).mean(1)
    R[f"basin_{m}_tmax_m"] = f"{max([d for d, s in zip(DTS, z) if s == 1.0], default=0):.1f}"
    z = bok[(bm == k) & (bdt == 0)].reshape(len(YAWS), NREP).mean(1)
    R[f"basin_{m}_ymax_deg"] = f"{max([y for y, s in zip(YAWS, z) if s == 1.0], default=0)}"
    R[f"basin_{m}_rate_pct"] = f"{100 * bok[bm == k].mean():.0f}"
R["basin_runs"], R["basin_frame"], R["basin_rep"] = len(starts_b), BF, NREP
R["basin_fail_at_cap_pct"] = f"{100 * (bres[~bok, 2] >= 60).mean():.0f}"     # failures that ran out of iterations
# added after the screenshot review: where the successful point-to-plane runs end in rotation (a measurement, not a check)
ok_re = deg(bres[bok & (bm == rg.METHODS.index("point_to_plane")), 1])
R["basin_p2pl_re_med_deg"], R["basin_p2pl_re_span_deg"] = f"{np.median(ok_re):.2f}", f"{ok_re.max() - ok_re.min():.2f}"

# ---- R5: the synthetic corridor ----
cr = np.random.default_rng(5)


def corridor(n):
    q = cr.uniform([-40, -2, 0], [40, 2, 3], size=(n, 3))
    k = cr.integers(0, 4, n)
    q[k == 0, 1], q[k == 1, 1], q[k == 2, 2], q[k == 3, 2] = -2, 2, 0, 3
    return q + cr.normal(scale=0.01, size=q.shape)


ctgt, csrc = rg.Cloud(corridor(20000)), rg.Cloud(corridor(8000))
Hc, nc = rg.point_to_plane_hessian(csrc, ctgt, np.eye(4))
lc, Vc = rg.translation_information(Hc)
Tc = rg.register(csrc, ctgt, pose.make_T(np.eye(3), [1.0, 0.3, 0.0]), "point_to_plane", MAXD)[0]
R.check("R5 corridor: ICP slides along the axis", abs(Tc[0, 3]) > 0.5 and abs(Tc[1, 3]) < 0.02,
        f"axial error {Tc[0, 3]:+.3f} m, across {Tc[1, 3]:+.4f} m; lambda_min/N {lc[0] / nc:.2e} along ({Vc[0, 0]:+.3f}, {Vc[1, 0]:+.3f}, {Vc[2, 0]:+.3f})")
R["cor_axial_m"], R["cor_across_mm"], R["cor_lam"] = f"{Tc[0, 3]:.2f}", f"{1000 * abs(Tc[1, 3]):.1f}", f"{lc[0] / nc:.1e}"

# ---- degeneracy along KITTI 00 ----
frames = np.arange(0, len(TC) - 1, 100 if SMOKE else 10)


def degen_one(i):
    tgt, src, _ = clouds(i, i + 1)
    H, n = rg.point_to_plane_hessian(src, tgt, rg.kitti_velo_relative(TC, TR, i, i + 1), MAXD)
    lam, V = rg.translation_information(H)
    return lam[0] / n, lam[2] / n, V[:, 0], n


with Pool(8) as pool:
    dres = pool.map(degen_one, frames)
lmin = np.array([d[0] for d in dres])
lmax = np.array([d[1] for d in dres])
kmin, kbest = int(np.argmin(lmin)), int(np.argmax(lmin))
fmin, fbest = int(frames[kmin]), int(frames[kbest])
umin = dres[kmin][2]
R["deg_frames"], R["deg_fmin"], R["deg_fbest"] = len(frames), fmin, fbest
R["deg_lmin"], R["deg_lbest"], R["deg_lmed"] = f"{lmin[kmin]:.3f}", f"{lmin[kbest]:.3f}", f"{np.median(lmin):.3f}"
R["deg_below_001"] = int((lmin < 0.01).sum())
R["deg_umin"] = ", ".join(f"{x:+.2f}" for x in umin * np.sign(umin[np.argmax(np.abs(umin))]))
R["deg_lmax_med"] = f"{np.median(lmax):.2f}"
print(f"degeneracy: min lambda/N {lmin[kmin]:.4f} at frame {fmin}, max {lmin[kbest]:.4f} at {fbest}, below 0.01: {(lmin < 0.01).sum()}")

# slide test: start 1 m off along the weakest direction, at the weakest and the best-conditioned frame
slide = {}
for name, f in [("weak", fmin), ("best", fbest)]:
    tgt, src, ndt = clouds(f, f + 1)
    Tg = rg.kitti_velo_relative(TC, TR, f, f + 1)
    _, Vf = rg.translation_information(rg.point_to_plane_hessian(src, tgt, Tg, MAXD)[0])
    u = Vf[:, 0]
    for m in rg.METHODS:
        T = run(m, src, tgt, ndt, pose.make_T(np.eye(3), u) @ Tg)
        slide[name, m] = float((T[:3, 3] - Tg[:3, 3]) @ u)
    R[f"slide_{name}_p2pl_m"] = f"{slide[name, 'point_to_plane']:.2f}"
print("slide test (remaining error along u, from 1 m):", {k: round(v, 3) for k, v in slide.items()})
for m in rg.METHODS:
    R[f"slide_weak_{m}_m"] = f"{slide['weak', m]:.2f}"

# ---- R6: Monte Carlo against the Gauss-Newton prediction, at the weakest frame ----
tgt, src, _ = clouds(fmin, fmin + 1)
Tg = rg.kitti_velo_relative(TC, TR, fmin, fmin + 1)
T_hat = run("point_to_plane", src, tgt, None, Tg)
Hh, _ = rg.point_to_plane_hessian(src, tgt, T_hat, MAXD)
lh, Vh = rg.translation_information(Hh)
SIG = 0.05
mr = np.random.default_rng(6)
est = np.array([run("point_to_plane", rg.Cloud(src.P + mr.normal(scale=SIG, size=src.P.shape)), tgt, None, T_hat)[:3, 3]
                for _ in range(30)])
spread = np.std(est @ Vh[:, 0], ddof=1)
pred = SIG / np.sqrt(lh[0])
R.check("R6 spread along the weakest direction matches sigma/sqrt(lambda_min)", 0.67 <= spread / pred <= 1.5,
        f"measured {1000 * spread:.2f} mm, predicted {1000 * pred:.2f} mm, ratio {spread / pred:.2f}")
R["crlb_meas_mm"], R["crlb_pred_mm"], R["crlb_ratio"] = f"{1000 * spread:.2f}", f"{1000 * pred:.2f}", f"{spread / pred:.2f}"
R["crlb_strong_mm"] = f"{1000 * SIG / np.sqrt(lh[2]):.2f}"

# ---- post hoc, written on 2026-12-17 after R1 and R6 failed in the smoke run (see ledger.md) ----
# Not pre-registered. They record what the failure tests found, and stay labelled "post hoc".
ndt1 = rg.NDTMap(tgt1.P, CELL)
T_ndt1 = rg.register(src1, ndt1, None, "ndt", MAXD, max_iter=200, tol=1e-10)[0]
s_res, s_true = rg.ndt_score(pose.transform(T_ndt1, P0), ndt1), rg.ndt_score(pose.transform(T_known, P0), ndt1)
R.check("P1 (post hoc) the NDT score is lower at the NDT result than at the true pose", s_res < s_true,
        f"score {s_res:.3f} at the result, {s_true:.3f} at the truth")
R["p1_score_res"], R["p1_score_true"] = f"{s_res:.2f}", f"{s_true:.2f}"
# effective residual noise: change of the point-to-plane residual, re-associated, when sigma is added to the points
Pq = pose.transform(T_hat, src.P)
i0, j0 = rg.associate(Pq, tgt.tree, MAXD)
r0 = np.full(len(Pq), np.nan)
r0[i0] = np.einsum("ij,ij->i", tgt.N[j0], Pq[i0] - tgt.P[j0])
dres = []
for _ in range(10):
    Pn = Pq + mr.normal(scale=SIG, size=Pq.shape)
    i1, j1 = rg.associate(Pn, tgt.tree, MAXD)
    r1 = np.full(len(Pq), np.nan)
    r1[i1] = np.einsum("ij,ij->i", tgt.N[j1], Pn[i1] - tgt.P[j1])
    dres.append(r1 - r0)
sig_eff = np.nanstd(np.concatenate(dres))
pred_eff = sig_eff / np.sqrt(lh[0])
R.check("P6 (post hoc) spread matches sigma_eff/sqrt(lambda_min), sigma_eff measured from re-associated residuals",
        0.67 <= spread / pred_eff <= 1.5, f"sigma_eff {1000 * sig_eff:.1f} mm, predicted {1000 * pred_eff:.2f} mm, ratio {spread / pred_eff:.2f}")
R["p6_sig_eff_mm"], R["p6_ratio"] = f"{1000 * sig_eff:.0f}", f"{spread / pred_eff:.2f}"
# the same Monte Carlo with the associations at T_hat held fixed: Gauss-Newton alone, no re-association
fixed = []
for _ in range(30):
    Pn, T = src.P + mr.normal(scale=SIG, size=src.P.shape), T_hat.copy()
    for _ in range(50):
        Q = pose.transform(T, Pn)
        xi, _ = rg.point_to_plane_step(Q[i0], tgt.P[j0], tgt.N[j0])
        T = rg.apply_update(xi, T)
        if np.linalg.norm(xi) < 1e-9:
            break
    fixed.append(T[:3, 3])
spread_fix = np.std(np.array(fixed) @ Vh[:, 0], ddof=1)
R.check("P6b (post hoc) with associations held fixed, the spread matches sigma/sqrt(lambda_min)",
        0.67 <= spread_fix / pred <= 1.5, f"measured {1000 * spread_fix:.2f} mm, predicted {1000 * pred:.2f} mm, ratio {spread_fix / pred:.2f}")
R["p6b_ratio"], R["p6b_mm"] = f"{spread_fix / pred:.2f}", f"{1000 * spread_fix:.2f}"

# ---- R6r (registered after the decision of 2026-12-20) ----
# R6 was retired: its prediction sigma / sqrt(lambda_min) (eq-crlb) is the spread of the Gauss-Newton estimate with the
# associations held fixed, and full ICP re-associates (ledger.md). Claim: with the associations fixed at the converged
# pose, the Monte Carlo spread along the weakest translation direction equals sigma / sqrt(lambda_min).
# Derivation of the bound: with fixed associations the point-to-plane residual is linear in the translation and, at
# sigma = 0.05 m and rotations of order 1e-4 rad, linear in the rotation to second order, so the only error left is
# sampling. The standard deviation of NR = 300 normal draws has a relative standard error 1 / sqrt(2 (NR - 1)); the
# ratio must lie within 1 +- 3 of those (+-0.12), at each pair. Held-out data, declared before the run: the pairs
# (2005, 2006), (3005, 3006), (4005, 4006) of KITTI 00, never used by R6 or P6b (whose pair comes from the every-10th
# degeneracy scan), and seeds 20261220 + k. The estimate is the translation of T T_hat^-1, the left increment the
# Gauss-Newton step parameterises. Rule 8: the spread statistic must pass on NR draws from N(0, pred^2) and must fail
# when the Monte Carlo noise is 2 sigma against the prediction at sigma (asserted on the first pair).
NR = 300
TOL6 = 3 / np.sqrt(2 * (NR - 1))
_r = np.random.default_rng(20261220)
assert abs(np.std(_r.normal(0, 1.0, NR), ddof=1) - 1) <= TOL6, "R6r self-test: draws at the predicted spread must pass"


def fixed_mc(f, sig, seed):
    tgt_f, src_f, _ = clouds(f, f + 1)
    T_f = run("point_to_plane", src_f, tgt_f, None, rg.kitti_velo_relative(TC, TR, f, f + 1))
    lf, Vf = rg.translation_information(rg.point_to_plane_hessian(src_f, tgt_f, T_f, MAXD)[0])
    ia, ja = rg.associate(pose.transform(T_f, src_f.P), tgt_f.tree, MAXD)
    g, out = np.random.default_rng(seed), []
    for _ in range(NR):
        Pn, T = src_f.P + g.normal(scale=sig, size=src_f.P.shape), T_f.copy()
        for _ in range(50):
            xi, _ = rg.point_to_plane_step(pose.transform(T, Pn)[ia], tgt_f.P[ja], tgt_f.N[ja])
            T = rg.apply_update(xi, T)
            if np.linalg.norm(xi) < 1e-10:
                break
        out.append((T @ np.linalg.inv(T_f))[:3, 3])
    return np.std(np.array(out) @ Vf[:, 0], ddof=1), SIG / np.sqrt(lf[0]), lf[0] / len(ia)


R6R_PAIRS = (2005, 3005, 4005)
with Pool(4) as pool:
    r6r = pool.starmap(fixed_mc, [(f, SIG, 20261220 + k) for k, f in enumerate(R6R_PAIRS)] + [(R6R_PAIRS[0], 2 * SIG, 20261229)])
bad_ratio = r6r[-1][0] / r6r[-1][1]
assert abs(bad_ratio - 1) > TOL6, f"R6r self-test: 2 sigma noise against the sigma prediction must fail (ratio {bad_ratio:.2f})"
rat6 = [m / p_ for m, p_, _ in r6r[:-1]]
R.check("R6r with associations fixed, the spread along the weakest direction matches sigma/sqrt(lambda_min), held-out "
        "pairs (registered after the decision of 2026-12-20)", all(abs(x - 1) <= TOL6 for x in rat6),
        "; ".join(f"pair {f}: measured {1000 * m:.2f} mm, predicted {1000 * p_:.2f} mm, ratio {m / p_:.3f}"
                  for f, (m, p_, _) in zip(R6R_PAIRS, r6r)) + f"; bound 1 +- {TOL6:.3f}; 2-sigma control ratio {bad_ratio:.2f}")
R["r6r_ratios"] = ", ".join(f"{x:.2f}" for x in rat6)
R["r6r_tol"], R["r6r_bad_ratio"] = f"{TOL6:.2f}", f"{bad_ratio:.2f}"
R["r6r_lmin_n"] = ", ".join(f"{l:.3f}" for _, _, l in r6r[:-1])

# ---- scan skew: does de-skewing improve the match? ----
X0 = datasets.kitti_velodyne(0)[:, :3]
az0 = np.degrees(np.arctan2(X0[:, 1], X0[:, 0]))
step = (np.diff(az0) + 180) % 360 - 180
R["order_first_az_deg"], R["order_pos_steps_pct"] = f"{az0[0]:.1f}", f"{100 * (step[np.abs(step) < 1] > 0).mean():.1f}"
speed = np.linalg.norm(np.diff(TC[:, :3, 3], axis=0), axis=1) / np.diff(TIMES)
cand = np.nonzero(speed[:-6] > 8.0)[0]
mpairs = cand[np.linspace(0, len(cand) - 1, 3 if SMOKE else 10).astype(int)]
ALPHAS = np.round(np.arange(-1.0, 3.01, 0.25), 2)
GAP_M = 5


def velocity(i):
    D = rg.kitti_velo_relative(TC, TR, i, i + 1)
    dt = TIMES[i + 1] - TIMES[i]
    return D[:3, 3] / dt, pose.R_to_rotvec(D[:3, :3]) / dt


def skew_one(a):
    i, seam, alpha, inject = a
    j = i + GAP_M
    X = {}
    for k in (i, j):
        P = raw(k)
        v, w = velocity(k)
        s = rg.sweep_fraction(P, seam)
        if inject:
            P = rg.deskew(P, s, v, w, alpha=-1.0)
        X[k] = rg.deskew(P, s, v, w, alpha=alpha)
    tgt, src, _ = clouds(i, j, X[i], X[j])
    T = run("point_to_plane", src, tgt, None, rg.kitti_velo_relative(TC, TR, i, j))
    P = pose.transform(T, src.P)
    ii, jj = rg.associate(P, tgt.tree, 1.0)
    return float(np.median(np.abs(np.einsum("ij,ij->i", tgt.N[jj], P[ii] - tgt.P[jj]))))


jobs = [(int(i), seam, a, inj) for i in mpairs for seam, inj in [(180.0, False), (0.0, False), (180.0, True)] for a in ALPHAS]
with Pool(8) as pool:
    sres = np.array(pool.map(skew_one, jobs)).reshape(len(mpairs), 3, len(ALPHAS))
curve = (sres / sres[:, :1, ALPHAS == 0][:, :, :1]).mean(0)       # each pair normalised by its raw residual


def argmin_parabola(y):
    k = int(np.clip(np.argmin(y), 1, len(y) - 2))
    a, b, _ = np.polyfit(ALPHAS[k - 1:k + 2], y[k - 1:k + 2], 2)
    return -b / (2 * a)


astar = [argmin_parabola(curve[f]) for f in range(3)]
R.check("R7 the skew test sees one injected sweep", abs(astar[2] - astar[0] - 1) < 0.3,
        f"alpha* seam 180: {astar[0]:+.2f}, after injecting one sweep: {astar[2]:+.2f}")
gain = [1 - curve[f][np.argmin(np.abs(ALPHAS - astar[f]))] for f in range(2)]
best = int(np.argmin([curve[0].min(), curve[1].min()]))
if abs(astar[best]) >= 0.5 and gain[best] >= 0.05:
    verdict = "not compensated"
elif abs(astar[0]) < 0.25 and abs(astar[1]) < 0.25:
    verdict = "compensated"
else:
    verdict = "undecided"
print(f"skew: alpha* seam180 {astar[0]:+.2f} (gain {gain[0]:.3f}), seam0 {astar[1]:+.2f} (gain {gain[1]:.3f}): {verdict}")
R["skew_a180"], R["skew_a0"], R["skew_ainj"] = f"{astar[0]:+.2f}", f"{astar[1]:+.2f}", f"{astar[2]:+.2f}"
R["skew_gain180_pct"], R["skew_gain0_pct"] = f"{100 * gain[0]:.1f}", f"{100 * gain[1]:.1f}"
R["skew_verdict"], R["skew_pairs"] = verdict, len(mpairs)
# added after the full run returned "undecided" (measurements, not checks): the residual if the scans were raw and
# one sweep is removed, and the spread of alpha* between pairs
R["skew_res_a1_180_pct"] = f"{100 * (curve[0][ALPHAS == 1.0][0] - 1):+.1f}"
R["skew_res_a1_0_pct"] = f"{100 * (curve[1][ALPHAS == 1.0][0] - 1):+.1f}"
per_pair = [argmin_parabola(sres[p, 0] / sres[p, 0, ALPHAS == 0][0]) for p in range(len(mpairs))]
R["skew_a180_pairs"] = f"{min(per_pair):+.2f} to {max(per_pair):+.2f}"
print("alpha* per pair (seam 180):", np.round(per_pair, 2))
R["skew_speed"] = f"{np.median(speed[mpairs]):.1f}"
R["skew_raw_res_cm"] = f"{100 * np.median(sres[:, 0, ALPHAS == 0]):.1f}"

# what one sweep of skew does to a gap-1 estimate at about 10 m/s: both raw, one de-skewed, both de-skewed
sk = {"both raw": [], "one de-skewed": [], "both de-skewed": []}
disp = []
for i in mpairs:
    i = int(i)
    Pi, Pj = raw(i), raw(i + 1)
    (vi, wi), (vj, wj) = velocity(i), velocity(i + 1)
    Di = rg.deskew(Pi, rg.sweep_fraction(Pi, 180.0), vi, wi)
    Dj = rg.deskew(Pj, rg.sweep_fraction(Pj, 180.0), vj, wj)
    disp.append(np.abs(np.linalg.norm(Di - Pi, axis=1)).max())
    Tg = rg.kitti_velo_relative(TC, TR, i, i + 1)
    for name, (A, B) in {"both raw": (Pi, Pj), "one de-skewed": (Pi, Dj), "both de-skewed": (Di, Dj)}.items():
        tgt, src, _ = clouds(i, i + 1, A, B)
        sk[name].append(rg.pose_error(run("point_to_plane", src, tgt, None, np.eye(4)), Tg)[0])
for name, key in [("both raw", "raw"), ("one de-skewed", "one"), ("both de-skewed", "both")]:
    R[f"skew_g1_{key}_cm"] = f"{100 * np.median(sk[name]):.1f}"
R["skew_disp_max_m"] = f"{np.median(disp):.2f}"
print("gap-1 error by skew handling (median m):", {k: round(float(np.median(v)), 3) for k, v in sk.items()})

# ---- figures ----
f, ax = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
for k, m in enumerate(rg.METHODS):
    a = ax[k]
    for gi, g in enumerate(GAPS):
        s = (pairs[:, 1] == g) & (pairs[:, 2] == k)
        x, y, c = gi + np.linspace(-0.15, 0.15, s.sum()), np.maximum(pairs[s, 3], 1e-3), conv[s]
        a.scatter(x[c], y[c], s=14, color=C[0], marker="o", zorder=3, label="converged" if gi == 0 else None)
        a.scatter(x[~c], y[~c], s=20, color=C[1], marker="x", zorder=3, label="not converged" if gi == 3 else None)
    a.axhline(CONV[0], color=REF, ls="--", lw=1)
    a.set_yscale("log")
    a.set_xticks(range(len(GAPS)), [str(g) for g in GAPS])
    a.set_xlabel("frame gap")
    a.set_title(NAMES[m])
ax[0].set_ylabel("translation error (m)")
ax[3].legend(loc="lower right", fontsize=8, handletextpad=0.2, scatterpoints=1)
R.fig(f, "pairs-gap")

f, ax = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True)
for k, m in enumerate(rg.METHODS):
    Z = np.array([[bok[(bm == k) & (bdt == d) & (byw == y)].mean() for d in DTS] for y in YAWS])
    ax[k].imshow(Z, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (yi, di), z in np.ndenumerate(Z):
        ax[k].text(di, yi, f"{z * NREP:.0f}", ha="center", va="center", fontsize=7, color="white" if z > 0.6 else REF)
    ax[k].set_xticks(range(len(DTS)), [f"{d:g}" for d in DTS])
    ax[k].set_yticks(range(len(YAWS)), YAWS)
    ax[k].set_xlabel("initial translation error (m)")
    ax[k].set_title(NAMES[m])
    ax[k].grid(False)
ax[0].set_ylabel("initial yaw error (deg)")
R.fig(f, "basin")

pos = TC[frames, :3, 3]
f, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.45})
sc = ax[0].scatter(pos[:, 0], pos[:, 2], c=lmin, s=8, cmap="viridis", zorder=3)
ax[0].scatter(*TC[fmin, [0, 2], 3], s=80, facecolors="none", edgecolors=C[1], lw=2, zorder=4)
ax[0].annotate(f"frame {fmin}", TC[fmin, [0, 2], 3], xytext=(-9, 8), textcoords="offset points", ha="right", color=REF, fontsize=9)
ax[0].set_aspect("equal")
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("z (m)")
f.colorbar(sc, ax=ax[0], fraction=0.04, pad=0.02).set_label(r"$\lambda_{min}(S)/N$")
ax[1].plot(frames, lmin, color=C[0], label="weakest direction")
ax[1].plot(frames, lmax, color=C[1], ls="--", label="strongest direction")
ax[1].axhline(0.01, color=REF, ls=":", lw=1.2)
ax[1].text(frames[0], 0.018, "0.01: clearly degenerate below", ha="left", fontsize=8, color=REF)
ax[1].axhline(1 / 3, color=C[0], ls=":", lw=1.2)
ax[1].text(frames[-1] + 80, 0.343, "1/3", fontsize=8, color=C[0])
ax[1].set(xlabel="frame", ylabel="eigenvalue of $S$, divided by $N$", ylim=(0, 0.75), xlim=(-150, 4950))
ax[1].legend(loc="upper right", fontsize=8, ncols=2)
R.fig(f, "degeneracy")

f, ax = plt.subplots(figsize=(6.5, 3.2))
lab = ["seam at 180°", "seam at 0°", "seam at 180°, one sweep injected"]
for k in range(3):
    ax.plot(ALPHAS, curve[k], color=C[k], ls=["-", "--", ":"][k], marker="o", ms=3, label=lab[k])
ax.axvline(0, color=REF, lw=0.8)
ax.set_xlabel(r"de-skew factor $\alpha$ (0 = data as given, 1 = one sweep removed)")
ax.set_ylabel("median point-to-plane\nresidual / residual at 0")
ax.legend(fontsize=8)
R.fig(f, "skew")

# ---- video: point-to-plane ICP from a start 2 m and 15 deg off, top view ----
from matplotlib.animation import FFMpegWriter
hist = []
T0v = pose.make_T(pose.euler_zyx_to_R(np.radians(15), 0, 0), [2.0 * np.cos(1.0), 2.0 * np.sin(1.0), 0]) @ BT
rg.register(bsrc, btgt, T0v, "point_to_plane", MAXD, history=hist)
R["video_iters"] = len(hist) - 1
R["video_err_m"] = f"{rg.pose_error(hist[-1], BT)[0]:.3f}"
keep_t = (np.abs(btgt.P[:, :2]).max(1) < 40) & (btgt.P[:, 2] > -1.3)
keep_s = (np.abs(bsrc.P[:, :2]).max(1) < 40) & (bsrc.P[:, 2] > -1.3)


def draw(a, T, k, ylabel=True):
    a.clear()
    Q = pose.transform(T, bsrc.P[keep_s])
    a.scatter(btgt.P[keep_t, 0], btgt.P[keep_t, 1], s=1.0, color="#9a9a9a", label="target (scan 1000)")
    a.scatter(Q[:, 0], Q[:, 1], s=2.0, color=C[0], label="source (scan 1001)")
    te, re = rg.pose_error(T, BT)
    a.set_title(f"iteration {k}: error {te:.2f} m, {deg(re):.1f}°", fontsize=10)
    a.set_xlim(-40, 40); a.set_ylim(-40, 40); a.set_aspect("equal")
    a.set_xlabel("x (m)"); a.set_ylabel("y (m)" if ylabel else "")
    a.legend(loc="upper right", markerscale=6, fontsize=8)


fig, a = plt.subplots(figsize=(6, 6))
writer = FFMpegWriter(fps=3, metadata={"title": "point-to-plane ICP on KITTI 00, scans 1000 and 1001"})
with writer.saving(fig, str(R.out("media") / "icp-iterations.mp4"), dpi=90):
    for k, T in enumerate(hist):
        draw(a, T, k)
        writer.grab_frame()
    for _ in range(6):
        writer.grab_frame()
plt.close(fig)
R["video_mb"] = f"{(HERE / 'media' / 'icp-iterations.mp4').stat().st_size / 1e6:.2f}"
f, ax = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
for n, (a, k) in enumerate(zip(ax, [0, len(hist) // 2, len(hist) - 1])):
    draw(a, hist[k], k, ylabel=n == 0)
    a.set(xlim=(-30, 30), ylim=(-30, 30))
    a.grid(False)
    if n:
        a.get_legend().remove()
R.fig(f, "icp-iterations")
R.write()
