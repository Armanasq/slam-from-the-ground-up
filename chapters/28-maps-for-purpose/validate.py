"""Chapter 28 lab: occupancy maps of a KITTI 00 stretch from ground-truth and estimated trajectories.

Stretch: frames 2300 to 3419 of KITTI 00 (about 0.9 km, one loop; the car revisits frames 2338-2468 at 3274-3419).
Every 5th Velodyne scan is integrated (every 20th in --smoke), returns between 3 and 50 m.

Criteria, written before the first run (2026-12-17):
  R1 the vectorised traversal against brute-force sampling of 200 random segments (50,001 samples each, v = 0.3):
     identical voxel sets for at least 98 % of the segments, and sampling never finds a voxel the traversal missed
  R2 toy room with a known answer: sensor at the centre of a closed box (walls at x = +-4.1, y = +-3.1, z = +-1.7 m,
     on voxel centres for v = 0.2), 20,000 beams in random directions ending on the walls. Every hit voxel centre lies on
     a wall plane (to 1e-9 m), no free voxel centre lies outside the box, and the sensor's voxel is free
  O1 Open3D's VoxelGrid on the same points: the voxels hit at least once over the stretch at v = 0.4 m (all integrated
     returns placed with ground-truth poses) equal Open3D's VoxelGrid of those points; symmetric difference at most
     1e-4 of the set size
  H1 held-out agreement, Hornung et al.'s cross-validation (pdf p. 11): ground-truth map at v = 0.2 m from the
     integrated scans minus every 5th; for the held-out scans, the share of their hit voxels that the map calls
     occupied plus their crossed voxels that it calls free, among those the map knows, is at least 0.90 (Hornung et al.
     report 95.80 % to 98.46 % on other data at 5 and 10 cm)
  M1 injected heading error: ground-truth poses, the revisit pass rotated rigidly by 1.0 deg about the vertical axis
     through its middle pose. ICP of the pass map (occupied centres, v = 0.2 m) onto the first pass map recovers it:
     RMS displacement on a 30 m circle around the pivot within 0.10 m of 30 m x 1.0 deg = 0.524 m. Control: with no
     injected error the same measurement is below 0.10 m
  M2 real trajectories (dead reckoning and LiDAR odometry, SE(3)-aligned): the double-wall offset measured by the M1
     procedure agrees with the offset predicted from the pose errors at the two passes, E_a E_b^-1 with E = T_est T_gt^-1,
     within 0.15 m + 25 % of the prediction
  N1 no NaN in any map or trajectory
Registered 2026-12-23, before its first run:
  H1r held-out agreement per class, beside H1, which a map without an obstacle passes. Data: KITTI 00, frames 0 to 1119, 1180
      to 2299 and 3420 to 4539, on which no map of this chapter was built; every 5th scan, every 5th of those held out (44 per
      stretch), v = 0.2 m, ground-truth poses. Per held-out scan, among the voxels the map knows: the share of hit voxels, ground and moving
      objects left out by their SemanticKITTI label, that read occupied; the share of crossed voxels that read free; and the
      sum of the two minus the same sum with the scan moved 0.2 m to its left. Averages over scans; 95 % percentile
      intervals from 10,000 resamples (seed 28) of blocks of 3 neighbouring held-out scans, no block across two stretches. Pass: lower
      end above 50 % for the hit class, above 50 % for the crossed class, and above 0 for the difference. A map that
      answers occupied with probability p without looking scores p and 1 - p, so not above 50 % in both, and 0 on the third.
      Expected: 70 to 78 %, 95 %, 13 points. Ground hits are reported, not tested. The smoke run does the same on the lab's own
      stretch, where the answer is known (h1r.KNOWN); it is not evidence
Run: python chapters/28-maps-for-purpose/validate.py [--smoke]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # one thread per worker process; the pool supplies the parallelism
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, GRID, SMOKE, Results, plt
import h1r
from slamfoundry import datasets, maps, pose
from slamfoundry import eval as ev

R = Results(__file__)
HERE = Path(__file__).resolve().parent
t_start = time.time()
A0, A1 = 2300, 3420                     # the stretch
STRIDE = 20 if SMOKE else 5             # integrated scans
RMIN, RMAX = 3.0, 50.0
VOX = [0.2, 0.4, 0.8]
V0 = 0.4                                # the voxel size of the main comparison
SIG = [0.0001, 0.0003, 0.001]           # dead-reckoning heading noise, rad per frame (0.001 is chapter 00's)
rng_seed = 28

T_all = datasets.kitti_poses("00")
Tcv = datasets.kitti_calib("00")["T_cam0_velo"]
G = T_all[A0:A1]                        # ground truth, camera poses
frames = np.arange(A0, A1)
used = np.arange(0, len(G), STRIDE)     # indices into the stretch of integrated scans
L = ev.path_length(G)
R["first_frame"], R["last_frame"], R["n_frames"] = A0, A1 - 1, len(G)
R["length_m"] = f"{L[-1]:.0f}"
R["stride"], R["n_used"] = STRIDE, len(used)
R["rmin_m"], R["rmax_m"] = f"{RMIN:.0f}", f"{RMAX:.0f}"


def scan(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X, axis=1)
    return X[(r > RMIN) & (r < RMAX)]


def _update(args):
    i, T, v = args
    X = scan(i)
    return maps.scan_update(T[:3, 3], X @ T[:3, :3].T + T[:3, 3], v)


def build(T_cam, v, idx=None, snapshot=None):
    """Map from camera poses of the stretch (N, 4, 4), integrating the scans at stretch indices idx."""
    idx = used if idx is None else idx
    S = maps.sensor_poses(T_cam, Tcv, T_ref=G[0])
    m = maps.OccupancyMap(v)
    for n, (hit, free) in enumerate(POOL.imap(_update, [(frames[k], S[k], v) for k in idx])):
        m.integrate(hit, free)
        if snapshot:
            snapshot(m, n, idx[n])
    return m


# ---------------- R1, R2: the ray caster against known answers ----------------
rng = np.random.default_rng(1)
n_same, n_missed = 0, 0
for _ in range(200):
    o = rng.uniform(-2, 2, 3)
    p = o + rng.normal(0, 3, 3)
    got = {tuple(c) for c in maps.unpack(maps.traverse(o, [p], 0.3))}
    s = np.linspace(0, 1, 50001)[:, None]
    ref = {tuple(c) for c in np.unique(np.floor((o + s * (p - o)) / 0.3).astype(np.int64), axis=0)}
    ref.discard(tuple(np.floor(p / 0.3).astype(np.int64)))
    n_same += got == ref
    n_missed += len(ref - got)
R.check("R1 traversal equals dense sampling", n_same >= 196 and n_missed == 0,
        f"{n_same}/200 segments identical, {n_missed} sampled voxels missed by the traversal")

box = np.array([4.1, 3.1, 1.7])
d = rng.normal(size=(20000, 3))
d /= np.linalg.norm(d, axis=1, keepdims=True)
ends = d * (box / np.abs(d)).min(1, keepdims=True)          # first wall each beam meets
hit, free = maps.scan_update(np.zeros(3), ends, 0.2)
ch, cf = maps.centres(hit, 0.2), maps.centres(free, 0.2)
on_wall = (np.abs(np.abs(ch) - box) < 1e-9).any(1).all()
outside = int((np.abs(cf) > box + 1e-9).any(1).sum())
sensor_free = maps.voxel_keys(np.zeros((1, 3)), 0.2)[0] in set(free)
R.check("R2 toy room", on_wall and outside == 0 and sensor_free,
        f"hit centres on walls: {on_wall}, free voxels outside: {outside}, sensor voxel free: {sensor_free}; "
        f"{len(hit)} hit, {len(free)} free")
R["toy_hit"], R["toy_free"] = len(hit), len(free)
toy_interior = int(np.prod(2 * np.round((box - 0.1) / 0.2)))
R["toy_interior"], R["toy_free_pct"] = toy_interior, f"{100 * len(free) / toy_interior:.0f}"

# ---------------- trajectories ----------------
TRAJ = {"gt": G}
# LiDAR odometry: point-to-plane ICP of each scan onto the previous one (Open3D), chained


def _icp(i):
    import open3d as o3d

    def cloud(j):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan(j))).voxel_down_sample(0.5)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.5, max_nn=20))
        return c
    src, dst = cloud(i), cloud(i - 1)
    reg = o3d.pipelines.registration
    est = reg.TransformationEstimationPointToPlane()
    r1 = reg.registration_icp(src, dst, 2.0, np.eye(4), est)
    r2 = reg.registration_icp(src, dst, 0.5, r1.transformation, est)
    return np.asarray(r2.transformation), r2.fitness


POOL = Pool(min(6, os.cpu_count() or 1))     # forked after every worker function exists
icp = POOL.map(_icp, frames[1:])
Tv = [np.eye(4)]
for dT, _ in icp:
    Tv.append(Tv[-1] @ dT)                                   # T_V0_Vk
Tv = np.array(Tv)
TRAJ["icp"] = G[0] @ Tcv @ Tv @ pose.inv_T(Tcv)              # back to camera poses in the KITTI world frame
R["icp_fitness_min"] = f"{min(f for _, f in icp):.2f}"
for s in SIG:
    TRAJ[f"dr{s:g}"] = maps.perturb_heading(G, s, np.random.default_rng(rng_seed))

STATS = {}
for name in list(TRAJ):
    if name == "gt":
        continue
    A, _ = ev.align(G, TRAJ[name], "se3")
    TRAJ[name] = A
    e, ate = ev.ate(G, A)
    rt, rr = ev.rpe(G, A, 10)
    yaw_err = np.degrees([pose.R_to_rotvec(a[:3, :3] @ g[:3, :3].T)[1] for a, g in zip(A, G)])   # about camera y
    t_err, r_err = ev.kitti_score(G, A)
    rot_err = np.degrees([pose.rotation_angle(a[:3, :3] @ g[:3, :3].T) for a, g in zip(A, G)])
    tilt = np.degrees(np.arccos(np.clip(np.einsum('ni,ni->n', A[:, :3, 1], G[:, :3, 1]), -1, 1)))   # vertical vs vertical
    STATS[name] = dict(ate=ate, ate_max=e.max(), rpe_t=np.sqrt((rt ** 2).mean()), rpe_r=np.degrees(np.sqrt((rr ** 2).mean())),
                       kitti_t=100 * t_err, kitti_r=np.degrees(r_err) * 100, yaw_max=np.abs(yaw_err).max(), e=e,
                       yaw_rms=np.sqrt((yaw_err ** 2).mean()), rot_rms=np.sqrt((rot_err ** 2).mean()),
                       tilt_rms=np.sqrt((tilt ** 2).mean()), tilt_max=tilt.max())
R.check("N1a trajectories finite", all(np.isfinite(T).all() for T in TRAJ.values()), "no NaN in any trajectory")
MAIN = {"gt": "ground truth", "icp": "LiDAR odometry", "dr0.001": "dead reckoning"}
for name, key in [("icp", "icp"), ("dr0.001", "dr")]:
    s = STATS[name]
    R[f"{key}_ate_m"], R[f"{key}_ate_max_m"] = f"{s['ate']:.2f}", f"{s['ate_max']:.2f}"
    R[f"{key}_rpe_t_m"], R[f"{key}_rpe_r_deg"] = f"{s['rpe_t']:.3f}", f"{s['rpe_r']:.3f}"
    R[f"{key}_kitti_t_pct"], R[f"{key}_kitti_r_deg100m"] = f"{s['kitti_t']:.2f}", f"{s['kitti_r']:.2f}"
    R[f"{key}_yaw_max_deg"] = f"{s['yaw_max']:.2f}"
    R[f"{key}_yaw_rms_deg"], R[f"{key}_rot_rms_deg"] = f"{s['yaw_rms']:.2f}", f"{s['rot_rms']:.2f}"
    R[f"{key}_tilt_rms_deg"], R[f"{key}_tilt_max_deg"] = f"{s['tilt_rms']:.2f}", f"{s['tilt_max']:.2f}"
R["dr_sig_deg"] = f"{np.degrees(0.001):.3f}"

# ---------------- maps ----------------
MAPS = {}
for name in MAIN:
    for v in VOX if not SMOKE else [V0]:
        MAPS[name, v] = build(TRAJ[name], v)
for s in SIG[:-1]:
    MAPS[f"dr{s:g}", V0] = build(TRAJ[f"dr{s:g}"], V0)
R.check("N1b maps finite", all(np.isfinite(m.l).all() for m in MAPS.values()), "no NaN in any map")

# O1: the voxels hit at least once, against Open3D's VoxelGrid of the same points
import open3d as o3d
S_gt = maps.sensor_poses(G, Tcv, T_ref=G[0])
P = np.concatenate([scan(frames[k]) @ S_gt[k, :3, :3].T + S_gt[k, :3, 3] for k in used])
mine = np.unique(maps.voxel_keys(P, V0))
mn = np.floor(P.min(0) / V0) * V0
vg = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)), V0, mn, P.max(0) + V0)
theirs = np.unique(maps.pack(np.array([x.grid_index for x in vg.get_voxels()]) + np.round(mn / V0).astype(np.int64)))
sym = len(np.setxor1d(mine, theirs))
R.check("O1 hit voxels equal Open3D VoxelGrid", sym <= 1e-4 * len(mine), f"{len(mine)} voxels, symmetric difference {sym}")
m0 = MAPS["gt", V0]
cleared = len(np.intersect1d(mine, m0.free()))
R["n_points"], R["hit_voxels"], R["cleared_voxels"] = len(P), len(mine), cleared
R["cleared_pct"] = f"{100 * cleared / len(mine):.1f}"

# H1: held-out agreement
hold = used[4::5]
mh = build(G, 0.2, np.setdiff1d(used, hold))
agree = known = total = 0
by_class = np.zeros(4, int)                                  # hit voxels: agreeing, known; crossed voxels: agreeing, known
for k in hold:
    hit, free = _update((frames[k], S_gt[k], 0.2))
    sh, sf = mh.state(hit), mh.state(free)
    by_class += [(sh == 1).sum(), (sh != 0).sum(), (sf == -1).sum(), (sf != 0).sum()]
    agree += (sh == 1).sum() + (sf == -1).sum()
    known += (sh != 0).sum() + (sf != 0).sum()
    total += len(hit) + len(free)
R.check("H1 held-out agreement", agree / known >= 0.90,
        f"{100 * agree / known:.2f} % of {known} known voxels agree; {100 * (1 - known / total):.1f} % unknown to the map")
R["h1_agree_pct"], R["h1_unknown_pct"] = f"{100 * agree / known:.2f}", f"{100 * (1 - known / total):.1f}"
# (post hoc, 2026-12-22) H1 pools two classes of very different size. The same count per class, and the score of a map
# that calls every known voxel free. Values, not a check; why hit voxels read free: h1_cause.py
R["h1_hit_pct"], R["h1_crossed_pct"] = f"{100 * by_class[0] / by_class[1]:.1f}", f"{100 * by_class[2] / by_class[3]:.1f}"
R["h1_n_hit"], R["h1_n_crossed"] = int(by_class[1]), int(by_class[3])
R["h1_allfree_pct"] = f"{100 * by_class[3] / known:.1f}"
print(f"H1 per class: hit {R.values['h1_hit_pct']} %, crossed {R.values['h1_crossed_pct']} %; "
      f"a map with no obstacle scores {R.values['h1_allfree_pct']} %")
if not SMOKE:
    R.add_diagnostic("h1_cause")

# H1r: the same agreement per class on stretches this chapter had not used, and with the held-out scans moved one voxel
hr, hr_each, hr_n = h1r.run(POOL, h1r.OLD if SMOKE else h1r.NEW)
for k, x in hr.items():
    print(f"H1r {k:<14} {x[0]:6.2f}  95 % [{x[1]:.2f}, {x[2]:.2f}]  SE {x[3]:.2f}   per stretch {[round(e[k], 2) for e in hr_each]}")
    t = "h1r_" + k.replace(" ", "_")
    R[t], R[t + "_lo"], R[t + "_hi"] = (f"{y:.1f}" for y in x[:3])
    for i, e in enumerate(hr_each):
        R[f"{t}_s{i + 1}"] = f"{e[k]:.1f}"
R["h1r_scans"], R["h1r_blocks"], R["h1r_n_hit"], R["h1r_n_crossed"] = hr_n["scans"], hr_n["blocks"], hr_n["n_hit"], hr_n["n_crossed"]
if SMOKE:
    got = {k: hr_n.get(k) or round(hr[k][0], 1) for k in h1r.KNOWN}
    R.check("H1r-smoke known answer on the old stretch", all(abs(got[k] - v) < 1e-9 for k, v in h1r.KNOWN.items()), f"{got} against {h1r.KNOWN}")
else:
    R.check("H1r (registered 2026-12-23) both classes of held-out voxels, on new frames",
            hr["obst"][1] > 50 and hr["crossed"][1] > 50 and hr["diff"][1] > 0,
            "; ".join(f"{n_} {hr[k][0]:.1f} {u} [{hr[k][1]:.1f}, {hr[k][2]:.1f}]" for n_, k, u in (
                ("obstacle hits occupied", "obst", "%"), ("crossed free", "crossed", "%"), ("minus moved 0.2 m", "diff", "points")))
            + f"; {hr_n['scans']} scans, {hr_n['blocks']} blocks")


# ---------------- comparisons ----------------
from scipy.spatial import cKDTree
rows = []
for (name, v), m in MAPS.items():
    occ = m.occupied()
    gt = MAPS["gt", v].occupied()
    nin, nle = maps.octree_nodes(m.keys, m.l)
    c = maps.centres(m.keys, v)
    box_cells = np.prod(np.ptp(maps.unpack(m.keys), 0) + 1)
    row = dict(source=name, voxel=v, occupied=len(occ), free=len(m.free()), known=len(m.keys),
               iou=maps.iou(occ, gt), chamfer=maps.chamfer(maps.centres(occ, v), maps.centres(gt, v))[0],
               mem_sparse=len(m.keys) * 12, mem_dense=int(box_cells) * 4, mem_octree=nin * 80 + nle * 16,
               octree_inner=nin, octree_leaf=nle, ate=STATS.get(name, {}).get("ate", 0.0))
    rows.append(row)
    print(f"{name:>10} v={v}: occ {row['occupied']}, IoU {row['iou']:.3f}, chamfer {row['chamfer']:.3f} m, "
          f"sparse {row['mem_sparse'] / 1e6:.1f} MB, octree {row['mem_octree'] / 1e6:.1f} MB")
ROW = {(r["source"], r["voxel"]): r for r in rows}
for name, key in [("icp", "icp"), ("dr0.001", "dr")]:
    r = ROW[name, V0]
    R[f"{key}_iou"], R[f"{key}_chamfer_m"] = f"{r['iou']:.3f}", f"{r['chamfer']:.3f}"
    if not SMOKE:
        R[f"{key}_iou_02"], R[f"{key}_iou_08"] = f"{ROW[name, 0.2]['iou']:.3f}", f"{ROW[name, 0.8]['iou']:.3f}"
for n, s in enumerate(SIG, 1):            # numbered keys: a dot in a key would break {{< var >}}
    R[f"sweep{n}_sig_deg"] = f"{np.degrees(s):.4f}"
    R[f"sweep{n}_iou"] = f"{ROW[f'dr{s:g}', V0]['iou']:.3f}"
    R[f"sweep{n}_ate_m"] = f"{STATS[f'dr{s:g}']['ate']:.2f}"
    R[f"sweep{n}_chamfer_m"] = f"{ROW[f'dr{s:g}', V0]['chamfer']:.3f}"

# Diagnostic, not a check (added 2026-12-17 after the smoke run showed the odometry map scoring far below dead
# reckoning at a similar ATE): rebuild the odometry map with the ground truth's roll and pitch, keeping the odometry's
# position and heading. If tilt causes the gap, the IoU rises towards dead reckoning's.
Lv = TRAJ["icp"].copy()
for k in range(len(G)):
    yaw_k = pose.R_to_rotvec(Lv[k, :3, :3] @ G[k, :3, :3].T)[1]           # heading error about the camera y axis
    Lv[k, :3, :3] = pose.rotvec_to_R([0.0, yaw_k, 0.0]) @ G[k, :3, :3]
m_lv = build(Lv, V0)
R["icp_level_iou"] = f"{maps.iou(m_lv.occupied(), MAPS['gt', V0].occupied()):.3f}"
R["icp_level_chamfer_m"] = f"{maps.chamfer(maps.centres(m_lv.occupied(), V0), maps.centres(MAPS['gt', V0].occupied(), V0))[0]:.3f}"
print("odometry map with ground-truth tilt: IoU", R.values["icp_level_iou"], "chamfer", R.values["icp_level_chamfer_m"])
# Second diagnostic (added after the first left the IoU almost unchanged): the vertical part of the position error.
# KITTI's world y axis is the camera's down axis at frame 0, close to vertical. Also give the odometry the true height.
for name, key in [("icp", "icp"), ("dr0.001", "dr")]:
    R[f"{key}_vert_rms_m"] = f"{np.sqrt(((TRAJ[name][:, 1, 3] - G[:, 1, 3]) ** 2).mean()):.2f}"
Lv[:, 1, 3] = G[:, 1, 3]
m_lh = build(Lv, V0)
R["icp_lh_iou"] = f"{maps.iou(m_lh.occupied(), MAPS['gt', V0].occupied()):.3f}"
R["icp_lh_chamfer_m"] = f"{maps.chamfer(maps.centres(m_lh.occupied(), V0), maps.centres(MAPS['gt', V0].occupied(), V0))[0]:.3f}"
print("vertical RMS icp", R.values["icp_vert_rms_m"], "dr", R.values["dr_vert_rms_m"],
      "| odometry map with true tilt and height: IoU", R.values["icp_lh_iou"], "chamfer", R.values["icp_lh_chamfer_m"])

# ---------------- what each representation costs (ground truth, every voxel size) ----------------
raw_bytes = sum((datasets.kitti_dir("00") / "velodyne" / f"{i:06d}.bin").stat().st_size for i in frames)
used_bytes = sum((datasets.kitti_dir("00") / "velodyne" / f"{frames[k]:06d}.bin").stat().st_size for k in used)
R["mem_raw_MB"], R["mem_used_MB"] = f"{raw_bytes / 1e6:.0f}", f"{used_bytes / 1e6:.0f}"
area = np.ptp(maps.centres(m0.keys, V0)[:, :2], 0)
R["area_x_m"], R["area_y_m"] = f"{area[0]:.0f}", f"{area[1]:.0f}"
for v in (VOX if not SMOKE else [V0]):
    r = ROW["gt", v]
    t = f"{v:g}".replace(".", "")
    R[f"mem_points_{t}_MB"] = f"{len(np.unique(maps.voxel_keys(P, v))) * 12 / 1e6:.1f}"
    R[f"mem_sparse_{t}_MB"] = f"{r['mem_sparse'] / 1e6:.1f}"
    R[f"mem_dense_{t}_MB"] = f"{r['mem_dense'] / 1e6:.0f}"
    R[f"mem_octree_{t}_MB"] = f"{r['mem_octree'] / 1e6:.1f}"
    R[f"mem_grid2d_{t}_MB"] = f"{area[0] * area[1] / v ** 2 / 1e6:.2f}"
    R[f"known_{t}"], R[f"occ_{t}"] = r["known"], r["occupied"]
    R[f"free_share_{t}_pct"] = f"{100 * r['free'] / r['known']:.0f}"
    R[f"octree_leaf_{t}"] = r["octree_leaf"]
# KinectFusion's finest volume, 512^3 voxels over 3 m (Newcombe et al. 2011, pdf p. 9), extended to this stretch
kf_v = 3.0 / 512
box_m = np.ptp(maps.centres(m0.keys, V0), 0)
R["kf_voxel_mm"] = f"{1000 * kf_v:.1f}"
R["kf_dense_TB"] = f"{np.prod(box_m / kf_v) * 8 / 1e12:.0f}"   # TSDF value and weight, 4 B each

# sparse landmarks for localisation: stereo ORB points in keyframes every 10th frame, before any merging
import cv2
cal = datasets.kitti_calib("00")
fx, bl = cal["P0"][0, 0], -cal["P1"][0, 3] / cal["P1"][0, 0]
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
n_lm, LM = 0, []
S_cam = maps.sensor_poses(G, np.eye(4), T_ref=G[0] @ Tcv)   # camera poses in the map frame M
for k in range(0, len(G), 10 if not SMOKE else 40):
    il = (datasets.kitti_image(frames[k], 0) * 255).astype(np.uint8)
    ir = (datasets.kitti_image(frames[k], 1) * 255).astype(np.uint8)
    kl, dl = orb.detectAndCompute(il, None)
    kr, dr_ = orb.detectAndCompute(ir, None)
    if dl is None or dr_ is None:
        continue
    for mt in bf.match(dl, dr_):
        (ul, vl), (ur, vr) = kl[mt.queryIdx].pt, kr[mt.trainIdx].pt
        disp = ul - ur
        if abs(vl - vr) < 1.0 and fx * bl / RMAX < disp < 200.0:   # depth below the LiDAR's 50 m
            z = fx * bl / disp
            xc = np.array([(ul - cal["P0"][0, 2]) * z / fx, (vl - cal["P0"][1, 2]) * z / cal["P0"][1, 1], z])
            LM.append(S_cam[k, :3, :3] @ xc + S_cam[k, :3, 3])
LM = np.array(LM)
R["n_keyframes"], R["n_landmarks"] = len(range(0, len(G), 10 if not SMOKE else 40)), len(LM)
R["mem_landmarks_MB"] = f"{len(LM) * 44 / 1e6:.1f}"            # 3 float32 + a 32-byte ORB descriptor

# ---------------- the double wall: passes A and B of the revisit ----------------
pA = np.array([k for k in used if 2338 <= frames[k] <= 2468])
pB = np.array([k for k in used if 3274 <= frames[k] <= 3419])
R["passA"], R["passB"] = f"{frames[pA[0]]} to {frames[pA[-1]]}", f"{frames[pB[0]]} to {frames[pB[-1]]}"
kb = pB[len(pB) // 2]
ka = pA[np.argmin(np.linalg.norm(G[pA, :3, 3] - G[kb, :3, 3], axis=1))]
R["revisit_gap_m"] = f"{np.linalg.norm(G[ka, :3, 3] - G[kb, :3, 3]):.1f}"
R["revisit_path_m"] = f"{L[kb] - L[ka]:.0f}"


def icp_maps(ma, mb, v):
    """Rigid transform taking pass-B map points onto pass-A map points (point-to-point ICP on occupied centres)."""
    reg = o3d.pipelines.registration
    a = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(maps.centres(ma.occupied(), v)))
    b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(maps.centres(mb.occupied(), v)))
    # The capture radius must exceed the offset to be recovered (7 m for dead reckoning in M2): starting at 3 m, ICP
    # pairs each point with a wrong nearby wall and stops in a local minimum (test D2, ledger.md). Start at 12 m and
    # shrink so the last stages refine on close pairs only.
    T = np.eye(4)
    for dmax in (12.0, 6.0, 3.0, 1.0, 0.4):
        T = reg.registration_icp(b, a, dmax, T, reg.TransformationEstimationPointToPoint()).transformation
    return np.asarray(T)


def rms30(Tf, centre, r=30.0):
    """RMS displacement of a 4x4 transform over a horizontal circle of radius r around centre (map frame, z up)."""
    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    y = centre + r * np.c_[np.cos(th), np.sin(th), np.zeros_like(th)]
    return float(np.sqrt((((y @ Tf[:3, :3].T + Tf[:3, 3]) - y) ** 2).sum(1).mean()))


def yaw_deg(Tf):
    return float(np.degrees(np.arctan2(Tf[1, 0], Tf[0, 0])))


VW = 0.2
pivot = S_gt[kb, :3, 3]
mA_gt = build(G, VW, pA)
DW = {}
for inj in (0.0, 1.0):
    Rz = pose.make_T(pose.rotvec_to_R([0, 0, np.radians(inj)]), np.zeros(3))
    Tz = pose.make_T(np.eye(3), pivot) @ Rz @ pose.make_T(np.eye(3), -pivot)       # rotation about the pivot, map frame
    M_ref = G[0] @ Tcv                                                                # map frame M in KITTI world
    Gp = G.copy()
    Gp[pB] = M_ref @ Tz @ pose.inv_T(M_ref) @ G[pB]
    mB = build(Gp, VW, pB)
    Tm = icp_maps(mA_gt, mB, VW)
    DW[inj] = (rms30(Tm, pivot), yaw_deg(Tm), mB)
pred = 30.0 * np.radians(1.0)
R.check("M1 injected 1 deg heading error recovered from the map",
        abs(DW[1.0][0] - pred) < 0.10 and DW[0.0][0] < 0.10,
        f"RMS displacement at 30 m {DW[1.0][0]:.3f} m against {pred:.3f} m (yaw {DW[1.0][1]:+.3f} deg); "
        f"control {DW[0.0][0]:.3f} m (yaw {DW[0.0][1]:+.3f} deg)")
R["m1_meas_m"], R["m1_pred_m"], R["m1_yaw_deg"] = f"{DW[1.0][0]:.3f}", f"{pred:.3f}", f"{DW[1.0][1]:+.3f}"
R["m1_control_m"] = f"{DW[0.0][0]:.3f}"

M2 = {}
ok2 = True
for name in ("dr0.001", "icp"):
    A = TRAJ[name]
    SA = maps.sensor_poses(A, Tcv, T_ref=G[0])
    E = lambda k: SA[k] @ pose.inv_T(S_gt[k])                  # error transform in the map frame
    Gpred = E(ka) @ pose.inv_T(E(kb))
    centre = SA[kb, :3, 3]
    mA, mB = build(A, VW, pA), build(A, VW, pB)
    Tm = icp_maps(mA, mB, VW)
    p_, m_ = rms30(Gpred, centre), rms30(Tm, centre)
    ok2 &= abs(m_ - p_) <= 0.15 + 0.25 * p_
    M2[name] = dict(pred=p_, meas=m_, dyaw_pred=yaw_deg(Gpred), dyaw_meas=yaw_deg(Tm),
                    dp=float(np.linalg.norm(Gpred[:3, 3] + Gpred[:3, :3] @ centre - centre)), mA=mA, mB=mB)
    key = "dr" if name.startswith("dr") else "icp"
    R[f"m2_{key}_pred_m"], R[f"m2_{key}_meas_m"] = f"{p_:.2f}", f"{m_:.2f}"
    R[f"m2_{key}_dyaw_deg"], R[f"m2_{key}_dp_m"] = f"{yaw_deg(Gpred):+.2f}", f"{M2[name]['dp']:.2f}"
R.check("M2 double-wall offset predicted from the pose errors", ok2,
        "; ".join(f"{n}: measured {d['meas']:.3f} m, predicted {d['pred']:.3f} m (yaw {d['dyaw_meas']:+.2f} vs "
                  f"{d['dyaw_pred']:+.2f} deg)" for n, d in M2.items()))

# ---------------- post hoc, written on 2026-12-17 after M1 and M2 failed in the smoke run (see ledger.md) ----------------
# Not pre-registered. They record what the failure tests found, and stay labelled "post hoc".
R.check("P1 (post hoc) the injection is recovered relative to the control", abs((DW[1.0][1] - DW[0.0][1]) + 1.0) < 0.05,
        f"injected minus control yaw {DW[1.0][1] - DW[0.0][1]:+.3f} deg against -1.000 deg")
R["p1_dyaw_deg"] = f"{DW[1.0][1] - DW[0.0][1]:+.3f}"
reg = o3d.pipelines.registration
d = M2["dr0.001"]
a = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(maps.centres(d["mA"].occupied(), VW)))
b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(maps.centres(d["mB"].occupied(), VW)))
Tw = np.eye(4)
for dmax in (12.0, 6.0, 3.0, 1.0, 0.4):                      # capture range staged from 12 m (test D2 in ledger.md)
    Tw = np.asarray(reg.registration_icp(b, a, dmax, Tw, reg.TransformationEstimationPointToPoint()).transformation)
w = rms30(Tw, maps.sensor_poses(TRAJ["dr0.001"], Tcv, T_ref=G[0])[kb, :3, 3])
R.check("P2 (post hoc) dead-reckoning offset with capture staged from 12 m", abs(w - d["pred"]) <= 0.15 + 0.25 * d["pred"],
        f"measured {w:.3f} m, predicted {d['pred']:.3f} m, yaw {yaw_deg(Tw):+.2f} vs {d['dyaw_pred']:+.2f} deg")
R["p2_dr_meas_m"], R["p2_dr_dyaw_deg"] = f"{w:.2f}", f"{yaw_deg(Tw):+.2f}"
# The ground truth against itself across the passes: raw scan pairs, point-to-plane ICP from the ground-truth poses
xp = []
for bf in range(3285, 3420, 15):
    k2 = bf - A0
    k1 = int(np.argmin(np.linalg.norm(S_gt[pA[0]:pA[-1] + 1, :3, 3] - S_gt[k2, :3, 3], axis=1))) + pA[0]
    cl = []
    for k in (k1, k2):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scan(frames[k]) @ S_gt[k, :3, :3].T + S_gt[k, :3, 3]))
        c = c.voxel_down_sample(0.2)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
        cl.append(c)
    Tx = np.asarray(reg.registration_icp(cl[1], cl[0], 0.5, np.eye(4), reg.TransformationEstimationPointToPlane()).transformation)
    fwd = S_gt[k2, :3, 0]
    lat = np.cross([0.0, 0.0, 1.0], fwd)
    lat /= np.linalg.norm(lat)
    xp.append((Tx[:3, 3] @ fwd, Tx[:3, 3] @ lat, Tx[2, 3], yaw_deg(Tx)))
xp = np.array(xp)
print("GT across passes (along, across, up, yaw):", np.round(xp, 3).tolist())
R["gtx_across_max_m"] = f"{np.abs(xp[:, 1]).max():.2f}"
R["gtx_along_max_m"] = f"{np.abs(xp[:, 0]).max():.2f}"
R["gtx_up_max_m"] = f"{np.abs(xp[:, 2]).max():.2f}"
R["gtx_yaw_max_deg"] = f"{np.abs(xp[:, 3]).max():.2f}"
R["gtx_pairs"] = len(xp)

# ---------------- the reference's own floor on the revisited street (post hoc, 2026-12-22; values, not a check) ----------------
# The ranking above scores maps against a ground-truth map that disagrees with itself at the revisit. How much IoU and Chamfer
# distance does that disagreement cost? Take pass B's integrated scans and place them twice: with their ground-truth
# poses, and with each scan registered onto pass A's ground-truth points. A trajectory that is right on pass A and
# consistent with the scans would score that IoU against the reference, whatever its quality. Control: the same procedure,
# onto pass B's own other scans, should leave the poses alone. Every row uses the same scans, so only poses differ.


def onto(k, refs):
    """Ground-truth sensor pose of scan k after registering it onto scans refs (ground-truth poses), 2 m, 1 m, 0.5 m."""
    def cloud(j):
        return scan(frames[j]) @ S_gt[j, :3, :3].T + S_gt[j, :3, 3]
    cl = []
    for X in (np.concatenate([cloud(j) for j in refs]), cloud(k)):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(0.2)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=20))
        cl.append(c)
    Tx = np.eye(4)
    for dmax in (2.0, 1.0, 0.5):
        Tx = np.asarray(reg.registration_icp(cl[1], cl[0], dmax, Tx, reg.TransformationEstimationPointToPlane()).transformation)
    return Tx @ S_gt[k]


M_kw = G[0] @ Tcv                                                      # map frame M in the KITTI world
to_cam = lambda S_: M_kw @ S_ @ pose.inv_T(Tcv)                        # sensor pose in M back to a KITTI camera pose
SELF = {"cross": G.copy(), "ctrl": G.copy()}
for n, k in enumerate(pB):
    a = int(np.argmin(np.linalg.norm(S_gt[pA, :3, 3] - S_gt[k, :3, 3], axis=1)))
    SELF["cross"][k] = to_cam(onto(k, pA[max(a - 1, 0):a + 2]))
    SELF["ctrl"][k] = to_cam(onto(k, [pB[j] for j in (n - 1, n + 1) if 0 <= j < len(pB)]))
for name in SELF:
    d_ = np.linalg.norm(SELF[name][pB, :3, 3] - G[pB, :3, 3], axis=1)
    R[f"fl_{name}_shift_med_m"], R[f"fl_{name}_shift_max_m"] = f"{np.median(d_):.2f}", f"{d_.max():.2f}"
R["fl_scans"] = len(pB)
FLOOR = {}
for v in VOX if not SMOKE else [V0]:
    t = f"{v:g}".replace(".", "")
    ref_occ = build(G, v, pB).occupied()
    for name, T_ in [("cross", SELF["cross"]), ("ctrl", SELF["ctrl"]), ("icp", TRAJ["icp"]), ("dr", TRAJ["dr0.001"]),
                     ("sw1", TRAJ[f"dr{SIG[0]:g}"]), ("sw2", TRAJ[f"dr{SIG[1]:g}"])]:
        o_ = build(T_, v, pB).occupied()
        FLOOR[name, v] = maps.iou(o_, ref_occ), maps.chamfer(maps.centres(o_, v), maps.centres(ref_occ, v))[0]
        R[f"fl_{name}_iou_{t}"], R[f"fl_{name}_chamfer_{t}_m"] = f"{FLOOR[name, v][0]:.3f}", f"{FLOOR[name, v][1]:.3f}"
        print(f"revisited street, v={v}: {name:<6} IoU {FLOOR[name, v][0]:.3f}, chamfer {FLOOR[name, v][1]:.3f} m")

# ---------------- the reader's lab: a small subset, at 0.8 m ----------------
ex_idx = np.arange(0, len(G), 80)
mg, md = build(G, 0.8, ex_idx), build(TRAJ["dr0.001"], 0.8, ex_idx)
R["ex_scans"], R["ex_occ_gt"], R["ex_free_gt"] = len(ex_idx), len(mg.occupied()), len(mg.free())
R["ex_iou_dr"] = f"{maps.iou(md.occupied(), mg.occupied()):.4f}"

# ---------------- T0 (post hoc): the ORB-SLAM3 result file named in the chapter plan ----------------
# Written on 2026-12-17 after inspecting the file, before any map was built from it. Not pre-registered.
orb_path = os.environ.get("SLAM_ORB3_V1")
if orb_path:
    To = np.array(json.loads(Path(orb_path).read_text())["trajectory"])
    rot_dev = float(np.abs(To[:, :3, :3] - np.eye(3)).max())
    Lo = ev.path_length(To)[-1]
    R.check("T0 (post hoc) the v1 ORB-SLAM3 file is a KITTI 00 trajectory", abs(Lo / ev.path_length(T_all)[-1] - 1) < 0.05,
            f"{len(To)} poses, path {Lo:.1f} m against {ev.path_length(T_all)[-1]:.0f} m, largest |R - I| {rot_dev:.1e}")
    R["orb_n"], R["orb_path_m"], R["orb_rot_dev"] = len(To), f"{Lo:.1f}", f"{rot_dev:.0e}"
    R["orb_step_mm"] = f"{1000 * np.median(np.linalg.norm(np.diff(To[:, :3, 3], axis=0), axis=1)):.1f}"

# ---------------- figures ----------------
h_sens = -np.median([z for z in scan(A0)[:, 2] if z < -1.0])          # sensor height above the road, from scan 0
R["sensor_height_m"] = f"{h_sens:.2f}"
route = S_gt[:, :3, 3]
rtree = cKDTree(route[:, :2])


def band(keys, v, lo=0.3, hi=2.0):
    """Keys whose centres lie between lo and hi metres above the road under the nearest route pose."""
    c = maps.centres(keys, v)
    z0 = route[rtree.query(c[:, :2])[1], 2] - h_sens
    return keys[(c[:, 2] - z0 > lo) & (c[:, 2] - z0 < hi)]


def top_view(m, v, ext):
    """2D planning grid: 2 obstacle in the height band, 1 free in the band and no obstacle, 0 unknown."""
    x0, x1, y0, y1 = ext
    W, H = int(np.ceil((x1 - x0) / v)), int(np.ceil((y1 - y0) / v))
    img = np.zeros((H, W), np.uint8)
    for keys, val in ((band(m.free(), v), 1), (band(m.occupied(), v), 2)):
        c = maps.centres(keys, v)
        i, j = ((c[:, 1] - y0) / v).astype(int), ((c[:, 0] - x0) / v).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        np.maximum.at(img, (i[ok], j[ok]), val)
    return img


from matplotlib.colors import ListedColormap
CM = ListedColormap(["#ffffff", "#dcdcdc", REF])
cg = maps.centres(m0.keys, V0)
EXT = (cg[:, 0].min(), cg[:, 0].max(), cg[:, 1].min(), cg[:, 1].max())

# planning grid stats for the text
tv = top_view(m0, V0, EXT)
R["grid_free_pct"] = f"{100 * (tv == 1).mean():.0f}"
R["grid_occ_pct"] = f"{100 * (tv == 2).mean():.0f}"
R["grid_unknown_pct"] = f"{100 * (tv == 0).mean():.0f}"

# Fig: three representations of the same stretch
f, ax = plt.subplots(1, 3, figsize=(12, 5.2), sharex=True, sharey=True)
sub = P[::40]
ax[0].scatter(sub[:, 0], sub[:, 1], s=0.05, c=REF, rasterized=True)
ax[0].set_title("integrated returns")
ax[1].imshow(tv, origin="lower", extent=EXT, cmap=CM, vmin=0, vmax=2, interpolation="nearest")
ax[1].set_title(f"occupancy at {V0} m, obstacle band")
lm2 = LM[(LM[:, 0] > EXT[0]) & (LM[:, 0] < EXT[1]) & (LM[:, 1] > EXT[2]) & (LM[:, 1] < EXT[3])]
ax[2].scatter(lm2[:, 0], lm2[:, 1], s=0.3, c=C[0], rasterized=True)
ax[2].set_title("stereo ORB landmarks")
for a in ax:
    a.plot(route[:, 0], route[:, 1], color=C[1], lw=0.8, ls="--")
    a.set_aspect("equal")
    a.set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
ax[0].text(route[0, 0], route[0, 1] - 15, "start", color=C[1], fontsize=8)
R.fig(f, "representations")

# Fig: one ray through the grid (the traversal, in 2D)
f, a = plt.subplots(figsize=(5.2, 3.6))
o2, p2 = np.array([0.35, 0.6, 0.5]), np.array([6.6, 3.7, 0.5])
cells = maps.unpack(maps.traverse(o2, [p2], 1.0))
for (i, j, _) in cells:
    a.add_patch(plt.Rectangle((i, j), 1, 1, color="#dcdcdc"))
e2 = np.floor(p2).astype(int)
a.add_patch(plt.Rectangle((e2[0], e2[1]), 1, 1, color=REF))
a.plot([o2[0], p2[0]], [o2[1], p2[1]], color=C[1], lw=1.6)
for x in range(1, 7):                                         # where the beam crosses a grid line: one step each
    a.plot(x, o2[1] + (x - o2[0]) * (p2[1] - o2[1]) / (p2[0] - o2[0]), "o", color=C[0], ms=5, zorder=3)
for y in range(1, 4):
    a.plot(o2[0] + (y - o2[1]) * (p2[0] - o2[0]) / (p2[1] - o2[1]), y, "o", color=C[0], ms=5, zorder=3)
a.plot(*o2[:2], "^", color=C[1], ms=8, zorder=3)
a.text(o2[0] + 0.12, 0.2, "sensor", fontsize=9)
a.text(6.95, e2[1] + 1.12, "end of the beam: hit", fontsize=9, ha="right")
a.text(4.1, 1.45, "crossed: free", fontsize=9)
a.set_xticks(range(8)); a.set_yticks(range(5))
a.set_xlim(0, 7.02); a.set_ylim(0, 4.5); a.set_aspect("equal")
a.grid(True, color="#999999", lw=0.6)
a.set_xlabel("x (voxels)"); a.set_ylabel("y (voxels)")
R.fig(f, "ray")

# Fig: trajectories
f, ax = plt.subplots(1, 2, figsize=(9, 4.8), width_ratios=(1, 1.15), layout="constrained")
for a in ax:                                                  # the whole stretch, and the revisited street enlarged
    a.plot(route[pB, 0], route[pB, 1], color=C[2], lw=10, alpha=0.3, label="second pass")
    for name, ls, col in (("gt", "-", REF), ("icp", "--", C[0]), ("dr0.001", ":", C[1])):
        Sx = maps.sensor_poses(TRAJ[name], Tcv, T_ref=G[0])[:, :3, 3]
        a.plot(Sx[:, 0], Sx[:, 1], ls=ls, color=col, lw=1.8, label=MAIN[name])
    a.set_aspect("equal"); a.set_xlabel("x (m)")
zx, zy = route[pB, 0].mean() + np.r_[-45, 45], route[pB, 1].mean() + np.r_[-30, 24]
ax[1].set_xlim(*zx); ax[1].set_ylim(*zy); ax[1].set_title("the box, enlarged")
ax[0].add_patch(plt.Rectangle((zx[0], zy[0]), 90, 54, fill=False, ec=REF, lw=1))
ax[0].set_ylabel("y (m)")
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
R.fig(f, "trajectories")

# Fig: map disagreement, LiDAR odometry and dead reckoning against ground truth
f, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for a, name in zip(ax, ("icp", "dr0.001")):
    g, e = band(MAPS["gt", V0].occupied(), V0), band(MAPS[name, V0].occupied(), V0)
    for keys, col, lab in ((np.setdiff1d(g, e), C[0], "ground truth only"), (np.setdiff1d(e, g), C[1], f"{MAIN[name]} only"),
                           (np.intersect1d(g, e), "#9e9e9e", "in both")):
        c = maps.centres(keys, V0)
        a.scatter(c[:, 0], c[:, 1], s=0.08, c=col, label=lab, rasterized=True)
    a.set_title(f"{MAIN[name]}: IoU {ROW[name, V0]['iou']:.2f}, ATE {STATS[name]['ate']:.2f} m")
    a.set_aspect("equal"); a.set_xlabel("x (m)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, markerscale=40, fontsize=8, frameon=False)
ax[0].set_ylabel("y (m)")
R.fig(f, "disagreement")

# Fig: where along the route the maps disagree
gtree = route[used, :2]
gidx = cKDTree(gtree)
f, ax = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)
for name, ls, col in (("icp", "--", C[0]), ("dr0.001", "-", C[1])):
    g, e = MAPS["gt", V0].occupied(), MAPS[name, V0].occupied()
    u = np.union1d(g, e)
    near = gidx.query(maps.centres(u, V0)[:, :2])[1]
    ing, ine = np.isin(u, g), np.isin(u, e)
    inter = np.bincount(near, ing & ine, len(used))
    union = np.bincount(near, np.ones(len(u)), len(used))
    ax[0].plot(L[used], inter / np.maximum(union, 1), ls=ls, color=col, label=MAIN[name])
    ax[1].plot(L, STATS[name]["e"], ls=ls, color=col)
for a in ax:
    a.axvspan(L[pB[0]], L[pB[-1]], color=C[2], alpha=0.15)
ax[0].text(L[pB[0]] + 5, 0.95, "revisit", fontsize=8, transform=ax[0].get_xaxis_transform())
ax[0].set_ylabel("local IoU")
ax[0].legend(loc="upper left", fontsize=8)
ax[1].set_ylabel("ATE per pose (m)")
ax[1].set_xlabel("distance along the stretch (m)")
R.fig(f, "route")

# Fig: the double wall at the revisit
f, ax = plt.subplots(1, 3, figsize=(11, 4), sharex=True, sharey=True)
win = 45.0
cx, cy = pivot[0], pivot[1]
for a, (mA_, mB_, title) in zip(ax, ((mA_gt, DW[0.0][2], "ground truth"),
                                     (mA_gt, DW[1.0][2], "ground truth, pass 2 turned by 1°"),
                                     (M2["dr0.001"]["mA"], M2["dr0.001"]["mB"], "dead reckoning"))):
    kA, kB = band(mA_.occupied(), VW), band(mB_.occupied(), VW)
    for keys, col, lab in ((np.setdiff1d(kA, kB), C[0], "first pass only"), (np.setdiff1d(kB, kA), C[1], "second pass only"),
                           (np.intersect1d(kA, kB), "#9e9e9e", "both passes")):
        c = maps.centres(keys, VW)
        c = c[(np.abs(c[:, 0] - cx) < win) & (np.abs(c[:, 1] - cy) < win)]
        a.scatter(c[:, 0], c[:, 1], s=0.3, c=col, label=lab, rasterized=True)
    a.set_title(title)
    a.set_aspect("equal"); a.set_xlabel("x (m)")
    a.plot([cx], [cy], marker="+", color=REF, ms=10)
ax[0].set_ylabel("y (m)")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, markerscale=12, fontsize=8, frameon=False)
R.fig(f, "double-wall")

# Fig: map error against trajectory error
f, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for name, mk in [(f"dr{s:g}", "o") for s in SIG] + [("icp", "s")]:
    r = ROW[name, V0]
    lab = "LiDAR odometry" if name == "icp" else f"dead reckoning, {np.degrees(float(name[2:])):.3f}°/frame"
    ax[0].plot(r["ate"], r["iou"], marker=mk, ls="none", label=lab, ms=7)
    ax[1].plot(r["ate"], r["chamfer"], marker=mk, ls="none", ms=7)
for a in ax:
    a.set_xscale("log"); a.minorticks_off(); a.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
ax[0].set_xlabel("ATE RMSE (m)"); ax[1].set_xlabel("ATE RMSE (m)")
ax[0].set_ylabel(f"occupied IoU at {V0} m"); ax[1].set_ylabel("Chamfer distance (m)")
ax[0].legend(fontsize=7, loc="upper right")
R.fig(f, "map-vs-ate")

# Interactive figure data and its images: source x voxel size
ojs = []
for (name, v), r in ROW.items():
    if name not in MAIN:
        continue
    t = f"{v:g}".replace(".", "")
    img = top_view(MAPS[name, v], v, EXT)
    f, a = plt.subplots(figsize=(5, 5.2))
    a.imshow(img, origin="lower", extent=EXT, cmap=CM, vmin=0, vmax=2, interpolation="nearest")
    a.set_title(f"{MAIN[name]}, {v} m voxels")
    a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
    fn = f"topview-{name.replace('.', '')}-{t}"
    R.fig(f, fn)
    ojs.append(dict(source=MAIN[name], voxel=v, iou=round(r["iou"], 4), chamfer=round(r["chamfer"], 4),
                    sparse_MB=round(r["mem_sparse"] / 1e6, 2), octree_MB=round(r["mem_octree"] / 1e6, 2),
                    dense_MB=round(r["mem_dense"] / 1e6, 1), occupied=r["occupied"], known=r["known"],
                    ate=round(r["ate"], 3), image=f"figures/{fn}.png"))
R.data("maps", ojs)

# Static fallback for the PDF: IoU of the two estimated maps, and memory of the ground-truth map, against voxel size
f, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for name, ls, mk_, col in (("icp", "--", "s", C[0]), ("dr0.001", ":", "o", C[1])):
    vs = [v for v in VOX if (name, v) in ROW]
    ax[0].plot(vs, [ROW[name, v]["iou"] for v in vs], ls=ls, marker=mk_, color=col, label=MAIN[name])
for key, ls, mk_, col, lab in (("mem_dense", "-", "^", REF, "dense array"), ("mem_octree", "--", "s", C[2], "pruned octree"),
                               ("mem_sparse", ":", "o", C[3], "sparse, observed voxels")):
    vs = [v for v in VOX if ("gt", v) in ROW]          # --smoke has one size
    ax[1].plot(vs, [ROW["gt", v][key] / 1e6 for v in vs], ls=ls, marker=mk_, color=col, label=lab)
ax[0].set_ylabel("IoU with the ground-truth map"); ax[0].set_ylim(0, 0.6)
ax[1].set_ylabel("memory (MB)"); ax[1].set_yscale("log")
for a in ax:
    a.set_xlabel("voxel size (m)"); a.set_xticks(VOX); a.legend()
R.fig(f, "iou-memory")

# Video: the ground-truth map being built, top view
from matplotlib.animation import FFMpegWriter
fv, av = plt.subplots(figsize=(6.4, 6.4))
im = av.imshow(np.zeros((10, 10)), origin="lower", extent=EXT, cmap=CM, vmin=0, vmax=2, interpolation="nearest")
pt, = av.plot([], [], marker="o", color=C[1], ms=5)
av.set_aspect("equal"); av.set_xlabel("x (m)"); av.set_ylabel("y (m)")
writer = FFMpegWriter(fps=12, bitrate=1500)
with writer.saving(fv, str(R.out("media") / "map-building.mp4"), dpi=100):
    def snap(m, n, k):
        if n % (1 if SMOKE else 2) == 0:
            im.set_data(top_view(m, V0, EXT))
            pt.set_data([route[k, 0]], [route[k, 1]])
            av.set_title(f"frame {frames[k]}, {L[k]:.0f} m driven")
            writer.grab_frame()
    build(G, V0, snapshot=snap)
plt.close(fv)
R["video_MB"] = f"{(HERE / 'media' / 'map-building.mp4').stat().st_size / 1e6:.1f}"

POOL.close()
R["runtime_s"] = f"{time.time() - t_start:.0f}"
R.write()
