"""Chapter 10 lab: stereo VO on KITTI 00 and EuRoC V2_01, monocular VO on KITTI 00, scored with chapter 02's metrics
against ground truth and against ORB-SLAM3 [R] run by run_orbslam3.py in the same configuration (loop closure off).

Pre-registration, written 2026-12-17 before the first full run of this script and before any full-run ORB-SLAM3
score was computed (only the ORB-SLAM3 smoke runs on 300 frames had been scored, as a smoke test of the runner).

Milestone M1 is reached when both hold:
  M1a KITTI 00, course stereo VO: the devkit's mean translation error over all segments is at most 2.0 % and at most
      3 times that of the median ORB-SLAM3 stereo run (loop closure off).
  M1b EuRoC V2_01, course stereo VO: SE(3)-aligned ATE RMSE over the ground-truth span at most 3 times that of the
      median ORB-SLAM3 stereo run (loop closure off).
  Seen before this was written: prototype runs of the course VO on KITTI frames 0 to 999 (t_err 1.3 to 2.5 % across
  settings) and on all of EuRoC V2_01 (ATE 0.58 m, 0.085 m up to frame 2150, where the vehicle lands on a mattress).

Answerability (before the checks): KITTI's ground truth has a per-step error of about 1.3 cm and 17 mdeg (chapter 25,
three-cornered hat) and is inconsistent by up to about 2 m between revisits a kilometre or more apart (chapter 25 C8),
so its own segment error is at most about 0.2 % (2 m over 1 km); frames 0 to 13 are a constant-velocity stretch
(chapter 24, up to about 1.2 m too long over the first 100 m) and 346 to 360 an interpolation (chapter 25). M1a
compares 2 % and a factor 3 against a reference near 1 %: both are an order of magnitude above the 0.2 % floor.
EuRoC's Vicon ground truth is good to millimetres (chapter 35 found clock offsets matter at the 10 mm level); M1b
compares decimetres. Segment errors are also reported without the segments that touch frames 0 to 13 or 346 to 360.

Development and held-out data. The settings of slamfoundry.vo (keyframe rule, local map, depth limit) were chosen on KITTI
00 frames 0 to 999. Claims about which setting is better (K1, D1, S2) are tested only on segments starting at
frame 1000 or later. EuRoC was used while debugging (row offset, velocity reset), so it is not held out.

Smoke (--smoke: KITTI and EuRoC frames 0 to 299, as the ORB-SLAM3 smoke runs; same code, settings and checks, with
"held-out" meaning segments from frame 100) passes when every
check below passes on its subset; the ones with independent known answers are V1 (Velodyne), V2 (scipy), V3 (the
KITTI devkit) and V5 (ground truth).

Checks:
  V1 stereo initialisation: on KITTI frames spread over the run (3 in smoke, 10 full), the median disparity of the
     course's stereo matches minus the Velodyne disparity f b / z_velo (nearest projected lidar point within 1 px)
     is within +-0.25 px, and the median depth ratio within 1 +- 0.02
  V2 robust Gauss-Newton (refine_pose, 10 iterations, as run) equals scipy.optimize.least_squares with the Huber
     loss on the per-point whitened norms, on 5 (smoke) or 20 frames: 1e-4 m and 1e-3 deg
  V3 slamfoundry's KITTI segment metric equals the devkit's on the course stereo trajectory: same segment count, mean
     t_err and r_err within 1e-4 relative
  V3b (post hoc, added after V3 failed in full run 1) the same against the means the devkit prints, which are not
     rounded to the six decimals of its output file
  V4 accounting: one finite pose per frame, rotations orthonormal to 1e-9; ORB-SLAM3 files finite
  V5 KITTI frames 14 onward: median one-frame RPE below 0.05 m and 0.1 deg
  V6 KITTI rectification: the measured stereo row offset is below 0.2 px
  W1 no Python warning in any VO run
  R1 every ORB-SLAM3 stereo run (KITTI, EuRoC) pairs at least 95 % of the frames (KITTI) or of the ground-truth span
     (EuRoC) in its largest map
  M1a, M1b as above
  K1 held-out segments: frame-to-frame tracking (every frame a keyframe, a one-keyframe map) has a larger mean
     t_err than the main configuration
  D1 held-out segments: t_err with stereo depth capped at 20 m > capped at 40 m > uncapped
  S1 the parallax gate of a monocular keyframe biases depth: for true parallax 1.0, 1.1, 1.3 deg and 1 px noise, the
     median depth ratio of synthetic points kept by triangulate_pair's 1 deg gate equals the prediction
     theta / median(theta_hat | theta_hat >= 1 deg), theta_hat ~ N(theta, (sqrt(2) sigma / f)^2), within 0.01
  S2 held-out monocular segments: the scale shrinks faster per 100 m with the 1 deg gate than with 0.25 deg
Run: python chapters/10-visual-odometry/validate.py [--smoke]   (needs run_orbslam3.py's outputs)
"""
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import truncnorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import camera as cam, datasets, features as ft, lie, pose, repro, vo
from slamfoundry import eval as ev

R = Results(__file__)
HERE = Path(__file__).resolve().parent
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
F_PX, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TG = datasets.kitti_poses("00")
TT = datasets.kitti_times("00")
NK = 300 if SMOKE else len(TG)                            # the ORB-SLAM3 smoke runs have 300 frames
NE = 300 if SMOKE else None
V0, V1_ = (100, 300) if SMOKE else (1000, 1300)          # frames drawn in the video
HELD = 100 if SMOKE else 1000                              # held-out segments start here
ORB = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs" / ("ch10_smoke" if SMOKE else "ch10")
TG = TG[:NK]


def kitti_frames(i0, i1, right=True):
    for i in range(i0, i1):
        L = cv2.imread(str(KD / "image_0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        yield (L, cv2.imread(str(KD / "image_1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)) if right else L


def euroc_setup():
    maps, Ke, be, T_Br = vo.euroc_rectify()
    t, files, T_RC0, ok = ft.euroc_camera_poses()
    T_C0r = pose.inv_T(datasets.yaml_T(datasets.euroc_dir() / "cam0" / "sensor.yaml")) @ T_Br
    n = len(files) if NE is None else NE
    return maps, Ke, be, t[:n], files[:n], T_RC0[:n] @ T_C0r, T_RC0[:n], ok[:n]


def euroc_frames(maps, files):
    for f in files:
        L, Rr = cv2.imread(str(f), 0), cv2.imread(str(f).replace("cam0", "cam1"), 0)
        yield cv2.remap(L, *maps[0], cv2.INTER_LINEAR), cv2.remap(Rr, *maps[1], cv2.INTER_LINEAR)


JOBS = {   # name: (kind, keyword arguments of slamfoundry.vo); st_main and mo_g1 are the chapter's configurations
    "st_main": ("kitti_stereo", {}),
    "st_f2f": ("kitti_stereo", {"rule": "every", "n_local": 1}),
    "st_kf1": ("kitti_stereo", {"n_local": 1}),
    "st_every": ("kitti_stereo", {"rule": "every"}),
    "st_z20": ("kitti_stereo", {"max_depth": 20.0}),
    "st_z40": ("kitti_stereo", {"max_depth": 40.0}),
    "eu_main": ("euroc_stereo", {"n": 1200}),
    "mo_g1": ("kitti_mono", {"min_parallax_deg": 1.0}),
    "mo_g025": ("kitti_mono", {"min_parallax_deg": 0.25}),
    "ex": ("kitti_exercise", {}),                                    # exercise.py's stretch, frames 1000 to 1299
}


def run_job(item):
    name, (kind, kw) = item
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = {}
        if kind == "kitti_stereo":
            trace = [] if name == "st_main" else None
            out["T"], out["st"] = vo.stereo_vo(kitti_frames(0, NK), K, B_M, trace=trace, **kw)
            if trace is not None:
                out["trace"] = trace[V0:V1_]
        elif kind == "kitti_exercise":
            out["T"], out["st"] = vo.stereo_vo(kitti_frames(1000, 1300), K, B_M)
        elif kind == "euroc_stereo":
            maps, Ke, be, _, files, _, _, _ = euroc_setup()
            out["T"], out["st"] = vo.stereo_vo(euroc_frames(maps, files), Ke, be, **kw)
        else:
            out["T"], out["seg"], out["st"] = vo.mono_vo(kitti_frames(0, NK, right=False), K, **kw)
    out["warnings"] = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    out["sec"] = time.time() - t0
    return name, out


print(f"running {len(JOBS)} VO jobs in parallel on {'smoke' if SMOKE else 'full'} data")
with mp.get_context("fork").Pool(len(JOBS)) as pool:
    RES = dict(pool.map(run_job, JOBS.items()))
for k, r in RES.items():
    print(f"  {k}: {r['sec']:.0f} s, warnings {len(r['warnings'])}")
R["run_minutes"] = f"{max(r['sec'] for r in RES.values()) / 60:.1f}"
R["n_kitti"], R["held_from"] = NK, HELD

# ---------------------------------------------------------------- V4, W1: accounting and warnings
acc = []
for k, r in RES.items():
    T = r["T"]
    good = np.isfinite(T).all((1, 2)) if k.startswith("mo") else np.ones(len(T), bool)
    orth = np.abs(np.einsum("nij,nkj->nik", T[good, :3, :3], T[good, :3, :3]) - np.eye(3)).max()
    n_exp = {"eu_main": len(RES["eu_main"]["T"]), "ex": 300}.get(k, NK)
    acc.append(len(T) == n_exp and np.isfinite(T[good]).all() and orth < 1e-9)
warn = sorted({w for r in RES.values() for w in r["warnings"]})
R.check("W1 no warnings in the VO runs", not warn, f"{len(warn)} distinct: {warn[:3]}")

# exercise.py's numbers: the same stretch, the same measurement
TX = datasets.kitti_poses("00")[1000:1300]
TX = np.linalg.inv(TX[0]) @ TX
rx, (etx, _) = ev.kitti_segment_errors(TX, RES["ex"]["T"]), ev.rpe(TX, RES["ex"]["T"], 1)
R["ex_kf"], R["ex_lost"], R["ex_segments"] = int(RES["ex"]["st"]["keyframe"].sum()), int(RES["ex"]["st"]["lost"].sum()), len(rx)
R["ex_terr"], R["ex_rerr"] = f"{100 * rx[:, 2].mean():.3f}", f"{np.degrees(rx[:, 3].mean()) * 100:.4f}"
R["ex_rpe1_mm"] = f"{1000 * np.median(etx):.2f}"

# ---------------------------------------------------------------- KITTI stereo: errors


def seg_rows(T_est, T_gt=TG):
    """KITTI segment rows (first frame, L, t_err, r_err) with the last frame of each segment appended."""
    rows = ev.kitti_segment_errors(T_gt, T_est)
    dist = ev.path_length(T_gt)
    last = np.array([np.nonzero(dist > dist[int(f)] + L)[0][0] for f, L in rows[:, :2]])
    return np.c_[rows, last]


def clean(rows):
    """Segments that touch neither ground-truth defect (frames 0 to 13, 346 to 360)."""
    return rows[(rows[:, 0] > 13) & ~((rows[:, 0] <= 360) & (rows[:, 4] >= 346))]


def held(rows):
    return rows[rows[:, 0] >= HELD]


def pct(rows):
    return 100 * rows[:, 2].mean() if len(rows) else np.nan


def degpm(rows):
    return np.degrees(rows[:, 3].mean()) * 100 if len(rows) else np.nan


T_main = RES["st_main"]["T"]
rows_main = seg_rows(T_main)
A_main, _ = ev.align(TG, T_main, "se3")
_, ate_main = ev.ate(TG, A_main)
et1, er1 = ev.rpe(TG[14:], T_main[14:], 1)
R.check("V5 one-frame RPE (frames 14 on)", np.median(et1) < 0.05 and np.degrees(np.median(er1)) < 0.1,
        f"{np.median(et1):.4f} m, {np.degrees(np.median(er1)):.4f} deg")
R.check("V6 KITTI row offset", abs(RES["st_main"]["st"]["row_offset"]) < 0.2, f"{RES['st_main']['st']['row_offset']:+.3f} px")
R["kitti_row_offset"] = f"{RES['st_main']['st']['row_offset']:+.2f}"
R["st_rpe1_m"], R["st_rpe1_deg"] = f"{np.median(et1):.3f}", f"{np.degrees(np.median(er1)):.3f}"
R["st_ate_m"] = f"{ate_main:.2f}"
R["st_kf"], R["st_lost"] = int(RES["st_main"]["st"]["keyframe"].sum()), int(RES["st_main"]["st"]["lost"].sum())
R["st_inl_med"] = int(np.median(RES["st_main"]["st"]["inliers"][1:]))
R["st_stereo_med"] = int(np.median(RES["st_main"]["st"]["stereo"][RES["st_main"]["st"]["keyframe"]]))
R["st_ms_per_frame"] = f"{1000 * RES['st_main']['sec'] / NK:.0f}"
R["path_km"] = f"{ev.path_length(TG)[-1] / 1000:.2f}"

# V3: the devkit on the course's trajectory
bin_ = HERE.parents[1] / "tools" / "kitti_devkit" / "kitti_eval"
if not bin_.exists():
    dk = os.environ["KITTI_DEVKIT"]
    subprocess.run(["g++", "-O2", "-w", f"-I{dk}", "-o", str(bin_), str(bin_.parent / "driver.cpp"), f"{dk}/matrix.cpp"],
                   check=True)


def devkit(T_est):
    with tempfile.TemporaryDirectory() as d:
        for nm, X in [("gt", TG), ("est", T_est)]:
            np.savetxt(f"{d}/{nm}.txt", X[:, :3, :].reshape(len(X), 12), fmt="%.9e")
        out = subprocess.run([str(bin_), f"{d}/gt.txt", f"{d}/est.txt", f"{d}/err.txt"], check=True,
                             capture_output=True, text=True).stdout
        return np.loadtxt(f"{d}/err.txt", ndmin=2), out       # rows: first_frame r_err t_err len speed


dev, dev_out = devkit(T_main)
rel_t = abs(dev[:, 2].mean() / rows_main[:, 2].mean() - 1)
rel_r = abs(dev[:, 1].mean() / rows_main[:, 3].mean() - 1)
R.check("V3 KITTI metric equals the devkit", len(dev) == len(rows_main) and rel_t < 1e-4 and rel_r < 1e-4,
        f"{len(rows_main)} vs {len(dev)} segments, relative difference t {rel_t:.1e}, r {rel_r:.1e}")
# V3b (post hoc, after V3 failed on r_err by 1.1e-4): the devkit writes r_err (about 5e-5 rad/m) with six decimals,
# so its file alone differs from its own in-memory mean by about 1e-4; compare with the mean it prints instead
r_mem = float(dev_out.split("mean r_err")[1]); t_mem = float(dev_out.split("mean t_err")[1].split(",")[0])
rel_rm, rel_tm = abs(r_mem / rows_main[:, 3].mean() - 1), abs(t_mem / rows_main[:, 2].mean() - 1)
R.check("V3b (post hoc) KITTI metric equals the devkit's in-memory means", rel_rm < 1e-4 and rel_tm < 1e-4,
        f"relative difference t {rel_tm:.1e}, r {rel_rm:.1e}; devkit file against its own means: r "
        f"{abs(dev[:, 1].mean() / r_mem - 1):.1e}")
R["v3_rel_r"], R["v3b_rel_r"] = f"{rel_r:.1e}", f"{rel_rm:.1e}"
R["v3_file_rel_r"] = f"{abs(dev[:, 1].mean() / r_mem - 1):.1e}"
R["st_terr"], R["st_rerr"] = f"{100 * dev[:, 2].mean():.2f}", f"{np.degrees(dev[:, 1].mean()) * 100:.2f}"
R["st_terr_clean"], R["st_terr_held"] = f"{pct(clean(rows_main)):.2f}", f"{pct(held(rows_main)):.2f}"
R["st_rerr_held"] = f"{degpm(held(rows_main)):.2f}"
R["n_segments"], R["n_segments_clean"] = len(rows_main), len(clean(rows_main))
R["st_terr_defect"] = f"{pct(rows_main[(rows_main[:, 0] <= 13) | ((rows_main[:, 0] <= 360) & (rows_main[:, 4] >= 346))]):.2f}"

# ---------------------------------------------------------------- ORB-SLAM3 runs


def read_orb(path):
    """ORB-SLAM3 f_traj.txt; repeated rows (a frame not tracked repeats the last pose, chapter 35 ledger) dropped."""
    t, T = repro.read_orbslam3_euroc(path)
    _, first = np.unique(t, return_index=True)
    return t[first], T[first]


def orb_runs(config):
    out = []
    for d in sorted((ORB / config).glob("run_*")):
        if (d / "f_traj.txt").exists() and json.loads((d / "meta.json").read_text())["exit"] == 0:
            t, T = read_orb(d / "f_traj.txt")
            maps = [l for l in (d / "log.txt").read_text().splitlines() if "maps in the atlas" in l]
            out.append({"t": t, "T": T, "dir": d.name, "maps": maps[-1].split()[2] if maps else "?"})
    return out


def kitti_fill(t, T):
    """An ORB-SLAM3 KITTI trajectory on all frames: pair by time; a frame with no pose keeps the previous one.
    Returns (N, 4, 4) and the share of frames that had a pose."""
    i_ref, i_est = ev.associate(TT[:NK], t, 0.01)
    out = np.full((NK, 4, 4), np.nan)
    out[i_ref] = T[i_est]
    for i in range(NK):
        if np.isnan(out[i]).any():
            out[i] = out[i - 1] if i else np.eye(4)
    return out, len(i_ref) / NK


orb_st = orb_runs("kitti_stereo")
orb_lc = orb_runs("kitti_stereo_lc")
orb_mo = orb_runs("kitti_mono")
orb_eu = orb_runs("euroc_stereo")
acc.append(all(np.isfinite(r["T"]).all() for r in orb_st + orb_lc + orb_mo + orb_eu))
R.check("V4 accounting", all(acc), f"{sum(acc)} of {len(acc)} trajectories pass")

orb_terr, orb_cov, orb_rows = [], [], []
for r in orb_st:
    Tf, cov = kitti_fill(r["t"], r["T"])
    rows = seg_rows(Tf)
    orb_terr.append(pct(rows)); orb_cov.append(cov); orb_rows.append(rows)
    r["Tf"] = Tf
k_med = int(np.argsort(orb_terr)[len(orb_terr) // 2])
R["orb_st_terr"] = f"{np.median(orb_terr):.2f}"
R["orb_st_terr_runs"] = ", ".join(f"{x:.2f}" for x in orb_terr)
R["orb_st_rerr"] = f"{degpm(orb_rows[k_med]):.2f}"
R["orb_st_terr_clean"], R["orb_st_terr_held"] = f"{pct(clean(orb_rows[k_med])):.2f}", f"{pct(held(orb_rows[k_med])):.2f}"
R["orb_st_ate_m"] = f"{ev.ate(TG, ev.align(TG, orb_st[k_med]['Tf'], 'se3')[0])[1]:.2f}"
R["orb_st_cov"] = f"{100 * min(orb_cov):.1f}"
if orb_lc:
    Tf, _ = kitti_fill(orb_lc[0]["t"], orb_lc[0]["T"])
    R["orb_lc_terr"] = f"{pct(seg_rows(Tf)):.2f}"
    R["orb_lc_ate_m"] = f"{ev.ate(TG, ev.align(TG, Tf, 'se3')[0])[1]:.2f}"

# EuRoC: the course's run and ORB-SLAM3's
_, Ke, be, te, _, TgE, TgE0, okE = euroc_setup()
T_eu = RES["eu_main"]["T"]
A_eu, _ = ev.align(TgE[okE], T_eu[okE], "se3")
e_eu, ate_eu = ev.ate(TgE[okE], A_eu)
R["eu_ate_m"] = f"{ate_eu:.3f}"
R["eu_path_m"] = f"{ev.path_length(TgE[okE])[-1]:.1f}"
R["eu_lost"] = int(RES["eu_main"]["st"]["lost"].sum())
lost_e = np.flatnonzero(RES["eu_main"]["st"]["lost"])
R["eu_first_lost"] = int(lost_e[0]) if len(lost_e) else -1
pre = okE.copy()
if len(lost_e):
    pre[lost_e[0]:] = False
R["eu_ate_prelost_m"] = f"{ev.ate(TgE[pre], ev.align(TgE[pre], T_eu[pre], 'se3')[0])[1]:.3f}"
R["eu_row_offset"] = f"{RES['eu_main']['st']['row_offset']:+.2f}"
R["eu_baseline_m"] = f"{be:.4f}"
d20 = 20                                                   # 1 s at 20 Hz
etE, erE = ev.rpe(TgE[okE], T_eu[okE], d20)
R["eu_rpe_m"], R["eu_rpe_deg"] = f"{np.median(etE):.3f}", f"{np.degrees(np.median(erE)):.2f}"
orb_eu_ate, orb_eu_cov, orb_eu_rpe = [], [], []
for r in orb_eu:
    s = repro.score(te[okE], TgE[okE], r["t"] * 1.0, r["T"], "se3", max_dt=0.005)
    orb_eu_ate.append(s["ate"]); orb_eu_cov.append(s["pairs"] / okE.sum())
    i, j = s["i_gt"], s["i_est"]
    for G in (TgE[okE], TgE0[okE]):                       # rectified or raw left camera: whichever the file is in
        a, b_ = ev.rpe(G[i], r["T"][j], d20)
        orb_eu_rpe.append((np.median(a), np.degrees(np.median(b_))))
R["orb_eu_ate_m"] = f"{np.median(orb_eu_ate):.3f}"
R["orb_eu_ate_runs"] = ", ".join(f"{x:.3f}" for x in orb_eu_ate)
R["orb_eu_cov"] = f"{100 * min(orb_eu_cov):.1f}"
R["orb_eu_rpe_deg"] = f"{min(x[1] for x in orb_eu_rpe):.2f}"
R.check("R1 ORB-SLAM3 stereo coverage", min(orb_cov) >= 0.95 and min(orb_eu_cov) >= 0.95,
        f"KITTI {100 * min(orb_cov):.1f} %, EuRoC {100 * min(orb_eu_cov):.1f} % (smallest run)")

# M1
m1a = float(R.values["st_terr"]) <= 2.0 and float(R.values["st_terr"]) <= 3 * float(R.values["orb_st_terr"])
m1b = ate_eu <= 3 * np.median(orb_eu_ate)
R["m1a_ratio"] = f"{float(R.values['st_terr']) / float(R.values['orb_st_terr']):.1f}"
R["m1b_ratio"] = f"{ate_eu / np.median(orb_eu_ate):.1f}"
R.check("M1a KITTI stereo", m1a, f"course {R.values['st_terr']} %, ORB-SLAM3 median {R.values['orb_st_terr']} % "
        f"(ratio {R.values['m1a_ratio']}); limits 2.0 % and 3x")
R.check("M1b EuRoC stereo", m1b, f"course {ate_eu:.3f} m, ORB-SLAM3 median {np.median(orb_eu_ate):.3f} m "
        f"(ratio {R.values['m1b_ratio']}); limit 3x")
R["m1"] = "reached" if m1a and m1b else "not reached"

# ---------------------------------------------------------------- V1: stereo depth against the Velodyne
fr = [100, 200, 280] if SMOKE else list(np.linspace(100, 4400, 10).astype(int))
dd, zr = [], []
for i in fr:
    L, Rr = next(kitti_frames(i, i + 1))
    p, d, _ = vo.orb_features(L)
    iL, z, disp = vo.stereo(p, d, L, Rr, F_PX, B_M, 2000, F_PX * B_M, RES["st_main"]["st"]["row_offset"])
    Xv = datasets.kitti_velodyne(i)[:, :3]
    Xc = Xv @ CAL["T_cam0_velo"][:3, :3].T + CAL["T_cam0_velo"][:3, 3]
    Xc = Xc[Xc[:, 2] > 1.0]
    uv = Xc[:, :2] / Xc[:, 2:] * F_PX + K[:2, 2]
    dist, j = cKDTree(uv).query(p[iL], distance_upper_bound=1.0)
    ok = np.isfinite(dist)
    dd += list(disp[ok] - F_PX * B_M / Xc[j[ok], 2])
    zr += list(z[ok] / Xc[j[ok], 2])
dd, zr = np.array(dd), np.array(zr)
R.check("V1 stereo against the Velodyne", abs(np.median(dd)) <= 0.25 and abs(np.median(zr) - 1) <= 0.02,
        f"{len(dd)} points on {len(fr)} frames: median disparity difference {np.median(dd):+.3f} px, "
        f"depth ratio {np.median(zr):.4f}")
R["v1_n"], R["v1_dd"], R["v1_zr"] = len(dd), f"{np.median(dd):+.2f}", f"{np.median(zr):.3f}"
R["v1_spread_px"] = f"{1.4826 * np.median(np.abs(dd - np.median(dd))):.2f}"

# ---------------------------------------------------------------- V2: the robust refinement against scipy
fr2 = list(range(50, 300, 50)) if SMOKE else list(np.linspace(50, 4500, 20).astype(int))
worst_t = worst_r = 0.0
rng = np.random.default_rng(0)
for i in fr2:
    L, Rr = next(kitti_frames(i, i + 1))
    L2, _ = next(kitti_frames(i + 1, i + 2))
    p, d, oc = vo.orb_features(L)
    iL, z, _ = vo.stereo(p, d, L, Rr, F_PX, B_M, 2000, F_PX * B_M)
    X = vo.backproject(p[iL], z, K)
    p2, d2, oc2 = vo.orb_features(L2)
    a, c = vo.match(d[iL], d2, None, 50, 0.8)
    T0, inl = vo.pnp_ransac(X[a], p2[c], K)
    Xa, ua, sa = X[a][inl], p2[c][inl], 1.2 ** oc2[c][inl]
    T_gn, _ = vo.refine_pose(T0, Xa, ua, K, sa)

    def res(x):
        T = T0 @ lie.exp_se3(x)
        return np.linalg.norm(vo.PnP(Xa, ua, K, sa).residual(T), axis=1)
    sol = least_squares(res, np.zeros(6), loss="huber", f_scale=2.0, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    T_sp = T0 @ lie.exp_se3(sol.x)
    worst_t = max(worst_t, np.linalg.norm(T_gn[:3, 3] - T_sp[:3, 3]))
    worst_r = max(worst_r, np.degrees(pose.rotation_angle(T_gn[:3, :3].T @ T_sp[:3, :3])))
R.check("V2 robust Gauss-Newton equals scipy", worst_t < 1e-4 and worst_r < 1e-3,
        f"{len(fr2)} frames, largest difference {worst_t:.1e} m, {worst_r:.1e} deg")
R["v2_dt"], R["v2_dr"] = f"{worst_t:.0e}", f"{worst_r:.0e}"

# ---------------------------------------------------------------- K1, D1: keyframes, local map, depth limit
var = {}
for k in ("st_main", "st_f2f", "st_kf1", "st_every", "st_z20", "st_z40"):
    rows = rows_main if k == "st_main" else seg_rows(RES[k]["T"])
    var[k] = rows
    R[f"{k}_terr"], R[f"{k}_terr_held"] = f"{pct(rows):.2f}", f"{pct(held(rows)):.2f}"
    R[f"{k}_rerr_held"] = f"{degpm(held(rows)):.2f}"
    R[f"{k}_kf"] = int(RES[k]["st"]["keyframe"].sum())
    R[f"{k}_rpe1_deg"] = f"{np.degrees(np.median(ev.rpe(TG[14:], RES[k]['T'][14:], 1)[1])):.3f}"
h = {k: pct(held(v)) for k, v in var.items()}
R.check("K1 frame-to-frame drifts more (held-out)", h["st_f2f"] > h["st_main"],
        f"frame-to-frame {h['st_f2f']:.2f} %, main {h['st_main']:.2f} %")
R.check("D1 capping stereo depth costs accuracy (held-out)", h["st_z20"] > h["st_z40"] > h["st_main"],
        f"20 m {h['st_z20']:.2f} %, 40 m {h['st_z40']:.2f} %, uncapped {h['st_main']:.2f} %")

# ---------------------------------------------------------------- S1: the parallax gate's bias, derived and simulated
sig_px, gate = 1.0, 1.0
sig_th = np.degrees(np.sqrt(2) * sig_px / F_PX)
s1_rows = []
for th in (1.0, 1.1, 1.3):
    a = (gate - th) / sig_th
    pred = th / truncnorm.median(a, np.inf, loc=th, scale=sig_th)
    z = 20.0
    bx = z * np.tan(np.radians(th))                       # sideways baseline that gives parallax th at depth z
    n = 20000
    Xp = np.c_[rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n), np.full(n, z)]
    T2 = pose.make_T(np.eye(3), np.array([bx, 0, 0]))
    u1 = Xp[:, :2] / Xp[:, 2:] * F_PX + K[:2, 2] + rng.normal(0, sig_px, (n, 2))
    X2 = Xp - T2[:3, 3]
    u2 = X2[:, :2] / X2[:, 2:] * F_PX + K[:2, 2] + rng.normal(0, sig_px, (n, 2))
    Xw, kept = vo.triangulate_pair(np.eye(4), T2, u1, u2, K, gate, max_err=10.0)
    sim = np.median(Xw[:, 2] / Xp[kept, 2])
    s1_rows.append((th, pred, sim, kept.mean()))
R.check("S1 parallax gate bias: derivation equals simulation", all(abs(p_ - s_) < 0.01 for _, p_, s_, _ in s1_rows),
        "; ".join(f"{t:.1f} deg: predicted {p_:.3f}, simulated {s_:.3f}, kept {100 * k:.0f} %" for t, p_, s_, k in s1_rows))
for t_, p_, s_, k_ in s1_rows:
    tag = f"{t_:.1f}".replace(".", "p")
    R[f"s1_pred_{tag}"], R[f"s1_sim_{tag}"], R[f"s1_kept_{tag}"] = f"{p_:.3f}", f"{s_:.3f}", f"{100 * k_:.0f}"
R["s1_sig_th_deg"] = f"{sig_th:.3f}"

# ---------------------------------------------------------------- monocular: segments, scale against distance
heading = np.degrees(np.unwrap(np.arctan2(TG[:, 0, 2], TG[:, 2, 2])))
dist = ev.path_length(TG)


def straight_mask(win=50.0, max_turn=3.0):
    """Frames whose +-win/2 m neighbourhood turns by less than max_turn degrees (ground-truth heading)."""
    out = np.zeros(NK, bool)
    for i in range(NK):
        j = (dist >= dist[i] - win / 2) & (dist <= dist[i] + win / 2)
        out[i] = np.ptp(heading[j]) < max_turn
    return out


STRAIGHT = straight_mask()


def scale_curve(T, frames, win=20.0):
    """Ratio of estimated to true distance over windows of win m of true path, from frame index array `frames`
    (one segment, increasing). Returns frame at window end, true distance from the segment start, ratio."""
    out = []
    k0 = 0
    for k in range(1, len(frames)):
        if dist[frames[k]] - dist[frames[k0]] >= win:
            est = np.linalg.norm(np.diff(T[frames[k0:k + 1], :3, 3], axis=0), axis=1).sum()
            out.append((frames[k], dist[frames[k]] - dist[frames[0]], est / (dist[frames[k]] - dist[frames[k0]])))
            k0 = k
    return np.array(out).reshape(-1, 3)


def mono_summary(name, T, seg):
    segs = []
    for s in range(seg.max() + 1):
        fr_ = np.flatnonzero(seg == s)
        fr_ = fr_[fr_ > 13]                                  # the ground truth's first 14 frames are not usable
        if len(fr_) < 30 or dist[fr_[-1]] - dist[fr_[0]] < 100:
            continue
        c = scale_curve(T, fr_)
        if len(c) < 3:
            continue
        ls = np.log(c[:, 2] / c[0, 2])
        slope = np.polyfit(c[:, 1], ls, 1)[0] * 100         # change of log scale per 100 m
        A, (cs, _, _) = ev.align(TG[fr_], T[fr_], "sim3")
        segs.append({"seg": s, "first": int(fr_[0]), "last": int(fr_[-1]), "m": dist[fr_[-1]] - dist[fr_[0]],
                     "curve": c, "slope": slope, "ate": ev.ate(TG[fr_], A)[1], "aligned": A, "frames": fr_,
                     "straight": STRAIGHT[c[:, 0].astype(int)]})
    return segs


mono = {k: mono_summary(k, RES[k]["T"], RES[k]["seg"]) for k in ("mo_g1", "mo_g025")}
for k, segs in mono.items():
    seg = RES[k]["seg"]
    R[f"{k}_segments"] = int(seg.max() + 1)
    R[f"{k}_tracked_pct"] = f"{100 * (seg >= 0).mean():.0f}"
    longest = max(segs, key=lambda s: s["m"]) if segs else None
    R[f"{k}_longest_m"] = f"{longest['m']:.0f}" if longest else "0"
    R[f"{k}_longest_ate"] = f"{longest['ate']:.1f}" if longest else "nan"
    R[f"{k}_longest_frames"] = f"{longest['first']} to {longest['last']}" if longest else ""
    w = [s for s in segs if s["first"] >= HELD]
    R[f"{k}_slope_held"] = f"{np.median([s['slope'] for s in w]):.2f}" if w else "nan"
    R[f"{k}_n_held"] = len(w)
    allc = [s for s in segs]
    if allc:
        # per-window change of log scale on straight and on turning windows, pooled over segments
        st_, tu_ = [], []
        for s in allc:
            dl = np.diff(np.log(s["curve"][:, 2]))
            st_ += list(dl[s["straight"][1:]]); tu_ += list(dl[~s["straight"][1:]])
        R[f"{k}_dlog_straight"] = f"{100 * np.mean(st_):.1f}" if st_ else "nan"
        R[f"{k}_dlog_turn"] = f"{100 * np.mean(tu_):.1f}" if tu_ else "nan"
        R[f"{k}_n_win_straight"], R[f"{k}_n_win_turn"] = len(st_), len(tu_)
g1, g025 = float(R.values["mo_g1_slope_held"]), float(R.values["mo_g025_slope_held"])
R.check("S2 the 1 deg gate shrinks the scale faster (held-out)", np.isfinite(g1) and np.isfinite(g025) and g1 < g025,
        f"median change of log scale per 100 m: gate 1 deg {g1:+.2f}, gate 0.25 deg {g025:+.2f}")
R["straight_pct"] = f"{100 * STRAIGHT.mean():.0f}"

# ORB-SLAM3 monocular: its largest map, Sim(3)
orb_mo_s = []
for r in orb_mo:
    i_ref, i_est = ev.associate(TT[:NK], r["t"], 0.01)
    keep = i_ref > 13
    i_ref, i_est = i_ref[keep], i_est[keep]
    if len(i_ref) < 30:
        continue
    A, (cs, _, _) = ev.align(TG[i_ref], r["T"][i_est], "sim3")
    Tfull = np.full((NK, 4, 4), np.nan); Tfull[i_ref] = r["T"][i_est]
    c = scale_curve(Tfull, i_ref)
    orb_mo_s.append({"ate": ev.ate(TG[i_ref], A)[1], "cov": len(i_ref) / NK, "curve": c, "aligned": A,
                     "frames": i_ref, "maps": r["maps"]})
if orb_mo_s:
    k_mo = int(np.argsort([s["ate"] for s in orb_mo_s])[len(orb_mo_s) // 2])
    R["orb_mo_ate_m"] = f"{orb_mo_s[k_mo]['ate']:.1f}"
    R["orb_mo_cov"] = f"{100 * orb_mo_s[k_mo]['cov']:.0f}"
    R["orb_mo_maps"] = orb_mo_s[k_mo]["maps"]
    c = orb_mo_s[k_mo]["curve"]
    R["orb_mo_scale_range"] = f"{c[:, 2].min() / c[0, 2]:.2f} to {c[:, 2].max() / c[0, 2]:.2f}"

# ---------------------------------------------------------------- figures
xz = lambda T: (T[:, 0, 3], T[:, 2, 3])
A_orb = ev.align(TG, orb_st[k_med]["Tf"], "se3")[0]
f, ax = plt.subplots(1, 2, figsize=(10, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax[0].plot(*xz(TG), color=REF, lw=2.2, label="ground truth")
ax[0].plot(*xz(A_main), color=C[0], label=f"course stereo VO ({R.values['st_terr']} %)")
ax[0].plot(*xz(A_orb), color=C[1], ls="--", label=f"ORB-SLAM3 stereo, no loops ({R.values['orb_st_terr']} %)")
ax[0].set(xlabel="x (m)", ylabel="z (m)", title="KITTI 00, SE(3) aligned", aspect="equal")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8)
ax[1].plot(TgE[okE, 0, 3], TgE[okE, 1, 3], color=REF, lw=2.2, label="Vicon")
ax[1].plot(A_eu[:, 0, 3], A_eu[:, 1, 3], color=C[0], label=f"course stereo VO ({ate_eu:.2f} m)")
ax[1].set(xlabel="x (m)", ylabel="y (m)", title="EuRoC V2_01, SE(3) aligned", aspect="equal")
if len(lost_e):
    j = lost_e[0]
    ax[1].annotate("tracking lost on landing", xy=(A_eu[min(j, len(A_eu) - 1), 0, 3], A_eu[min(j, len(A_eu) - 1), 1, 3]),
                   xytext=(0.27, 0.62), textcoords="axes fraction", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8)
R.fig(f, "trajectories")

Ls = np.arange(100, 900, 100)
curve = lambda rows: [100 * rows[rows[:, 1] == L, 2].mean() if (rows[:, 1] == L).any() else np.nan for L in Ls]
f, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for k, lab, ls in (("st_f2f", "frame to frame (every frame, map of 1 keyframe)", ":"),
                   ("st_kf1", "keyframes (ratio 0.7), map of 1 keyframe", "-."),
                   ("st_every", "every frame, map of 30 keyframes", "--"),
                   ("st_main", "keyframes (ratio 0.7), map of 30 keyframes", "-")):
    ax[0].plot(Ls, curve(held(var[k])), ls=ls, marker="o", ms=3, label=f"{lab}: {R.values[k + '_kf']} keyframes")
ax[0].plot(Ls, curve(held(orb_rows[k_med])), color=REF, marker="s", ms=3, label="ORB-SLAM3 stereo, no loops")
ax[0].set(xlabel="segment length (m)", ylabel="translation error (%)", title="keyframes and local map (held-out)")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8)
for k, lab, ls in (("st_z20", "depth capped at 20 m", ":"), ("st_z40", "capped at 40 m", "--"),
                   ("st_main", "disparity of at least 1 px (386 m)", "-")):
    ax[1].plot(Ls, curve(held(var[k])), ls=ls, marker="o", ms=3, label=lab)
ax[1].set(xlabel="segment length (m)", title="stereo depth limit (held-out)")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8)
R.fig(f, "segment-errors")

f, ax = plt.subplots(figsize=(10.5, 3.8), layout="constrained")
y0, y1 = 0.02, 5
for k, lab, col, ls in (("mo_g1", "course mono, 1° gate", C[0], "-"), ("mo_g025", "course mono, 0.25° gate", C[2], "--")):
    for j, s in enumerate(mono[k]):
        c = s["curve"]
        ax.plot(dist[c[:, 0].astype(int)] / 1000, c[:, 2] / c[0, 2], color=col, ls=ls, lw=1.3,
                label=lab if j == 0 else None)
if orb_mo_s:
    c = orb_mo_s[k_mo]["curve"]
    ax.plot(dist[c[:, 0].astype(int)] / 1000, c[:, 2] / c[0, 2], color=REF, lw=1.3, label="ORB-SLAM3 mono, no loops")
on = np.flatnonzero(np.diff(np.r_[0, STRAIGHT.astype(int), 0]))
for a, b_ in zip(on[::2], on[1::2]):
    ax.axvspan(dist[a] / 1000, dist[b_ - 1] / 1000, color="#e9eef5", lw=0, zorder=0)
ax.set(yscale="log", ylim=(y0, y1), xlabel="distance along KITTI 00 (km)", ylabel="scale / scale at segment start",
       title="monocular scale along KITTI 00 (shaded: straight road)")
ax.axhline(1, color="#999999", lw=0.8)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
R.fig(f, "mono-scale")

f, ax = plt.subplots(figsize=(5.2, 3.4))
ths = np.linspace(0.15, 2.0, 186)
for g_, ls in ((1.0, "-"), (0.25, "--")):
    pr = [t / truncnorm.median((g_ - t) / sig_th, np.inf, loc=t, scale=sig_th) for t in ths]
    ax.plot(ths, pr, ls=ls, color=C[0], label=f"predicted, gate {g_}°")
ax.plot([r[0] for r in s1_rows], [r[2] for r in s1_rows], "o", color=C[1], label="simulated, gate 1°")
ax.axhline(1, color="#999999", lw=0.8)
ax.set(xlabel="true parallax (deg)", ylabel="median depth / true depth", title="the parallax gate shortens depths")
ax.legend(fontsize=8)
R.fig(f, "parallax-bias")

# ---------------------------------------------------------------- interactive data
step = 5 if not SMOKE else 2
meth = {"ground truth": TG, "course stereo VO": A_main, "ORB-SLAM3 stereo (no loops)": A_orb}
if orb_lc:
    meth["ORB-SLAM3 stereo (loops on)"] = ev.align(TG, kitti_fill(orb_lc[0]["t"], orb_lc[0]["T"])[0], "se3")[0]
lg = max(mono["mo_g1"], key=lambda s: s["m"]) if mono["mo_g1"] else None
traj = [{"method": k, "x": np.round(T[::step, 0, 3], 2).tolist(), "z": np.round(T[::step, 2, 3], 2).tolist()}
        for k, T in meth.items()]
if lg is not None:
    traj.append({"method": "course mono VO, longest segment (Sim(3))", "x": np.round(lg["aligned"][::step, 0, 3], 2).tolist(),
                 "z": np.round(lg["aligned"][::step, 2, 3], 2).tolist()})
segc = []
for k, rows in (("course stereo VO", rows_main), ("ORB-SLAM3 stereo (no loops)", orb_rows[k_med])):
    for L in Ls:
        sel = rows[rows[:, 1] == L]
        if len(sel):
            segc.append({"method": k, "L": int(L), "terr": round(100 * sel[:, 2].mean(), 3)})
R.data("vo_traj", {"traj": traj, "seg": segc})

# ---------------------------------------------------------------- video: tracked features and the path growing
if not SMOKE:
    from matplotlib.animation import FFMpegWriter
    tr = RES["st_main"]["trace"]
    f = plt.figure(figsize=(8, 4.2), dpi=100)
    a0 = f.add_axes([0.02, 0.45, 0.96, 0.53]); a1 = f.add_axes([0.08, 0.07, 0.9, 0.33])
    w = FFMpegWriter(fps=10, bitrate=1200)
    gx, gz = TG[V0:V1_, 0, 3], TG[V0:V1_, 2, 3]
    with w.saving(f, str(R.out("media") / "vo-kitti.mp4"), dpi=100):
        for j, i in enumerate(range(V0, V1_)):
            a0.clear(); a1.clear()
            a0.imshow(cv2.imread(str(KD / "image_0" / f"{i:06d}.png"), 0), cmap="gray"); a0.axis("off")
            a0.plot(tr[j][:, 0], tr[j][:, 1], "o", ms=2.2, mfc="none", color=C[3])
            a0.set_title(f"KITTI 00 frame {i}: {len(tr[j])} map points tracked", fontsize=9)
            a1.plot(gx, gz, color="#bbbbbb", lw=1)
            a1.plot(TG[V0:i + 1, 0, 3], TG[V0:i + 1, 2, 3], color=REF, lw=2, label="ground truth")
            a1.plot(T_main[V0:i + 1, 0, 3], T_main[V0:i + 1, 2, 3], color=C[0], lw=1.5, label="course stereo VO")
            a1.set(aspect="equal", adjustable="datalim", xlabel="x (m)", ylabel="z (m)")
            a1.legend(fontsize=7, loc="lower right")
            w.grab_frame()
    plt.close(f)
    R["video_mb"] = f"{(HERE / 'media' / 'vo-kitti.mp4').stat().st_size / 1e6:.1f}"

R.write()
