"""Chapter 26 lab: the course's LiDAR odometry on all of KITTI 00 (milestone M4), against KISS-ICP on the same scans.

Settings of the course odometry (slamfoundry.lio.Odometry), fixed before this script's first run: scans cropped to 2.5 to
100 m and corrected by +0.205 deg of elevation as KISS-ICP's KITTI reader does; map points one per 0.5 m voxel step
(see CFG); registration points one per 1.5 m voxel; planes from the 5 nearest map points; association threshold CFG
["max_dist"] (2.0 m for the second frame, when no velocity is known); Geman-McClure scale max_dist / 3; constant-velocity
prediction; no de-skew on the scans as given. Development runs before this script are recorded in ledger.md.

Criteria, written before the first run (2026-12-17). "t_err" and "r_err" are chapter 02's KITTI segment metric.
  K1 slamfoundry's KITTI metric on the course trajectory equals the devkit's C++ (calcSequenceErrors): same number of
     segments, mean t_err and r_err within 1e-4 relative (the devkit computes in float)
  K2 slamfoundry.lio.kitti_vertical_correction equals KISS-ICP's own _correct_kitti_scan on every frame used, to 1e-9 m
  K3 KISS-ICP 1.3.0 with its default configuration on KITTI 00 (full run only): t_err within 20 % of the 0.51 % that
     Vizzo et al. print for sequence 00 with the adaptive threshold (Table VI, pdf p. 7)
  K4 per-frame accuracy of the course odometry: median one-frame RPE below chapter 24's measured pairwise
     point-to-plane medians (2.9 cm and 0.129 deg, ch24 g1_p2pl_med_*)
  M4 milestone: course t_err <= 1.5 x KISS-ICP's t_err, and course r_err <= 1.5 x KISS-ICP's r_err, on the same frames
  S1 scan-to-map beats scan-to-scan (the Handbook's claim, pdf p. 251): t_err of the same code with the map holding
     only the previous scan is higher than with the local map
  F1 one sweep of skew injected into every scan (sensor model lio.skew, ground-truth motion of the frame, sweep
     starting behind the car and turning counter-clockwise, reference at mid-sweep): constant-velocity de-skew in the
     right direction brings t_err back to within 1.2 x the clean run's + 0.05 percentage points
  F2 the same de-skew in the wrong time direction gives a higher t_err than no de-skew at all
Measurement with a rule declared now: de-skewing the scans as given (lo_cv) is "consistent with motion-compensated
scans" if its t_err is not below 0.95 x the course t_err, "consistent with raw scans" if below 0.9 x, else undecided.
LiDAR-inertial (synthetic IMU from ground truth, chapter 18's EuRoC noise densities), answerability declared now:
the LIO question "does gravity from an IMU reduce the tilt error?" is answerable on this data only if the LiDAR-only
tilt error reaches 0.1 deg at its 95th percentile; then L1: the LIO's RMS tilt error is below the LiDAR-only one.
Smoke: the same code and settings on frames 0 to 1199 (every KITTI segment length fits); K3 is full-run only. The smoke
passes if the script runs to the end without warnings, writes every output, and K1 and K2 (the two checks against an
independent implementation) pass; the other checks are results, reported whichever way they go. Frames 0 to 699 were
used during development (ledger.md, D1 to D3), so the smoke frames are not held out.
Run: python chapters/26-lidar-3d/validate.py [--smoke]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, imu, lio, pose
from slamfoundry import eval as ev
from slamfoundry import registration as rg
from slamfoundry.lie import log_so3

R = Results(__file__)
HERE = Path(__file__).resolve().parent
TC = datasets.kitti_poses("00")
TIMES = datasets.kitti_times("00")
TR = datasets.kitti_calib("00")["T_cam0_velo"]
NF = 1200 if SMOKE else len(TC)
TC, TIMES = TC[:NF], TIMES[:NF]
TV = pose.inv_T(TR) @ TC @ TR                    # T_V0Vk: Velodyne poses in the first Velodyne frame
CFG = dict(map_voxel=0.5, map_per_voxel=2, max_dist=1.0)
SNAP = range(1000, 1100, 2)                      # frames kept for the local-map video
DENS = (1.6968e-4, 2.0e-3, 1.9393e-5, 3.0e-3)    # EuRoC ADIS16448 densities, chapter 18's table
G_CAM = np.array([0.0, imu.GRAVITY, 0.0])        # gravity in camera 0 (y down), assuming camera 0 level at frame 0


def scan(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X, axis=1)
    return lio.kitti_vertical_correction(X[(r > 2.5) & (r < 100)])


def frame_motion(i):
    """Ground-truth motion of the sensor over frame i (to frame i + 1, or from i - 1 at the end)."""
    j = min(i + 1, len(TV) - 1)
    return pose.inv_T(TV[j - 1]) @ TV[j]


def run_kiss(name):
    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP
    from kiss_icp.pybind import kiss_icp_pybind as kp
    cfg = load_config(None)
    if name == "kiss_nodeskew":
        cfg.data.deskew = False
    k, poses, worst = KissICP(cfg), [], 0.0
    for i in range(NF):
        X = datasets.kitti_velodyne(i)[:, :3].astype(np.float64)
        Y = np.asarray(kp._correct_kitti_scan(kp._Vector3dVector(X)))    # what its KITTI reader does
        if name == "kiss" and i % 25 == 0:
            r = np.linalg.norm(X, axis=1)
            keep = (r > 2.5) & (r < 100)
            worst = max(worst, np.abs(lio.kitti_vertical_correction(X[keep]) - Y[keep]).max())
        k.register_frame(Y, np.array([]))
        poses.append(k.last_pose.copy())
    return {"poses": np.array(poses), "k2_worst": worst}


def run_lio():
    """LiDAR-inertial odometry with a synthetic IMU at ten samples per frame interval, built from the ground truth."""
    g_v = TR[:3, :3].T @ G_CAM
    rng = np.random.default_rng(26)
    _, gyro, acc, dt, _, _ = lio.synthetic_imu(TIMES, TV, 10, g_v, DENS, rng)
    d0 = float(np.median(dt))
    Q = np.diag(np.r_[[DENS[0] ** 2 / d0] * 3, [DENS[1] ** 2 / d0] * 3, [DENS[2] ** 2 * d0] * 3, [DENS[3] ** 2 * d0] * 3])
    P0 = np.diag(np.r_[[1e-8] * 6, [10.0 ** 2] * 3, [0.01 ** 2] * 3, [0.1 ** 2] * 3])
    od = lio.LIO(g_v, Q, P0, lmap=lio.LocalMap(CFG["map_voxel"], CFG["map_per_voxel"]), max_dist=CFG["max_dist"])
    for i in range(NF):
        if i == 0:
            od.step(scan(i))
        else:
            od.step(scan(i), gyro[i - 1], acc[i - 1], d0)
    return {"poses": np.array(od.poses), "iters": od.iters,
            "bias_g": np.array([s[3] for s in od.states]), "bias_a": np.array([s[4] for s in od.states])}


def run(name):
    t0 = time.time()
    if name.startswith("kiss"):
        out = run_kiss(name)
    elif name == "lio":
        out = run_lio()
    else:
        ds = {"lo_cv": 1.0, "inj_right": 1.0, "inj_wrong": -1.0}.get(name, 0.0)
        od = lio.Odometry(max_dist=CFG["max_dist"], deskew=ds, window=1 if name == "s2s" else None,
                          lmap=lio.LocalMap(CFG["map_voxel"], CFG["map_per_voxel"]))
        snaps = []
        for i in range(NF):
            P, s, src = scan(i), None, None
            if name.startswith("inj"):
                D = frame_motion(i)
                P = lio.skew(P, rg.sweep_fraction(P, 180.0), D[:3, 3], log_so3(D[:3, :3]), 0.5, 1.0)
            if ds:
                s = rg.sweep_fraction(P, 180.0)
            if name == "loam":
                m = P[lio.keep_first_per_voxel(P, od.voxel_merge)]
                src = P[lio.loam_planar(P, len(lio.keep_first_per_voxel(m, od.voxel_src)))]
            T = od.step(P, s, src)
            if name == "lo" and i in SNAP:
                rng = np.random.default_rng(i)
                M = od.lmap.P[rng.choice(len(od.lmap.P), min(25000, len(od.lmap.P)), replace=False)]
                snaps.append((i, M[:, :2].astype(np.float32), pose.transform(T, P[::6])[:, :2].astype(np.float32),
                              T[:2, 3].copy(), len(od.lmap.P)))
        out = {"poses": np.array(od.poses), "iters": od.iters, "snaps": snaps}
    out["sec_per_frame"] = (time.time() - t0) / NF
    return name, out


def tilt_between(E, G):
    """Angle (deg) between the vertical of the estimate and of the ground truth, per frame, in camera 0 (y down)."""
    ue, ug = np.einsum("nji,j->ni", E[:, :3, :3], [0, 1, 0]), np.einsum("nji,j->ni", G[:, :3, :3], [0, 1, 0])
    return np.degrees(np.arccos(np.clip((ue * ug).sum(1), -1, 1)))


def ground_normal(i):
    """(post hoc) Unit normal of the road in Velodyne frame i: PCA of points 4 to 15 m away horizontally with
    z between -2.0 and -1.4 m (the sensor is 1.73 m above the road), raw scan."""
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X[:, :2], axis=1)
    Q = X[(r > 4) & (r < 15) & (X[:, 2] < -1.4) & (X[:, 2] > -2.0)]
    n = np.linalg.eigh((Q - Q.mean(0)).T @ (Q - Q.mean(0)))[1][:, 0]
    return n * np.sign(n[2])


def orth_growth(n=60):
    """(post hoc, ledger D3) apply_about without the SO(3) projection, fed by eq-cv-predict with the transpose as
    inverse: the deviation max|R R^T - I| per step."""
    rng, poses, delta, dev = np.random.default_rng(0), [np.eye(4)], np.eye(4), []
    for _ in range(n):
        xi, T0 = np.r_[rng.normal(0, 1e-3, 3), rng.normal(0, 1e-4, 3)], poses[-1] @ delta
        T = T0.copy()
        T[:3, :3], T[:3, 3] = rg.rotvec_to_R(xi[3:]) @ T0[:3, :3], T0[:3, 3] + xi[:3]
        delta = pose.inv_T(poses[-1]) @ T
        poses.append(T)
        dev.append(np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max())
    return np.array(dev)


def score(Tv):
    """Velodyne trajectory -> camera trajectory; chapter 02's metrics against ground truth."""
    E = TR @ Tv @ pose.inv_T(TR)
    seg = ev.kitti_segment_errors(TC, E)
    rt, rr = ev.rpe(TC, E, 1)
    _, ate = ev.ate(TC, ev.align(TC, E, "se3")[0])
    tilt = tilt_between(E, TC)
    return {"E": E, "seg": seg, "t": 100 * seg[:, 2].mean(), "r": np.degrees(seg[:, 3].mean()) * 100,
            "ate": ate, "rpe_t": float(np.median(rt)), "rpe_r": float(np.degrees(np.median(rr))), "tilt": tilt}


NAMES = ["lo", "s2s", "lo_cv", "inj_none", "inj_right", "inj_wrong", "loam", "lio", "kiss", "kiss_nodeskew"]
if __name__ == "__main__":
    t_start = time.time()
    with Pool(len(NAMES)) as pool:
        runs = dict(pool.map(run, NAMES))
    S = {n: score(runs[n]["poses"]) for n in NAMES}
    for n in NAMES:
        print(f"{n:14s} t {S[n]['t']:.3f} %  r {S[n]['r']:.4f} deg/100m  ATE {S[n]['ate']:.2f} m  "
              f"RPE {100 * S[n]['rpe_t']:.2f} cm {S[n]['rpe_r']:.3f} deg  {1000 * runs[n]['sec_per_frame']:.0f} ms/frame")
    lo, ki = S["lo"], S["kiss"]

    # ---- K1: the devkit ----
    bin_ = HERE.parents[1] / "tools" / "kitti_devkit" / "kitti_eval"
    with tempfile.TemporaryDirectory() as d:
        for nm, X in [("gt", TC), ("est", lo["E"])]:
            np.savetxt(f"{d}/{nm}.txt", X[:, :3, :].reshape(len(X), 12), fmt="%.9e")
        subprocess.run([str(bin_), f"{d}/gt.txt", f"{d}/est.txt", f"{d}/err.txt"], check=True, capture_output=True)
        dev = np.loadtxt(f"{d}/err.txt")
    rel_t = abs(dev[:, 2].mean() / lo["seg"][:, 2].mean() - 1)
    rel_r = abs(dev[:, 1].mean() / lo["seg"][:, 3].mean() - 1)
    R.check("K1 KITTI metric equals the devkit", len(dev) == len(lo["seg"]) and rel_t < 1e-4 and rel_r < 1e-4,
            f"{len(lo['seg'])} vs {len(dev)} segments, relative difference t {rel_t:.1e}, r {rel_r:.1e}")
    R["segments"] = len(lo["seg"])
    R["k1_rel_t"], R["k1_rel_r"] = f"{rel_t:.1e}", f"{rel_r:.1e}"

    # ---- K2: the vertical correction against KISS-ICP's ----
    R.check("K2 vertical correction equals KISS-ICP's", runs["kiss"]["k2_worst"] < 1e-9,
            f"largest difference {runs['kiss']['k2_worst']:.1e} m over every 25th frame")
    same = np.abs(runs["kiss"]["poses"] - runs["kiss_nodeskew"]["poses"]).max()
    R["kiss_deskew_effect"] = f"{same:.1e}"

    # ---- K3: KISS-ICP against its paper ----
    if not SMOKE:
        R.check("K3 KISS-ICP reproduces its paper on 00", abs(ki["t"] / 0.51 - 1) < 0.2,
                f"KISS-ICP here {ki['t']:.3f} %, paper 0.51 % (Table VI)")

    # ---- K4, M4, S1 ----
    R.check("K4 per-frame accuracy", lo["rpe_t"] < 0.029 and lo["rpe_r"] < 0.129,
            f"median one-frame RPE {100 * lo['rpe_t']:.2f} cm, {lo['rpe_r']:.3f} deg")
    rt_, rr_ = lo["t"] / ki["t"], lo["r"] / ki["r"]
    R.check("M4 milestone: within 1.5 x KISS-ICP", rt_ <= 1.5 and rr_ <= 1.5,
            f"t_err {lo['t']:.3f} % vs {ki['t']:.3f} % (x{rt_:.2f}), r_err {lo['r']:.4f} vs {ki['r']:.4f} deg/100 m (x{rr_:.2f})")
    R.check("S1 scan-to-map beats scan-to-scan", S["s2s"]["t"] > lo["t"],
            f"t_err scan-to-scan {S['s2s']['t']:.3f} %, scan-to-map {lo['t']:.3f} %")
    R["m4_t_ratio"], R["m4_r_ratio"] = f"{rt_:.2f}", f"{rr_:.2f}"

    # ---- F1, F2: de-skew direction ----
    ok1 = S["inj_right"]["t"] <= 1.2 * lo["t"] + 0.05
    R.check("F1 de-skew in the right direction recovers the clean run", ok1,
            f"injected skew: right {S['inj_right']['t']:.3f} %, clean {lo['t']:.3f} %, bound {1.2 * lo['t'] + 0.05:.3f} %")
    R.check("F2 the wrong direction is worse than none", S["inj_wrong"]["t"] > S["inj_none"]["t"],
            f"wrong {S['inj_wrong']['t']:.3f} %, none {S['inj_none']['t']:.3f} %")
    ratio_cv = S["lo_cv"]["t"] / lo["t"]
    R["cv_verdict"] = ("consistent with motion-compensated scans" if ratio_cv >= 0.95 else
                       "consistent with raw scans" if ratio_cv < 0.9 else "undecided")
    R["cv_ratio"] = f"{ratio_cv:.2f}"

    # ---- LIO ----
    p95 = float(np.percentile(lo["tilt"], 95))
    R["lo_tilt_p95_deg"], R["lo_tilt_rms_deg"] = f"{p95:.2f}", f"{np.sqrt((lo['tilt'] ** 2).mean()):.2f}"
    R["lio_tilt_rms_deg"] = f"{np.sqrt((S['lio']['tilt'] ** 2).mean()):.2f}"
    R["lio_answerable"] = "yes" if p95 >= 0.1 else "no"
    # (post hoc, after L1 failed in the smoke run; ledger L1) how good is the reference's vertical?
    for n in ("lo", "lio", "kiss"):
        R[f"{n}_tilt_f15_deg"] = f"{S[n]['tilt'][15]:.2f}"
        k0 = 20
        rel = tilt_between(pose.inv_T(S[n]["E"][k0]) @ S[n]["E"][k0:], pose.inv_T(TC[k0]) @ TC[k0:])
        R[f"{n}_tilt_after20_rms_deg"] = f"{np.sqrt((rel ** 2).mean()):.2f}"
    n0 = ground_normal(0)
    for i in (5, 10, 15, 20):
        ni, D = ground_normal(i), pose.inv_T(TV[0]) @ TV[i]
        R[f"gn_gt_f{i}_deg"] = f"{np.degrees(np.arccos(np.clip(n0 @ (D[:3, :3] @ ni), -1, 1))):.2f}"
        R[f"gn_raw_f{i}_deg"] = f"{np.degrees(np.arccos(np.clip(n0 @ ni, -1, 1))):.2f}"
    R["lio_rpe_cm"], R["lio_rpe_deg"] = f"{100 * S['lio']['rpe_t']:.2f}", f"{S['lio']['rpe_r']:.3f}"
    dev = orth_growth()
    R["orth_steps_1e3"] = int(np.argmax(dev > 1e-3)) + 1
    R["orth_growth"] = f"{np.exp(np.polyfit(np.arange(10, 35), np.log(dev[10:35]), 1)[0]):.1f}"
    el = np.degrees(np.arctan2(datasets.kitti_velodyne(1000)[:, 2], np.linalg.norm(datasets.kitti_velodyne(1000)[:, :2], axis=1)))
    R["ring_deg"] = f"{np.ptp(el) / 63:.2f}"
    R["ring_gap30_cm"] = f"{100 * 30 * np.radians(np.ptp(el) / 63):.0f}"
    if p95 >= 0.1:
        R.check("L1 (synthetic IMU) gravity reduces tilt error",
                np.sqrt((S["lio"]["tilt"] ** 2).mean()) < np.sqrt((lo["tilt"] ** 2).mean()),
                f"RMS tilt LIO {R.values['lio_tilt_rms_deg']} deg, LiDAR only {R.values['lo_tilt_rms_deg']} deg")

    # ---- the numbers the text quotes ----
    for n in NAMES:
        R[f"{n}_t"], R[f"{n}_r"] = f"{S[n]['t']:.2f}", f"{S[n]['r']:.3f}"
        R[f"{n}_ate_m"], R[f"{n}_ms"] = f"{S[n]['ate']:.2f}", f"{1000 * runs[n]['sec_per_frame']:.0f}"
    R["lo_rpe_cm"], R["lo_rpe_deg"] = f"{100 * lo['rpe_t']:.2f}", f"{lo['rpe_r']:.3f}"
    R["kiss_rpe_cm"], R["kiss_rpe_deg"] = f"{100 * ki['rpe_t']:.2f}", f"{ki['rpe_r']:.3f}"
    it = np.array(runs["lo"]["iters"])
    R["lo_iters_med"], R["lo_iters_cap_pct"] = f"{np.median(it):.0f}", f"{100 * (it >= 50).mean():.1f}"
    R["frames"], R["path_km"] = NF, f"{ev.path_length(TC)[-1] / 1000:.2f}"
    R["lio_iters_med"] = f"{np.median(runs['lio']['iters']):.0f}"
    R["lio_bg_end_mrad"] = f"{1000 * np.linalg.norm(runs['lio']['bias_g'][-1]):.2f}"
    R["wall_min"] = f"{(time.time() - t_start) / 60:.1f}"

    # ---- the reader's lab, run with slamfoundry's functions ----
    spec = importlib.util.spec_from_file_location("ex26", HERE / "exercise.py")
    exm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exm)
    for k, v in exm.harness(lio.deskew_cv, lio.scan_to_map_step).items():
        R[k] = v
    none = exm.harness(lambda P, s, D, alpha=1.0, s_ref=0.5: P, lio.scan_to_map_step)
    R["ex_ate_none_cm"] = none["ex_ate_cm"]
    R["ex_rpe_none_cm"], R["ex_rpe_none_deg"] = none["ex_rpe_med_cm"], none["ex_rpe_med_deg"]

    # ---- figures and data ----
    LAB = {"lo": "course, scan-to-map", "s2s": "course, scan-to-scan", "kiss": "KISS-ICP", "lio": "course LIO (synthetic IMU)",
           "loam": "course, LOAM planar points", "lo_cv": "course, CV de-skew on given scans",
           "inj_none": "skew injected, no de-skew", "inj_right": "skew injected, de-skew right",
           "inj_wrong": "skew injected, de-skew reversed", "kiss_nodeskew": "KISS-ICP, deskew off"}
    L = np.array([100, 200, 300, 400, 500, 600, 700, 800])
    segdata, trajdata = [], []
    for n in NAMES:
        sg = S[n]["seg"]
        for l in L:
            m = sg[:, 1] == l
            segdata.append({"m": LAB[n], "L": int(l), "t": round(100 * float(sg[m, 2].mean()), 4),
                            "r": round(float(np.degrees(sg[m, 3].mean()) * 100), 5)})
        E = S[n]["E"]
        for i in range(0, NF, 5):
            trajdata.append({"m": LAB[n], "x": round(float(E[i, 0, 3]), 2), "z": round(float(E[i, 2, 3]), 2), "i": i})
    for i in range(0, NF, 5):
        trajdata.append({"m": "ground truth", "x": round(float(TC[i, 0, 3]), 2), "z": round(float(TC[i, 2, 3]), 2), "i": i})
    R.data("segments", segdata)
    R.data("trajectories", trajdata)

    styles = {"lo": (C[0], "-"), "kiss": (REF, "--"), "s2s": (C[1], ":"), "lio": (C[2], "-."),
              "loam": (C[3], (0, (6, 2, 1, 2, 1, 2)))}
    marks = {"lo": "o", "kiss": "s", "s2s": "^", "lio": "D", "loam": "v"}
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, (c, ls) in styles.items():
        sg = S[n]["seg"]
        ax[0].plot(L, [100 * sg[sg[:, 1] == l, 2].mean() for l in L], color=c, ls=ls, marker=marks[n], ms=4, label=LAB[n])
        ax[1].plot(L, [np.degrees(sg[sg[:, 1] == l, 3].mean()) * 100 for l in L], color=c, ls=ls, marker=marks[n], ms=4)
    ax[0].set_ylabel("translation error (%)")
    ax[1].set_ylabel("rotation error (deg / 100 m)")
    for a in ax:
        a.set_xlabel("segment length (m)")
        a.set_ylim(bottom=0)
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    R.fig(f, "segments")

    # from above, and what cannot be seen from above: the distance to the ground truth, on the frames of trajdata
    f, ax = plt.subplots(1, 2, figsize=(9.5, 4.4), width_ratios=(1.15, 1), layout="constrained")
    G5, km = TC[::5, [0, 2], 3], ev.path_length(TC)[::5] / 1000
    ax[0].plot(*G5.T, color=REF, lw=2.2, label="ground truth")
    for n in ("s2s", "lo", "kiss"):
        c, ls = styles[n]
        E5 = S[n]["E"][::5, [0, 2], 3]
        ax[0].plot(*E5.T, color=c, ls=ls, lw=1.2, label=LAB[n])
        ax[1].semilogy(km[1:], np.maximum(np.linalg.norm(E5 - G5, axis=1)[1:], 0.01), color=c, ls=ls, lw=1.4)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("z (m)")
    ax[1].set_xlabel("distance driven (km)")
    ax[1].set_ylabel("horizontal distance to the ground truth (m)")
    f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    R.fig(f, "trajectories")

    f, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    for n, c, ls, mk, lw, name in (("inj_wrong", C[3], "--", "v", 1.6, "skew added, de-skewed the wrong way"),
                                   ("lo_cv", C[2], "-.", "D", 1.6, "scans as given, de-skewed"),
                                   ("inj_none", C[1], ":", "^", 1.8, "skew added, no de-skew"),
                                   ("lo", "#b5b5b5", "-", "", 6, "scans as given, no de-skew"),
                                   ("inj_right", C[0], "-", "o", 1.4, "skew added, de-skewed the right way")):
        for a, k in zip(ax, ("t", "r")):
            a.plot(L, [d[k] for d in segdata if d["m"] == LAB[n]], color=c, ls=ls, marker=mk, ms=4, lw=lw, label=name)
    ax[0].set_ylabel("translation error (%)")
    ax[1].set_ylabel("rotation error (deg / 100 m)")
    for a in ax:
        a.set_xlabel("segment length (m)")
        a.set_ylim(bottom=0)
    f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    R.fig(f, "deskew")

    f, ax = plt.subplots(figsize=(7.5, 3.0))
    tt = TIMES - TIMES[0]
    ax.plot(tt, lo["tilt"], color=C[0], lw=1.0, label="LiDAR only")
    ax.plot(tt, S["lio"]["tilt"], color=C[2], lw=1.0, ls="--", label="LiDAR-inertial, synthetic IMU")
    ax.plot(tt, S["kiss"]["tilt"], color=REF, lw=0.9, ls=":", label="KISS-ICP")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tilt error (deg)")
    ax.legend(loc="upper left")
    R.fig(f, "tilt")

    # LOAM curvature on one scan, for the reading section
    P0 = scan(1000)
    cv = lio.loam_curvature(P0)
    sel = lio.loam_planar(P0, 1500)
    f, ax = plt.subplots(figsize=(6.5, 6))
    ok = np.isfinite(cv)
    ax.scatter(P0[ok, 0], P0[ok, 1], s=0.3, c="#bbbbbb", label="all points")
    hi = ok & (cv > np.nanpercentile(cv, 97))
    ax.scatter(P0[hi, 0], P0[hi, 1], s=1.5, c=C[1], marker="x", label="highest 3 % of c (edge-like)")
    ax.scatter(P0[sel, 0], P0[sel, 1], s=2, c=C[0], label="selected planar points")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-40, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", markerscale=6, fontsize=8)
    R.fig(f, "loam")
    R["loam_hi_pct"] = "3"

    # video of the local map
    snaps = runs["lo"]["snaps"]
    if snaps:
        from matplotlib.animation import FFMpegWriter
        f, ax = plt.subplots(figsize=(6, 6))
        w = FFMpegWriter(fps=8, bitrate=900)
        with w.saving(f, str(R.out("media") / "local-map.mp4"), dpi=110):
            for i, M, Sc, c, nmap in snaps:
                ax.clear()
                ax.scatter(M[:, 0], M[:, 1], s=0.2, c="#9a9a9a")
                ax.scatter(Sc[:, 0], Sc[:, 1], s=0.4, c=C[0])
                ax.plot(*c, marker="^", color=REF, ms=8)
                ax.set_xlim(c[0] - 60, c[0] + 60)
                ax.set_ylim(c[1] - 60, c[1] + 60)
                ax.set_aspect("equal")
                ax.set_title(f"frame {i}: local map (grey, {nmap} points), scan (blue)", fontsize=9)
                ax.set_xlabel("x (m)")
                ax.set_ylabel("y (m)")
                w.grab_frame()
        plt.close(f)
        R["video_frames"] = len(snaps)
        R.add_diagnostic("cap_cause")           # what the iteration cap costs, M4 on frames >= 1200 (post hoc, not a check)
        R.add_diagnostic("neighbours")          # five nearest neighbours in the previous scan and in the map (not a check)
        R.add_diagnostic("foreign_scans")       # which number tells a foreign scan from a right one (not a check)
        R.add_diagnostic("blocked_scans")       # does the odometry find its map again after covered scans (not a check)
        R.add_diagnostic("truth_jump")          # an IMU made from a ground truth that jumps; the limit of a lost scan for LIO (not a check)
        R.add_diagnostic("gt_start")            # speed in the first frames: ground truth, stereo and LiDAR (not a check)
    R.write()
