"""Chapter 35 lab: score the ORB-SLAM3 runs written by run_orbslam3.py and compare them with the paper's Table II.

Criteria, written 2026-12-17 before the first ORB-SLAM3 run (smoke or full):
  Number of runs: 10 per sequence in stereo-inertial (si), as in the paper (pdf p. 11); 5 per sequence in stereo (st)
  and monocular-inertial (mi) if those are run. A run FAILS (ATE = inf) when the program exits non-zero, writes no
  trajectory, or the trajectory pairs with ground truth for fewer than 90 % of the given frames that lie inside the
  ground-truth time span. Scoring as the paper states (pdf p. 11): RMS ATE, SE(3) alignment for every mode used here,
  against the processed ground truth (state_groundtruth_estimate0), pairing within 10 ms, all frames of the file.
  G1 the ground truth slamfoundry reads for V2_01..V2_03 is the authors' own: every row matches a row of the repository's
     evaluation/Ground_truth/EuRoC_imu/V2_GT.txt with the same timestamp, positions and quaternion within 1e-6
  F1 file accounting, every run: 8 columns, at most as many rows as frames given, every timestamp equal to a given
     image timestamp within 1 microsecond, timestamps strictly increasing
  E1 evo 1.38 (its own readers, association with t_max_diff 0.01 s and Umeyama) gives the same SE(3) ATE RMSE as
     slamfoundry within 1e-6 m and the same number of pairs, for every run
  A1 alignment nesting, every run: ATE sim3 <= ATE se3 <= ATE yaw <= ATE none (each model contains the next)
  T1 clock: for the median run of each si sequence, the association offset minimising SE(3) ATE, searched over
     -100..+100 ms in 5 ms steps, lies within +-10 ms of zero (camera, IMU and processed ground truth share a clock;
     chapter 02 found the raw Vicon clock about 0.2 s away)
  V1 raw ground truth: for the median si run of V2_01, the SE(3) ATE against the raw Vicon poses moved to the body
     frame (T_RS T_BS^-1, no time shift) is more than 1.5 times its ATE against the processed ground truth
  R  reproduction, per mode and sequence (slamfoundry.repro.verdict, factor 1.5): the paper's value lies inside
     [min, max] of our runs, and our median is within a factor 1.5 of it
  Smoke (--smoke, 10 si runs on the first 600 frames of V2_01): G1, F1, E1, A1, T1, V1 as above; R is replaced by
     RS: no run fails and the median SE(3) ATE is below 0.1 m (three times the paper's largest V2 si value, 0.032 m)
  Added 2026-12-17, after the si smoke run and before any st or mi run: the st and mi smoke runs (5 each, the same
     600 frames, the example binaries rebuilt with the viewer off) must pass F1, E1, A1 and RS with the same bounds.
     For st, evo's ground truth is moved to the left camera with evo's own Trajectory.transform and T_BC from
     cam0/sensor.yaml.
  D1 (diagnostic, written 2026-12-17 after the full si runs and before running it; a value, not a check): 5 more si runs
     of V2_03 with one run at a time (--jobs 1, folder si_serial). If running three at a time caused the V2_03 gap,
     their median falls to 36 mm or less (1.5 x 24 mm). Answerability: our 10 runs look bimodal (about 20 mm and
     about 40 mm), so 5 runs can only show a change in which mode is the majority, not a shift of a few mm.
  G2 (written 2026-12-17 before the stereo runs were scored): the left-camera ground truth T_RB T_BC used for the st
     runs matches the authors' evaluation/Ground_truth/EuRoC_left_cam/V20x_GT.txt at shared timestamps, positions
     within 1 mm and rotations within 0.1 deg
Registered after the decision of 2026-12-20, before any of their runs existed. New runs, made for these checks only, one at a time (run_orbslam3.py --jobs 1 --root
ch35_serial --quiet 4), each started when the 1-minute load average is below 4 (32 hardware threads; one ORB-SLAM3 run
keeps about 3 busy), with the load before and after written to its meta.json; the images are read once before the
first run of a sequence so that the external drive's first read is not inside a run. The binaries are the ones the
original runs used (si: Examples/Stereo-Inertial; st and mi: the copies built with the viewer off).
  P-YAWr (replaces P-YAW) on the 10 new si runs of V2_03: the tilt of the SE(3) alignment rotation matches the
     ground-truth body tilt within 2 deg (P-YAW's bound, unchanged), and the first pose of f_traj.txt equals the
     identity within B = 280 u (1 + L), u = 2^-24 the unit round-off of float32, L the first keyframe's distance from
     the world origin in metres (first row of kf_traj.txt) plus |t_BC|. Derivation: SaveTrajectoryEuRoC (System.cc,
     lines 689 to 761) forms the first row from seven Sophus::SE3f operations (Twc = Tcw^-1 at SetPose; the frame's
     relative pose at tracking; GetImuPose; GetPose() Twb0; the relative pose times that; Tbc times that; the
     inverse). Rotating a vector by a unit quaternion as Eigen does (v + w uv + q x uv, uv = 2 q x v) sums three
     terms of size at most |v|, 2|v|, 2|v| with relative error at most gamma_6 (Higham, Accuracy and Stability, 2nd
     ed., Lemma 3.1): 30 u |v|; adding the other translation, 32 u L; the rotation error of the same product moves
     the translation by at most 8 u L; seven operations: 7 x 40 u = 280 u. The quaternion part is bounded by the
     same 280 u (unit-norm entries). Printing with 9 decimals adds 5e-10, below the bound
  R-si_v203r, R-st_v202r (replace R-si_v203 and R-st_v202): 10 new runs each, judged with the rule declared before
     the first runs (slamfoundry.repro.verdict: the paper's value inside [min, max] of our runs and our median within a
     factor 1.5 of it; a run with under 90 % coverage fails, ATE = inf)
  R-mi_v201r (replaces R-mi_v201): the same rule on 15 new runs. Multiple verdicts: nine Table II values are judged
     (3 modes x 3 sequences), so the range rule is held to 0.05 / 9 = 0.0056 per verdict (Bonferroni). If our runs and
     the paper's ten share a distribution, the chance that the paper's median of 10 falls outside [min, max] of n of
     ours is 0.017 for n = 10, 0.0088 for n = 12 and 0.0039 for n = 15 (simulation of uniform order statistics,
     recomputed in this script, which stops if it exceeds 0.0056); hence 15
Answerability: Table II gives the median of 10 runs to 1 mm, which is 7 % of its smallest value here (V2_02 si,
0.014 m), so a difference below about 10 % cannot be decided from the table at all. The range condition asks whether
the paper's median is plausible for our distribution (with 10 runs, P(all on one side of the true median) = 0.002);
the factor 1.5 asks whether the difference matters in practice.
Run: python chapters/35-reproducing-a-paper/validate.py [--smoke]
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, pose, repro
from slamfoundry import eval as ev

R = Results(__file__)
HERE = Path(__file__).resolve().parent
EXTRA = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
ORB = Path(os.environ.get("ORBSLAM3_DIR", EXTRA / "src" / "ORB_SLAM3"))
SEQS = ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]
SHORT = {"V2_01_easy": "v201", "V2_02_medium": "v202", "V2_03_difficult": "v203"}
# Table II, pdf p. 12: RMS ATE (m) and scale error (%), median of 10 runs
PAPER = {"si": {"ate": [0.032, 0.014, 0.024], "scale": [1.1, 0.2, 0.2]},
         "mi": {"ate": [0.042, 0.021, 0.027], "scale": [0.7, 0.4, 1.0]},
         "st": {"ate": [0.041, 0.028, 0.521], "scale": None}}
NRUNS = {"si": 10, "st": 5, "mi": 5}
MAX_DT = 0.01

# ---- G1: the ground truth is the authors' ----
authors = np.loadtxt(ORB / "evaluation" / "Ground_truth" / "EuRoC_imu" / "V2_GT.txt", delimiter=",", comments="#")
a_ns = authors[:, 0].astype(np.int64)
gt, worst, missing = {}, 0.0, 0
for s in SEQS:
    t, T, raw = datasets.euroc_groundtruth(s)
    gt[s] = (t, T)
    ns = raw[:, 0].astype(np.int64)
    k = np.searchsorted(a_ns, ns)
    k = np.clip(k, 0, len(a_ns) - 1)
    hit = a_ns[k] == ns
    missing += int((~hit).sum())
    worst = max(worst, float(np.abs(authors[k[hit], 1:8] - raw[hit, 1:8]).max()))
R.check("G1 ground truth equals the authors' V2_GT.txt", missing == 0 and worst <= 1e-6,
        f"{sum(len(g[0]) for g in gt.values())} rows, {missing} not found, largest difference {worst:.1e}")


T_BC0 = datasets.yaml_T(datasets.euroc_dir("V2_01_easy") / "cam0" / "sensor.yaml")
g2_pos, g2_rot, g2_n = 0.0, 0.0, 0
for s in SEQS:
    a = np.loadtxt(ORB / "evaluation" / "Ground_truth" / "EuRoC_left_cam" / f"V{s[1]}{s[3:5]}_GT.txt", delimiter=",", comments="#")
    t, T = gt[s]
    k = np.searchsorted(t, a[:, 0] * 1e-9)
    k = np.clip(k, 0, len(t) - 1)
    ok = np.abs(t[k] - a[:, 0] * 1e-9) < 1e-6
    Tc = T[k[ok]] @ T_BC0
    g2_n += int(ok.sum())
    g2_pos = max(g2_pos, float(np.linalg.norm(Tc[:, :3, 3] - a[ok, 1:4], axis=1).max()))
    Ra = np.array([pose.quat_to_R(q) for q in a[ok, 4:8]])
    g2_rot = max(g2_rot, max(np.degrees(pose.rotation_angle(x.T @ y)) for x, y in zip(Ra, Tc[:, :3, :3])))
R.check("G2 left-camera ground truth equals the authors'", g2_n > 0 and g2_pos < 1e-3 and g2_rot < 0.1,
        f"{g2_n} shared timestamps, largest position difference {1000 * g2_pos:.2f} mm, rotation {g2_rot:.3f} deg")


def given_times(times_file):
    return np.loadtxt(times_file, dtype=np.int64)


def log_counts(text):
    maps = [int(m) for m in re.findall(r"There are (\d+) maps in the atlas", text)]
    return {"wait": text.count("not enough acceleration") + text.count("not IMU meas"), "maps": maps[0] if maps else 0, "resets": len(re.findall(r"Reseting active map", text)),
            "fail_track": len(re.findall(r"Fail to track local map", text))}


def evo_ate(gt_csv, est_file, T_BC=None):
    from evo.core import metrics, sync, trajectory
    from evo.tools import file_interface
    ref = file_interface.read_euroc_csv_trajectory(gt_csv)
    if T_BC is not None:
        ref.transform(T_BC, right_mul=True)      # body -> left camera, for pure visual runs
    e = file_interface.read_tum_trajectory_file(est_file)
    e = trajectory.PoseTrajectory3D(poses_se3=e.poses_se3, timestamps=e.timestamps * 1e-9)   # ns -> s
    ref, e = sync.associate_trajectories(ref, e, max_diff=MAX_DT)
    e.align(ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, e))
    return ape.get_statistic(metrics.StatisticsType.rmse), e.num_poses


def score_mode(mode, root=None, n=None, seqs=None):
    """Score every run of one mode. Returns {seq: list of per-run dicts} or None when the runs are not there.
    root, n, seqs: another folder of runs (the serial runs of the 2026-12-20 ruling), its number of runs and sequences."""
    root = root or EXTRA / (mode + ("_smoke" if SMOKE else ""))
    n = n or NRUNS[mode]
    seqs = seqs or (["V2_01_easy"] if SMOKE else SEQS)
    if not all((root / s / f"run_{k:02d}" / "meta.json").exists() for s in seqs for k in range(n)):
        return None
    T_BC = datasets.yaml_T(datasets.euroc_dir(seqs[0]) / "cam0" / "sensor.yaml")
    out = {}
    for s in seqs:
        tg, Tg = gt[s]
        if mode == "st":
            Tg = Tg @ T_BC              # pure visual runs report the left camera; move the ground truth there
        runs = []
        for k in range(n):
            d = root / s / f"run_{k:02d}"
            meta = json.loads((d / "meta.json").read_text())
            times = given_times(meta["cmd"][4])
            inside = int(((times * 1e-9 >= tg[0]) & (times * 1e-9 <= tg[-1])).sum())
            r = {"run": k, "exit": meta["exit"], "wall_s": meta["wall_s"], "given": len(times), "inside": inside,
                 "load": meta.get("load_before"), "load_after": meta.get("load_after"),
                 **log_counts((d / "log.txt").read_text(errors="replace")), "dir": str(d)}
            f = d / "f_traj.txt"
            if meta["exit"] == 0 and f.exists() and f.stat().st_size > 0:
                raw = np.loadtxt(f, ndmin=2)
                stamps = raw[:, 0]
                near = np.abs(times[np.clip(np.searchsorted(times, stamps), 0, len(times) - 1)] - stamps)
                near = np.minimum(near, np.abs(times[np.clip(np.searchsorted(times, stamps) - 1, 0, len(times) - 1)] - stamps))
                r["f1"] = raw.shape[1] == 8 and len(raw) <= len(times) and near.max() <= 1e3 and np.all(np.diff(stamps) > 0)
                te, Te = repro.read_orbslam3_euroc(f)
                for m in ["se3", "sim3", "yaw", "none"]:
                    sc = repro.score(tg, Tg, te, Te, m, MAX_DT)
                    r[f"ate_{m}"] = sc["ate"]
                r["pairs"], r["scale"] = sc["pairs"], sc["scale"]
                r["rows"] = len(te)
                r["evo"], r["evo_pairs"] = evo_ate(datasets.euroc_dir(s) / "state_groundtruth_estimate0" / "data.csv", f,
                                                   T_BC if mode == "st" else None)
            ok = "ate_se3" in r and r["pairs"] >= 0.9 * inside
            r["ate"] = r["ate_se3"] if ok else np.inf
            runs.append(r)
        out[s] = runs
    return out


def median_run(runs):
    order = np.argsort([r["ate"] for r in runs])
    return runs[order[(len(runs) - 1) // 2]]


results = {m: score_mode(m) for m in ["si", "st", "mi"]}
assert results["si"] is not None, "no complete set of stereo-inertial runs: run run_orbslam3.py first"
modes = [m for m in results if results[m] is not None]
R["modes"] = ", ".join(modes)
allruns = [r for m in modes for s in results[m] for r in results[m][s]]
scored = [r for r in allruns if "ate_se3" in r]

R.check("F1 trajectory files account for the frames given", all(r.get("f1", False) for r in scored) and len(scored) > 0,
        f"{sum(r.get('f1', False) for r in scored)} of {len(scored)} files pass, {len(allruns)} runs")
d_evo = max(abs(r["evo"] - r["ate_se3"]) for r in scored)
same_pairs = all(r["evo_pairs"] == r["pairs"] for r in scored)
R.check("E1 slamfoundry equals evo", d_evo <= 1e-6 and same_pairs, f"largest difference {d_evo:.1e} m, pair counts equal: {same_pairs}")
# diagnostic (after E1 failed): the same comparison over the files F1 passes, which have no repeated timestamps
f1ok = [r for r in scored if r.get("f1", False)]
R["e1_f1ok_max_diff_m"] = f"{max(abs(r['evo'] - r['ate_se3']) for r in f1ok):.0e}"
R["e1_f1ok_pairs_equal"] = "yes" if all(r["evo_pairs"] == r["pairs"] for r in f1ok) else "no"
R["e1_f1ok_n"], R["e1_n"] = len(f1ok), len(scored)
# the test of the cause: evo on the F1-failing files with repeated timestamps dropped (first copy kept, as the
# authors' dict-based script does) against slamfoundry on the original files
import tempfile
d_dedup = 0.0
with tempfile.TemporaryDirectory() as tmp:
    for r in scored:
        if r.get("f1", False):
            continue
        lines = (Path(r["dir"]) / "f_traj.txt").read_text().splitlines()
        stamps = [l.split()[0] for l in lines]
        (Path(tmp) / "f.txt").write_text("\n".join(l for k, l in enumerate(lines) if k == 0 or stamps[k] != stamps[k - 1]) + "\n")
        d = Path(r["dir"])
        T_BC = datasets.yaml_T(datasets.euroc_dir(d.parent.name) / "cam0" / "sensor.yaml")
        e_dd, p_dd = evo_ate(datasets.euroc_dir(d.parent.name) / "state_groundtruth_estimate0" / "data.csv", Path(tmp) / "f.txt",
                          T_BC if d.parents[1].name.startswith("st") else None)
        d_dedup = max(d_dedup, abs(e_dd - r["ate_se3"]) + (np.inf if p_dd != r["pairs"] else 0))
R["e1_dedup_max_diff_m"] = f"{d_dedup:.0e}"
nest = all(r["ate_sim3"] <= r["ate_se3"] + 1e-12 <= r["ate_yaw"] + 2e-12 <= r["ate_none"] + 3e-12 for r in scored)
R.check("A1 alignment nesting", nest, f"{len(scored)} runs")

# ---- T1: clock offset, V1: raw Vicon ----
offs = np.round(np.arange(-0.100, 0.1001, 0.005), 3)
best_offsets, scans = {}, {}
for s, runs in results["si"].items():
    mr = median_run(runs)
    te, Te = repro.read_orbslam3_euroc(Path(mr["dir"]) / "f_traj.txt")
    curve = np.array([repro.score(*gt[s], te, Te, "se3", MAX_DT, o)["ate"] for o in offs])
    best_offsets[s], scans[s] = offs[int(np.argmin(curve))], curve
R.check("T1 no clock offset between the estimate and the processed ground truth",
        all(abs(o) <= 0.010 + 1e-9 for o in best_offsets.values()),
        ", ".join(f"{SHORT[s]} {1000 * o:+.0f} ms" for s, o in best_offsets.items()))
for s, o in best_offsets.items():
    R[f"t1_{SHORT[s]}_ms"] = f"{1000 * o:+.0f}"
    R[f"t1_{SHORT[s]}_at0_mm"] = f"{1000 * scans[s][np.argmin(np.abs(offs))]:.1f}"
    R[f"t1_{SHORT[s]}_atbest_mm"] = f"{1000 * scans[s].min():.1f}"

mr = median_run(results["si"]["V2_01_easy"])
te, Te = repro.read_orbslam3_euroc(Path(mr["dir"]) / "f_traj.txt")
tv, Tv, T_BS = datasets.euroc_vicon("V2_01_easy")
ate_vicon = repro.score(tv, Tv @ pose.inv_T(T_BS), te, Te, "se3", MAX_DT)["ate"]
R.check("V1 raw Vicon ground truth inflates the score", ate_vicon > 1.5 * mr["ate_se3"],
        f"{1000 * ate_vicon:.1f} mm against raw Vicon, {1000 * mr['ate_se3']:.1f} mm against processed ground truth")
R["v1_vicon_mm"], R["v1_gt_mm"] = f"{1000 * ate_vicon:.1f}", f"{1000 * mr['ate_se3']:.1f}"
R["v1_shift_mm"] = f"{1000 * (ate_vicon - mr['ate_se3']):.0f}"

# ---- post hoc, written 2026-12-17 after the smoke run showed yaw-only ATE near 1.5 m (ledger.md, entry 4) ----
# Not pre-registered. f_traj.txt starts at the identity (SaveTrajectoryEuRoC expresses every pose relative to the
# first keyframe's IMU body frame), so its z axis is the body z, not gravity; kf_traj.txt keeps the gravity-aligned
# world. Test: the tilt of the SE(3) alignment rotation equals the ground-truth body tilt at the first written frame.
tilt = lambda M: float(np.degrees(np.arccos(np.clip(M[2, 2], -1, 1))))
tilts = {}
for s, runs in results["si"].items():
    mr = median_run(runs)
    te, Te = repro.read_orbslam3_euroc(Path(mr["dir"]) / "f_traj.txt")
    i, j = ev.associate(gt[s][0], te, MAX_DT)
    _, (_, Ra, _) = ev.align(gt[s][1][i], Te[j], "se3")
    k0 = int(np.argmin(np.abs(gt[s][0] - te[0])))
    tilts[s] = (tilt(Ra), tilt(gt[s][1][k0, :3, :3]), np.abs(Te[0] - np.eye(4)).max())
    tk, Tk = repro.read_orbslam3_euroc(Path(mr["dir"]) / "kf_traj.txt")
    R[f"kf_{SHORT[s]}_se3_mm"] = f"{1000 * repro.score(*gt[s], tk, Tk, 'se3', MAX_DT)['ate']:.1f}"
    R[f"kf_{SHORT[s]}_yaw_mm"] = f"{1000 * repro.score(*gt[s], tk, Tk, 'yaw', MAX_DT)['ate']:.1f}"
    R[f"kf_{SHORT[s]}_n"] = len(tk)
    R[f"tilt_{SHORT[s]}_align_deg"], R[f"tilt_{SHORT[s]}_gt_deg"] = f"{tilts[s][0]:.1f}", f"{tilts[s][1]:.1f}"
R.check("P-YAW (post hoc) the frame file is in the first body frame, not a gravity frame",
        all(abs(a - b) < 2.0 and e < 1e-6 for a, b, e in tilts.values()),
        ", ".join(f"{SHORT[s]}: alignment tilt {a:.1f} deg, body tilt {b:.1f} deg, first pose identity to {e:.0e}"
                  for s, (a, b, e) in tilts.items()))

# ---- registered after the decision of 2026-12-20: P-YAWr, R-si_v203r, R-st_v202r, R-mi_v201r ----
SERIAL = EXTRA / "ch35_serial"
NSER = {("si", "V2_03_difficult"): 10, ("st", "V2_02_medium"): 10, ("mi", "V2_01_easy"): 15}
U32 = 2.0 ** -24
t_bc = float(np.linalg.norm(T_BC0[:3, 3]))
ser = {}
if SMOKE:       # the smoke exercises P-YAWr's code on the si smoke runs; the R-r verdicts need the full runs
    ser[("si", "V2_01_easy")] = results["si"]["V2_01_easy"]
else:
    rng35 = np.random.default_rng(35)
    med10 = np.median(rng35.random((400_000, 10)), 1)
    x15 = rng35.random((400_000, 15))
    p_out = float(np.mean((med10 < x15.min(1)) | (med10 > x15.max(1))))
    assert p_out <= 0.05 / 9, f"15 runs leave the range rule at {p_out:.4f}, above 0.05 / 9"
    R["rr_mi_p_out"] = f"{p_out:.4f}"
    for (m, s_), n in NSER.items():
        sc_ = score_mode(m, SERIAL / m, n, [s_])
        logs = [SERIAL / m / s_ / f"run_{k:02d}" / "log.txt" for k in range(n)]
        noimg = sum(f.exists() and "Failed to load image" in f.read_text(errors="replace") for f in logs)
        if noimg:                    # the images were not there (drive unmounted): no run of ORB-SLAM3 took place
            print(f"serial runs of {m} {s_}: {noimg} of {n} stopped at a missing image, repeat them", flush=True)
            R[f"{m}_{SHORT[s_]}r_noimg"] = noimg
            sc_ = None
        if sc_ is None:              # a set not yet complete is not judged; its retired check stays open until it is
            R[f"{m}_{SHORT[s_]}r_pending"] = "yes"
            print(f"serial runs of {m} {s_} not complete: R-{m}_{SHORT[s_]}r not evaluated", flush=True)
            continue
        ser[(m, s_)] = sc_[s_]
pyr_key = ("si", "V2_01_easy") if SMOKE else ("si", "V2_03_difficult")
pyr = []
for r in ser[pyr_key]:
    s_ = pyr_key[1]
    te, Te = repro.read_orbslam3_euroc(Path(r["dir"]) / "f_traj.txt")
    i, j = ev.associate(gt[s_][0], te, MAX_DT)
    _, (_, Ra, _) = ev.align(gt[s_][1][i], Te[j], "se3")
    k0 = int(np.argmin(np.abs(gt[s_][0] - te[0])))
    kf0 = np.loadtxt(Path(r["dir"]) / "kf_traj.txt", ndmin=2)[0]
    B = 280 * U32 * (1 + np.linalg.norm(kf0[1:4]) + t_bc)
    raw0 = np.loadtxt(Path(r["dir"]) / "f_traj.txt", ndmin=2)[0, 1:8]
    e0 = min(float(np.abs(raw0 - [0, 0, 0, 0, 0, 0, sg]).max()) for sg in (1, -1))   # t, q (x y z w): identity, either sign
    pyr.append((tilt(Ra), tilt(gt[s_][1][k0, :3, :3]), e0, B))
R.check("P-YAWr (registered after the decision of 2026-12-20) the frame file is in the first body frame, float32 bound",
        all(abs(a - b) < 2.0 and e <= B for a, b, e, B in pyr),
        f"{len(pyr)} runs; largest tilt difference {max(abs(a - b) for a, b, _, _ in pyr):.2f} deg; first pose off identity "
        f"by at most {max(e for _, _, e, _ in pyr):.1e} against bounds {min(B for *_, B in pyr):.1e} to {max(B for *_, B in pyr):.1e}; "
        f"largest e / B {max(e / B for _, _, e, B in pyr):.2f}")
R["pyr_emax"], R["pyr_eB_max"] = f"{max(e for _, _, e, _ in pyr):.0e}", f"{max(e / B for _, _, e, B in pyr):.2f}"
R["pyr_B_min"], R["pyr_B_max"] = f"{min(B for *_, B in pyr):.0e}", f"{max(B for *_, B in pyr):.0e}"
if not SMOKE:
    for (m, s_), runs in ser.items():
        key = f"{m}_{SHORT[s_]}"
        paper = PAPER[m]["ate"][SEQS.index(s_)]
        a = [r["ate"] for r in runs]
        v = repro.verdict(paper, a)
        fails = sum(not np.isfinite(x) for x in a)
        loads = [r["load"][0] for r in runs if r["load"]]
        R.check(f"R-{key}r (registered after the decision of 2026-12-20) reproduces Table II, {len(runs)} serial runs",
                v["reproduced"], f"paper {1000 * paper:.0f} mm, ours median {1000 * v['median']:.1f} mm, range "
                f"{1000 * v['min']:.1f}-{1000 * v['max']:.1f}, inside: {v['inside']}, within 1.5x: {v['close']}, failed runs {fails}, "
                f"1-min load before each run {min(loads):.1f} to {max(loads):.1f}")
        R[f"{key}r_median_mm"] = f"{1000 * v['median']:.1f}" if np.isfinite(v["median"]) else "failed"
        fin = [x for x in a if np.isfinite(x)]
        R[f"{key}r_min_mm"], R[f"{key}r_max_mm"] = f"{1000 * min(fin):.1f}", f"{1000 * max(fin):.1f}"
        R[f"{key}r_runs_mm"] = ", ".join(f"{1000 * x:.1f}" if np.isfinite(x) else "fail" for x in a)
        R[f"{key}r_verdict"] = "reproduced" if v["reproduced"] else "not reproduced"
        R[f"{key}r_ratio"] = f"{v['median'] / paper:.2f}" if np.isfinite(v["median"]) else "-"
        R[f"{key}r_n"], R[f"{key}r_fails"] = len(runs), fails
        R[f"{key}r_load_max"], R[f"{key}r_load_med"] = f"{max(loads):.1f}", f"{np.median(loads):.1f}"
        R[f"{key}r_wall_s"] = f"{np.median([r['wall_s'] for r in runs]):.0f}"
        R[f"{key}r_maps_max"] = max(r["maps"] for r in runs)

# ---- R: the verdict ----
for m in modes:
    for n_s, (s, runs) in enumerate(results[m].items()):
        key = f"{m}_{SHORT[s]}"
        a = [r["ate"] for r in runs]
        fails = sum(not np.isfinite(x) for x in a)
        if SMOKE:
            med = float(np.median(a))
            R.check(f"RS {key} smoke runs complete and sane", fails == 0 and med < 0.1, f"median {1000 * med:.1f} mm, {fails} failed")
            if m != "si":
                if fails:        # post hoc (ledger.md, entry 5): the same test for a mode that logs no wait lines
                    times = given_times(json.loads((Path(runs[0]["dir"]) / "meta.json").read_text())["cmd"][4])
                    first, cont = [], []
                    for r in runs:
                        raw = np.loadtxt(Path(r["dir"]) / "f_traj.txt", ndmin=2)
                        k0 = int(np.argmin(np.abs(times - raw[0, 0])))
                        first.append(k0)
                        cont.append(len(raw) == len(times) - k0 and np.abs(times[k0:] - raw[:, 0]).max() <= 1e3)
                    med_scored = float(np.median([r["ate_se3"] for r in runs if "ate_se3" in r]))
                    R.check(f"P-RS (post hoc) {key} output is complete after initialisation", all(cont) and med_scored < 0.1,
                            f"{sum(cont)} of {len(runs)} runs contiguous from frame {min(first)}-{max(first)} "
                            f"({min(first) / 20:.2f} s), median ATE of the scored frames {1000 * med_scored:.1f} mm")
                continue
            # post hoc, written 2026-12-17 after RS failed in the first smoke run (ledger.md, entry 3). Not
            # pre-registered: it records what the test found. Every run's file starts at the frame where the
            # stereo-inertial initialisation stops waiting for motion (one log line per waiting frame) and is
            # contiguous after it; the 90 % coverage rule then fails on a 30 s prefix but not on a full sequence.
            times = given_times(json.loads((Path(runs[0]["dir"]) / "meta.json").read_text())["cmd"][4])
            starts_ok = []
            for r in runs:
                raw = np.loadtxt(Path(r["dir"]) / "f_traj.txt", ndmin=2)
                log = (Path(r["dir"]) / "log.txt").read_text(errors="replace")
                wait = log.count("not enough acceleration") + log.count("not IMU meas")
                starts_ok.append(len(raw) == len(times) - wait and np.abs(times[wait:] - raw[:, 0]).max() <= 1e3)
            med_scored = float(np.median([r["ate_se3"] for r in runs if "ate_se3" in r]))
            R.check(f"P-RS (post hoc) {key} output starts where the initialisation wait ends", all(starts_ok) and med_scored < 0.1,
                    f"{sum(starts_ok)} of {len(runs)} runs contiguous from the first frame after the wait, "
                    f"median ATE of the scored frames {1000 * med_scored:.1f} mm")
        else:
            paper = PAPER[m]["ate"][SEQS.index(s)]
            v = repro.verdict(paper, a)
            R.check(f"R-{key} reproduces Table II", v["reproduced"],
                    f"paper {1000 * paper:.0f} mm, ours median {1000 * v['median']:.1f} mm, range {1000 * v['min']:.1f}-{1000 * v['max']:.1f}, "
                    f"inside: {v['inside']}, within 1.5x: {v['close']}, failed runs {fails}")
            R[f"{key}_paper_mm"] = f"{1000 * paper:.0f}"
            R[f"{key}_inside"], R[f"{key}_close"] = "yes" if v["inside"] else "no", "yes" if v["close"] else "no"
            R[f"{key}_verdict"] = "reproduced" if v["reproduced"] else "not reproduced"
            R[f"{key}_ratio"] = f"{v['median'] / paper:.2f}" if np.isfinite(v["median"]) else "-"
        fin = [x for x in a if np.isfinite(x)]
        R[f"{key}_median_mm"] = f"{1000 * np.median(a):.1f}" if np.isfinite(np.median(a)) else "failed"
        R[f"{key}_min_mm"], R[f"{key}_max_mm"] = (f"{1000 * min(fin):.1f}", f"{1000 * max(fin):.1f}") if fin else ("-", "-")
        R[f"{key}_runs_mm"] = ", ".join(f"{1000 * x:.1f}" if np.isfinite(x) else "fail" for x in a)
        R[f"{key}_fails"] = fails
        R[f"{key}_scored_runs_mm"] = ", ".join(f"{1000 * r['ate_se3']:.0f}" for r in runs if "ate_se3" in r)
        R[f"{key}_cover_min_pct"] = f"{100 * min(r['pairs'] / r['inside'] for r in runs if 'ate_se3' in r):.0f}"
        R[f"{key}_dup_rows_max"] = max(int((np.diff(np.loadtxt(Path(r["dir"]) / "f_traj.txt", ndmin=2)[:, 0]) == 0).sum()) for r in runs if "ate_se3" in r)
        R[f"{key}_n"] = len(runs)
        ok = [r for r in runs if "ate_se3" in r]
        R[f"{key}_cover_pct"] = f"{100 * np.median([r['pairs'] / r['inside'] for r in ok]):.1f}" if ok else "-"
        R[f"{key}_maps_max"] = max(r["maps"] for r in runs)
        R[f"{key}_multimap_runs"] = sum(r["maps"] > 1 for r in runs)
        R[f"{key}_wait_s"] = f"{np.median([r['wait'] for r in runs]) / 20:.1f}"
        R[f"{key}_wall_s"] = f"{np.median([r['wall_s'] for r in runs]):.0f}"
        if ok:
            mr = median_run(runs)
            for al in ["sim3", "yaw", "none"]:
                R[f"{key}_med_{al}_mm"] = f"{1000 * mr['ate_' + al]:.1f}"
            R[f"{key}_scale_pct"] = f"{100 * np.median([abs(1 - r['scale']) for r in ok]):.2f}"
            if PAPER[m]["scale"] and not SMOKE:
                R[f"{key}_paper_scale_pct"] = f"{PAPER[m]['scale'][SEQS.index(s)]:.1f}"
R["e1_max_diff_m"] = f"{d_evo:.0e}"
load = EXTRA / "load.log"
if load.exists() and not SMOKE:
    l1 = [float(l.split()[1]) for l in load.read_text().splitlines() if len(l.split()) >= 2]
    R["load_1min_median"], R["load_1min_max"] = f"{np.median(l1):.0f}", f"{max(l1):.0f}"
if not SMOKE:
    sm = json.loads((HERE / "results.smoke.json").read_text())
    R["smoke_failed"] = ", ".join(" ".join(c["name"].split()[:2]) if c["name"].startswith("RS ") else c["name"].split()[0]
                                  for c in sm["checks"] if not c["pass"]) or "none"
    R["smoke_checks"] = len(sm["checks"])
    R["smoke_cover_pct"] = sm["values"].get("si_v201_cover_pct", "-")
    R["smoke_median_mm"] = re.search(r"median ATE of the scored frames ([0-9.]+)", " ".join(c["detail"] for c in sm["checks"])).group(1)
R["n_runs_total"] = len(allruns)
R["cpu"] = json.loads((Path(allruns[0]["dir"]) / "meta.json").read_text())["cpu"]
R["frames_given_v201"] = results["si"]["V2_01_easy"][0]["given"]

if not SMOKE:
    a3 = np.array([r["ate"] for r in results["si"]["V2_03_difficult"]])
    R["si_v203_tail_ratio"] = f"{a3.max() / np.median(a3):.0f}"
    R["si_v203_far_runs"] = int((a3 > 2 * PAPER["si"]["ate"][2]).sum())
    R["max_maps_all"] = max(r["maps"] for r in allruns)
    R["scale_max_diff_pp"] = f"{max(abs(float(R.values[f'si_{k}_scale_pct']) - float(R.values[f'si_{k}_paper_scale_pct'])) for k in SHORT.values()):.2f}"

# ---- diagnostics (descriptive values, not checks) ----
for s_, runs in results["si"].items():
    tg, Tg = gt[s_]
    mature, early = [], []
    for r in runs:
        te, Te = repro.read_orbslam3_euroc(Path(r["dir"]) / "f_traj.txt")
        keep = te >= te[0] + 15.0            # the map is "mature" after the BAs 5 and 15 s after initialisation (pdf p. 8)
        mature.append(repro.score(tg, Tg, te[keep], Te[keep], "se3", MAX_DT)["ate"])
        sc = repro.score(tg, Tg, te, Te, "se3", MAX_DT)
        early.append(sc["errors"][te[sc["i_est"]] < te[0] + 15.0].max())
        log = (Path(r["dir"]) / "log.txt").read_text(errors="replace")
        r["loops"] = log.count("*Loop detected") - log.count("BAD LOOP")
        r["bad_loops"] = log.count("BAD LOOP")
    k = SHORT[s_]
    R[f"si_{k}_mature_median_mm"] = f"{1000 * np.median(mature):.1f}"
    R[f"si_{k}_mature_runs_mm"] = ", ".join(f"{1000 * x:.1f}" for x in mature)
    R[f"si_{k}_early_max_mm"] = ", ".join(f"{1000 * x:.0f}" for x in early)
    R[f"si_{k}_loops"] = ", ".join(str(r["loops"]) for r in runs)
    R[f"si_{k}_bad_loops"] = ", ".join(str(r["bad_loops"]) for r in runs)
d1 = EXTRA / "si_serial" / "V2_03_difficult"
if not SMOKE and all((d1 / f"run_{k:02d}" / "f_traj.txt").exists() for k in range(5)):
    tg, Tg = gt["V2_03_difficult"]
    a1 = [repro.score(tg, Tg, *repro.read_orbslam3_euroc(d1 / f"run_{k:02d}" / "f_traj.txt"), "se3", MAX_DT)["ate"] for k in range(5)]
    R["d1_runs_mm"] = ", ".join(f"{1000 * x:.1f}" for x in a1)
    R["d1_median_mm"] = f"{1000 * np.median(a1):.1f}"
    R["d1_outcome"] = "falls to 36 mm or less" if np.median(a1) <= 0.036 else "stays above 36 mm"
    # post hoc, written after D1 was seen: how surprising the serial runs are if serial and parallel runs share a distribution
    from scipy.stats import binom, mannwhitneyu
    a3 = [r["ate"] for r in results["si"]["V2_03_difficult"]]
    R["d1_mw_p"] = f"{mannwhitneyu(a1, a3, alternative='less').pvalue:.2f}"

    # values, not checks (2026-12-22, ledger.md): what the verdict rule does to runs whose answer is known. The
    # paper's ten runs and our ten are both drawn from the ten serial V2_03 ATEs; ours are multiplied by q
    if ("si", "V2_03_difficult") in ser:
        src = np.array([r["ate"] for r in ser[("si", "V2_03_difficult")]])
        rb = np.random.default_rng(35)
        R["rule_draws"] = "200 000"
        for q in (1.0, 1.5, 2.0, 3.0):
            pm = np.median(rb.choice(src, (200_000, 10)), 1)
            ours = q * rb.choice(src, (200_000, 10))
            m_ = np.median(ours, 1)
            in_ = (ours.min(1) <= pm) & (pm <= ours.max(1))
            near_ = (pm / 1.5 <= m_) & (m_ <= 1.5 * pm)
            k_ = f"{q:g}".replace(".", "")
            R[f"rule_pass_{k_}_pct"] = f"{100 * np.mean(in_ & near_):.0f}"
            if q == 1:
                R["rule_reject_1_pct"] = f"{100 - 100 * np.mean(in_ & near_):.0f}"
            R[f"rule_in_{k_}_pct"], R[f"rule_near_{k_}_pct"] = f"{100 * np.mean(in_):.0f}", f"{100 * np.mean(near_):.0f}"
        pool = np.sort(np.r_[a3, a1, src])      # every V2_03 run: ten parallel, five serial, ten serial
        k_ = next(k for k in range(1, 13) if 1 - 2 * binom.cdf(k, len(pool), 0.5) < 0.95)
        R["pool_v203_n"], R["pool_v203_median_mm"] = len(pool), f"{1000 * np.median(pool):.0f}"
        R["pool_v203_ratio"] = f"{np.median(pool) / 0.024:.2f}"
        R["pool_v203_lo_mm"], R["pool_v203_hi_mm"] = f"{1000 * pool[k_ - 1]:.0f}", f"{1000 * pool[-k_]:.0f}"
        R["pool_v203_cov_pct"] = f"{100 * (1 - 2 * binom.cdf(k_ - 1, len(pool), 0.5)):.1f}"

# ---- the file the reader scores in exercise.py ----
if not SMOKE:
    mr = median_run(results["si"]["V2_02_medium"])
    shutil.copy(Path(mr["dir"]) / "f_traj.txt", HERE / "data" / "orbslam3_si_V2_02.txt")
    R["ex_run"] = mr["run"]
    R["ex_pairs"] = mr["pairs"]
    R["ex_ate_se3_m"] = f"{mr['ate_se3']:.6f}"
    R["ex_ate_yaw_m"] = f"{mr['ate_yaw']:.6f}"
    R["ex_scale"] = f"{mr['scale']:.6f}"
    te, Te = repro.read_orbslam3_euroc(HERE / "data" / "orbslam3_si_V2_02.txt")
    tg, Tg = gt["V2_02_medium"]
    i, j = ev.associate(tg, te, MAX_DT)
    A, _ = ev.align(Tg[i], Te[j], "se3")
    R["ex_rot_median_deg"] = f"{np.median([np.degrees(pose.rotation_angle(a.T @ b)) for a, b in zip(Tg[i, :3, :3], A[:, :3, :3])]):.3f}"

# ---- figures ----
f, axs = plt.subplots(1, len(modes), figsize=(3.1 * len(modes) + 0.4, 3.8), squeeze=False, sharey=True)
names = {"si": "stereo-inertial", "st": "stereo", "mi": "monocular-inertial"}
FAILED = 900                                                    # mm: the row where a run without a score is drawn
for ax, m in zip(axs[0], modes):
    for x, (s, runs) in enumerate(results[m].items()):
        a = np.sort([r["ate"] for r in runs])                   # sorted and spread sideways, failed runs last
        fin = np.isfinite(a)
        side = np.linspace(-0.2, 0.2, len(a))
        if not SMOKE:
            pv = 1000 * PAPER[m]["ate"][SEQS.index(s)]
            ax.fill_between([x - 0.34, x + 0.34], pv / 1.5, pv * 1.5, color="#dddddd", lw=0, label="within a factor of 1.5" if x == 0 else None)
            ax.plot([x - 0.34, x + 0.34], [pv] * 2, color=REF, ls="--", lw=1.6, label="paper, Table II" if x == 0 else None)
        ax.plot(x + side[fin], 1000 * a[fin], "o", ms=4.5, color=C[0], label="our runs" if x == 0 else None)
        if np.isfinite(np.median(a)):
            ax.plot([x - 0.27, x + 0.27], [1000 * np.median(a)] * 2, color=C[1], lw=2, label="our median" if x == 0 else None)
        if (~fin).any():
            ax.plot(x + side[~fin], np.full((~fin).sum(), FAILED), "x", ms=6, color=C[1])
            ax.annotate(f"{(~fin).sum()} failed", (x, FAILED), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xticks(range(len(results[m])), [s[:5] for s in results[m]])
    ax.set_title(names[m], pad=12)
    ax.set_yscale("log"); ax.set_ylim(8, 1200); ax.set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"]); ax.minorticks_off()
axs[0][0].set_ylabel("ATE after SE(3) (mm)")
f.legend(*axs[0][0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9)
f.tight_layout(rect=(0, 0.07, 1, 1))
R.fig(f, "per-run-ate")

s_ov = "V2_02_medium" if not SMOKE else "V2_01_easy"
mr = median_run(results["si"][s_ov])
te, Te = repro.read_orbslam3_euroc(Path(mr["dir"]) / "f_traj.txt")
tg, Tg = gt[s_ov]
sc = repro.score(tg, Tg, te, Te, "se3", MAX_DT)
A, _ = ev.align(Tg[sc["i_gt"]], Te[sc["i_est"]], "se3")
f, ax = plt.subplots(1, 2, figsize=(9.5, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].plot(Tg[:, 0, 3], Tg[:, 1, 3], color="#c8c8c8", lw=0.8, zorder=1)
by = np.argsort(sc["errors"])                                   # the largest errors on top
dots = ax[0].scatter(A[by, 0, 3], A[by, 1, 3], c=1000 * sc["errors"][by], s=5, cmap="viridis_r", zorder=2)
f.colorbar(dots, ax=ax[0], label="position error (mm)")
ax[0].set_aspect("equal")
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
ax[0].set_title("where the error is, from above")
ax[1].plot(tg[sc["i_gt"]] - tg[0], 1000 * sc["errors"], color=C[0], lw=1.0)
ax[1].set_xlabel("time since first ground-truth sample (s)")
ax[1].set_ylabel("position error (mm)")
ax[1].set_title("when the error is there")
f.tight_layout()
R.fig(f, "overlay")

f, ax = plt.subplots(figsize=(6.5, 3.4))
ax.axvspan(-10, 10, color="#dddddd", lw=0, label="allowed")
for (s, curve), c, ls, mk in zip(scans.items(), C, ["-", "--", "-."], "os^"):
    ax.plot(1000 * offs, 1000 * curve, ls=ls, color=c)
    k = int(np.argmin(curve))
    ax.plot(1000 * offs[k], 1000 * curve[k], mk, color=c, ms=8, zorder=5)
    ax.plot([], [], ls=ls, color=c, marker=mk, ms=6, label=s[:5])
ax.set_ylim(bottom=0)
ax.set_xlabel("offset added to the estimate's timestamps (ms)")
ax.set_ylabel("ATE (mm)")
ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
R.fig(f, "clock-scan")
for c in R.checks:      # outcome of each check, for the lab table in the text
    R["chk_" + c["name"].split()[0].replace("-", "_").lower()] = "pass" if c["pass"] else "FAIL"
if not SMOKE:
    R.add_diagnostic("three_answers")             # repro.compare, written after the verdicts (three_answers.py, not a check here)
R.write()
