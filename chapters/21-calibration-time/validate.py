"""Chapter 21 lab: the camera-IMU time offset and extrinsic rotation from gyro and camera rotations, what the motion
makes observable, the pixel model with a time offset, and what injected calibration errors do to chapter 20's
visual-inertial window on EuRoC V2_01.

Development before this script (declared): slamfoundry/estimation/calib.py was tried once on a noise-free simulation (S1's setting)
to confirm the Gauss-Newton converges; nothing on EuRoC was run before the criteria below were written.

Criteria, written before the first run of this script (2026-12-18). Independent answers in brackets.
  S1 noise-free simulation, three-axis rotation, 30 s, t_d = 12.5 ms (off the 5 ms IMU grid), R_BC started 3 deg off,
     gyro bias unknown: |t_d error| <= 1e-9 s, R_BC within 1e-7 deg, bias within 1e-9 rad/s [exact truth]
  S2 20 simulations with gyro white noise at EuRoC's density (camera rotations exact): mean NEES of t_d (1 dof) and of
     R_BC (3 dof) inside the chi^2 99 % band of the mean of 20 runs [exact truth, the estimator's covariance]
  H1 worked example: feature at the image centre, 1 rad/s about the camera y axis, t_d = 10 ms, rectified f: the
     Jacobian times t_d equals f w t_d to 1e-9 px and the exact shift is within 0.01 px of it [hand calculation]
  J1 dz/dt_d of project_td against central differences at 50 random configurations: relative error <= 1e-6
     [numerical differentiation]
  J2 Qin and Shen's feature velocity from two exact frames 50 ms apart (constant rate and velocity) equals the
     Jacobian of Li and Mourikis within 5 % [Qin and Shen 2018 eq. 2 and 4; Li and Mourikis 2014 eq. 26]
  Information below is J^T J for 1 rad of residual noise; "t_d kept" is t_d's marginal information (Schur complement
  over R_BC and bias) divided by t_d's diagonal information in O3's three-axis motion.
  O1 noise-free w = (sin t, 0, 0): smallest eigenvalue of the R_BC marginal information <= 1e-9 of its largest, and
     t_d kept >= 1e-2 [Li and Mourikis 2014, p. 10: t_d identifiable, R_BC not]
  O2 noise-free constant w = (0.2, -0.3, 0.4) rad/s: t_d kept <= 1e-9 [Li and Mourikis 2014, Lemma 6.1, p. 9]
  O3 noise-free three-axis motion (S1's): R_BC marginal eigenvalue ratio >= 1e-2 and t_d kept >= 1e-2
  C1 EuRoC V2_01, camera rotations from chapter 20's stereo-only window: |t_d| <= 2 ms [Qin and Shen 2018, p. 6:
     EuRoC's images and IMU are strictly synchronised]
  C2 the same solve: R_BC within 0.5 deg of the rectified cam0 sensor.yaml rotation [Kalibr-derived calibration; the
     bound is below the 0.83 deg between factory and Kalibr T_BC in the ORB-SLAM3 tutorial, Table 2]
     (Note added after the runs, wording only: the sensor.yaml does not state that it came from Kalibr, and the EuRoC
     paper was not read; the reference is "the dataset's calibration", of unknown accuracy.)
  C3 camera stamps shifted by -17, 3, 10, 25 ms: |estimate - C1's estimate - injected| <= 0.5 ms [the injection]
  V1 the same estimator on Vicon rotations against the gyro: t_d within 2 ms of chapter 22's 0.2140 s [chapter 22's
     spline fit, a different method]
  V2 its marker-to-body rotation within 0.5 deg of the rotation between Vicon and ground-truth orientations
     [ground truth state estimate, as chapter 22's L2]
  M1 chapter 20's window rebuilt here, nominal calibration: ATE equals chapter 20's V2_01 value within 1 mm
     [chapter 20 results.json; results.smoke.json in a smoke run]
  M2 (the failure) a 10 ms offset changes the ATE by less than chapter 20's reference floor (9.3 mm)
     [prediction: the pose lag RMS(v) t_d added in quadrature]
  F1 (the failure) rotation residual with t_d held at 0 on stamps shifted by 10 ms, minus the same without the shift:
     mean over the 5 % of intervals with the largest |change of rate| at least twice the mean over the half with the
     smallest [prediction: the residual grows as |w_k+1 - w_k| t_d, eq-td-rot]
Recorded predictions, not checks: ATE at the stamps against sqrt(ATE at true times^2 + (RMS(v) t_d)^2); for a rotation
error d, the accelerometer bias moves by -d x f_mean (eq-ba-absorb).
Post hoc, added after smoke run 1 failed C1, M2, S2 and V2 (ledger.md): the C1 solve with the IMU stamps moved back
half a sample; S2 repeated at a tenth of the gyro noise; two more window runs, 10 ms with the initialisation of the
unshifted stamps and -10 ms. All are recorded as values, none as checks.
Smoke: V2_01's first 600 frames for the window, the stereo-only window and every injection; the same simulations.
"""
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import cv2
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import calib, vio, vo, datasets, repro, features as ft
from slamfoundry.lie import exp_so3, log_so3
from slamfoundry.pose import inv_T

HERE = Path(__file__).resolve().parent
SEQ = "V2_01_easy"
NF = 600 if SMOKE else None
AX = np.ones(3) / np.sqrt(3)                 # body-frame axis of every injected extrinsic error
SIG_EU = [0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3      # chapter 20's first-keyframe prior
RUNS = [("base", 0, 0, 0), ("rot1", 1, 0, 0), ("rot2", 2, 0, 0), ("rot5", 5, 0, 0),
        ("tr2", 0, 0.02, 0), ("tr5", 0, 0.05, 0), ("tr10", 0, 0.10, 0),
        ("td5", 0, 0, 0.005), ("td10", 0, 0, 0.010), ("td20", 0, 0, 0.020), ("td40", 0, 0, 0.040),
        ("td10_goodinit", 0, 0, 0.010), ("tdm10", 0, 0, -0.010)]           # the last two: (post hoc)
INJ = [-0.017, 0.003, 0.010, 0.025]
N_MC = 20
NOISE = vio.Noise()
CH20 = json.loads((HERE.parent / "20-visual-inertial" / ("results.smoke.json" if SMOKE else "results.json")).read_text())["values"]
CH22 = json.loads((HERE.parent / "22-continuous-time" / "results.json").read_text())["values"]


def om3(t):                                  # three-axis body rate for S1, S2, O3 (rad/s)
    return np.array([0.4 * np.sin(0.9 * t), 0.3 * np.cos(0.6 * t + 1), 0.3 + 0.2 * np.sin(1.3 * t)])


def ang_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(log_so3(Ra.T @ Rb))))


# ---------------------------------------------------------------- jobs

def job_frontend(_):
    maps, K, b, T_Br = vo.euroc_rectify(SEQ)
    t_c, files, _, _ = ft.euroc_camera_poses(SEQ)
    if NF:
        t_c, files = t_c[:NF], files[:NF]

    def frames():
        for t, f in zip(t_c, files):
            yield (t, cv2.remap(cv2.imread(str(f), 0), *maps[0], cv2.INTER_LINEAR),
                   cv2.remap(cv2.imread(str(f).replace("cam0", "cam1"), 0), *maps[1], cv2.INTER_LINEAR))
    _, L0, R0 = next(frames())
    return {"tracks": vio.klt_tracks(frames(), vo.stereo_row_offset(L0, R0)), "K": K, "b": b, "T_BC": T_Br}


def job_vio(args):
    name, rot, tr, td, fe = args
    imu = datasets.euroc_imu(SEQ)
    T = calib.perturb(fe["T_BC"], AX, rot, tr)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if name == "td10_goodinit":         # (post hoc) window on shifted stamps, started from the unshifted init
            x0 = calib.init_from_vision(fe["tracks"], fe["K"], fe["b"], T, imu)
            ts, xs = vio.run_window(calib.shift_tracks(fe["tracks"], td), vio.Cam(fe["K"], fe["b"], T, 1.0), x0,
                                    imu=imu, prior_sig=SIG_EU)
        else:
            ts, xs = calib.run_vio(calib.shift_tracks(fe["tracks"], td), fe["K"], fe["b"], T, imu, SIG_EU)
    return {"name": name, "t": ts, "R": np.array([x.R for x in xs]), "p": np.array([x.p for x in xs]),
            "ba": np.array([x.ba for x in xs]), "sec": time.time() - t0,
            "warnings": sorted({f"{x.category.__name__}: {x.message}" for x in w})}


def job_vision(fe):
    TCB = inv_T(fe["T_BC"])
    x0 = vio.State(TCB[:3, :3], TCB[:3, 3], np.zeros(3), np.zeros(3), np.zeros(3))
    ts, xs = vio.run_window(fe["tracks"], vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0), x0, imu=None)
    return ts, np.array([x.R @ fe["T_BC"][:3, :3] for x in xs])


def job_mc(arg):
    seed, scale = arg                       # scale 0.1: (post hoc) the same runs at a tenth of the gyro noise
    R_BC = vio.default_cam().T_BC[:3, :3]
    imu, tc, Rc = calib.simulate_rotation(om3, 30, R_BC, td=0.0125, gyro_sd=scale * NOISE.g * np.sqrt(200.0),
                                          bg=np.array([0.01, -0.02, 0.015]), seed=seed)
    o = calib.calibrate_rotation(tc, Rc, imu, R_BC)
    e = np.r_[o["td"] - 0.0125, log_so3(R_BC @ o["R_BC"].T)]
    return (float(e[0] ** 2 / o["cov"][0, 0]), float(e[1:] @ np.linalg.solve(o["cov"][1:4, 1:4], e[1:])), float(e[0]),
            float(np.sqrt(o["cov"][0, 0])))


def job_window(args):
    t_cam, R_WC, a, b_, REF_RBC = args
    m = (t_cam >= a) & (t_cam < b_)
    o = calib.calibrate_rotation(t_cam[m], R_WC[m], datasets.euroc_imu(SEQ), REF_RBC)
    Mr = calib.marginal_info(o["info"], [1, 2, 3])
    return {"t0": a, "td": o["td"], "sd_td": float(np.sqrt(o["cov"][0, 0])), "err_deg": ang_deg(o["R_BC"], REF_RBC),
            "sd_rot_worst_deg": float(np.degrees(1 / np.sqrt(np.linalg.eigvalsh(Mr)[0]))),
            "sd_rot_best_deg": float(np.degrees(1 / np.sqrt(np.linalg.eigvalsh(Mr)[-1])))}


# ---------------------------------------------------------------- run

t_start = time.time()
POOL = mp.get_context("fork").Pool(24)
a_mc = POOL.map_async(job_mc, [(s_, 1.0) for s_ in range(N_MC)] + [(s_, 0.1) for s_ in range(N_MC)])
FE = POOL.apply(job_frontend, (0,))
REF_RBC = FE["T_BC"][:3, :3]
print(f"front end done, {time.time() - t_start:.0f} s, {len(FE['tracks'])} keyframes")
a_vis = POOL.apply_async(job_vision, (FE,))
a_vio = POOL.map_async(job_vio, [(n, r, tr, td, FE) for n, r, tr, td in RUNS])

R = Results(__file__)
K, b = FE["K"], FE["b"]
fx = K[0, 0]

# ---- S1: noise-free simulation ----
R_BCs = vio.default_cam().T_BC[:3, :3]
BG = np.array([0.01, -0.02, 0.015])
imu_s, tc_s, Rc_s = calib.simulate_rotation(om3, 30, R_BCs, td=0.0125, bg=BG)
o = calib.calibrate_rotation(tc_s, Rc_s, imu_s, exp_so3(np.radians(3) * np.array([1, 1, 0]) / np.sqrt(2)) @ R_BCs)
s1 = (abs(o["td"] - 0.0125), ang_deg(o["R_BC"], R_BCs), np.abs(o["bg"] - BG).max())
R.check("S1 noise-free simulation recovered exactly", s1[0] <= 1e-9 and s1[1] <= 1e-7 and s1[2] <= 1e-9,
        f"t_d error {s1[0]:.1e} s, R_BC {s1[1]:.1e} deg, bias {s1[2]:.1e} rad/s")
R["s1_td_err"], R["s1_rot_err"] = f"{s1[0]:.0e}", f"{s1[1]:.0e}"

# ---- O1-O3: observability on noise-free motions ----
def obs(omega):
    imu_, tc_, Rc_ = calib.simulate_rotation(omega, 30, R_BCs)
    jtj = calib.calibrate_rotation(tc_, Rc_, imu_, R_BCs, iters=1)["jtj"]
    ev_ = np.linalg.eigvalsh(calib.marginal_info(jtj, [1, 2, 3]))
    return ev_[0] / ev_[-1], calib.marginal_info(jtj, [0])[0, 0], jtj[0, 0], ev_[-1]


o1, o2, o3 = obs(lambda t: np.array([np.sin(t), 0, 0])), obs(lambda t: np.array([0.2, -0.3, 0.4])), obs(om3)
ref_td = o3[2]
# (post hoc) with a constant rate every R_BC eigenvalue is at rounding level, so O2's ratio is 0/0; record its largest
# eigenvalue against O3's instead
R["o2_rot_max_rel"] = f"{o2[3] / o3[3]:.0e}"
o1, o2, o3 = [(a, m / ref_td) for a, m, _, _ in (o1, o2, o3)]
R.check("O1 one rotation axis: R_BC unobservable, t_d identifiable", o1[0] <= 1e-9 and o1[1] >= 1e-2,
        f"R_BC eigenvalue ratio {o1[0]:.1e}, t_d kept {o1[1]:.2f} of its information")
R.check("O2 constant rate: t_d unidentifiable", o2[1] <= 1e-9, f"t_d kept {o2[1]:.1e} of its information")
R.check("O3 three-axis motion: both observable", o3[0] >= 1e-2 and o3[1] >= 1e-2,
        f"R_BC eigenvalue ratio {o3[0]:.2f}, t_d kept {o3[1]:.2f}")
for k, v in (("o1", o1), ("o2", o2), ("o3", o3)):
    R[f"{k}_rot_ratio"], R[f"{k}_td_kept"] = f"{v[0]:.0e}" if v[0] < 1e-3 else f"{v[0]:.2f}", \
        f"{v[1]:.0e}" if v[1] < 1e-3 else f"{v[1]:.2f}"

# ---- H1, J1, J2: the pixel model ----
X0 = np.array([0.0, 0.0, 3.0])
w_y = np.array([0.0, 1.0, 0.0])
z0, J0 = calib.project_td(K, np.eye(3), np.zeros(3), w_y, np.zeros(3), X0, 0.0)
z1, _ = calib.project_td(K, np.eye(3), np.zeros(3), w_y, np.zeros(3), X0, 0.010)
hand = fx * 1.0 * 0.010
h1 = (abs(abs(J0[0] * 0.010) - hand), abs(abs(z1[0] - z0[0]) - hand))
R.check("H1 worked example: 10 ms at 1 rad/s, image centre", h1[0] <= 1e-9 and h1[1] <= 0.01,
        f"hand {hand:.4f} px, Jacobian {J0[0] * 0.010:.4f} px, exact {z1[0] - z0[0]:.4f} px")
R["h1_f"], R["h1_hand"], R["h1_exact"] = f"{fx:.2f}", f"{hand:.3f}", f"{abs(z1[0] - z0[0]):.4f}"
R["h1_call"] = f"z = ({z0[0]:.2f}, {z0[1]:.2f}) px, dz/dt_d = ({J0[0]:.2f}, {J0[1]:.2f}) px/s"
print("call site output:", R.values["h1_call"])

rng = np.random.default_rng(21)
j1, j2 = 0.0, 0.0
for _ in range(50):
    Rw, p = exp_so3(rng.normal(0, 0.5, 3)), rng.normal(0, 1, 3)
    X = p + Rw @ np.r_[rng.uniform(-1, 1, 2), rng.uniform(2, 6)]
    w, v, td = rng.normal(0, 0.7, 3), rng.normal(0, 0.5, 3), rng.uniform(-0.03, 0.03)
    _, Jt = calib.project_td(K, Rw, p, w, v, X, td)
    num = (calib.project_td(K, Rw, p, w, v, X, td + 1e-6)[0] - calib.project_td(K, Rw, p, w, v, X, td - 1e-6)[0]) / 2e-6
    j1 = max(j1, np.linalg.norm(Jt - num) / np.linalg.norm(Jt))
    za = calib.project_td(K, Rw, p, w, v, X, 0.0)
    zb = calib.project_td(K, Rw, p, w, v, X, 0.05)[0]
    Vq = calib.feature_velocity(za[0], zb, 0.05)
    j2 = max(j2, np.linalg.norm(Vq - za[1]) / np.linalg.norm(za[1]))
R.check("J1 Jacobian of the pixel model against central differences", j1 <= 1e-6, f"largest relative error {j1:.1e}")
R.check("J2 feature velocity (Qin and Shen) equals the Jacobian (Li and Mourikis)", j2 <= 0.05,
        f"largest relative difference {100 * j2:.2f} % over 50 ms")
R["j1_err"], R["j2_pct"] = f"{j1:.0e}", f"{100 * j2:.1f}"

# ---- answerability from the data alone ----
ti, gy, ac = datasets.euroc_imu(SEQ)
tg, Tg, raw = datasets.euroc_groundtruth(SEQ)
tk = np.array([x[0] for x in FE["tracks"]])
inside = (ti >= tk[0]) & (ti <= tk[-1])
bg_gt = raw[:, 11:14].mean(0)
wB = gy[inside] - bg_gt
wC = wB @ REF_RBC                                     # camera-frame rate: R_CB w_B
w_perp = np.linalg.norm(wC[:, :2], axis=1)            # the part that moves the image centre
shift10 = fx * w_perp * 0.010
vgt = np.linalg.norm(raw[(tg >= tk[0]) & (tg <= tk[-1]), 8:11], axis=1)
R["a_w_med"], R["a_w_p99"], R["a_w_max"] = (f"{x:.2f}" for x in np.percentile(np.linalg.norm(wB, axis=1), [50, 99, 100]))
R["a_shift_med"], R["a_shift_p99"], R["a_shift_max"] = (f"{x:.1f}" for x in np.percentile(shift10, [50, 99, 100]))
R["a_frac_3px"] = f"{100 * np.mean(shift10 > 3.0):.1f}"
R["a_w_3px"] = f"{3.0 / (fx * 0.010):.2f}"
R["a_v_rms"] = f"{np.sqrt(np.mean(vgt ** 2)):.2f}"
R["a_lag10_mm"] = f"{1e3 * np.sqrt(np.mean(vgt ** 2)) * 0.010:.1f}"
R["floor_mm"] = CH20["v201_floor_mm"]
f_mean = ac[inside].mean(0)
R["f_mean"] = ", ".join(f"{x:.2f}" for x in f_mean)
R["n_kf"] = len(FE["tracks"])
R["dur_s"] = f"{tk[-1] - tk[0]:.0f}"
print(f"answerability done, {time.time() - t_start:.0f} s")

# ---- Vicon against the gyro (V1, V2) ----
tv, Tv, T_BS = datasets.euroc_vicon(SEQ)
mv = (tv > tk[0] - 1) & (tv < tk[-1] + 1)
tv_, Rv = tv[mv][::10], Tv[mv][::10, :3, :3]
g_td, g_cost = calib.coarse_offset(tv_, Rv, (ti, gy, ac), np.arange(-0.5, 0.5, 0.005))
ov = calib.calibrate_rotation(tv_, Rv, (ti, gy, ac), T_BS[:3, :3], td0=g_td)
from slamfoundry import eval as ev
from slamfoundry.pose import project_to_SO3
ig, jv = ev.associate(tg, tv[mv], 0.0025, float(CH22["offset_s"]))
R_BS_gt = project_to_SO3(np.einsum("nji,njk->ik", Tg[ig, :3, :3], Tv[mv][jv, :3, :3]) / len(ig))
v1 = abs(ov["td"] - float(CH22["offset_s"]))
v2 = ang_deg(ov["R_BC"], R_BS_gt)
R.check("V1 Vicon-to-IMU offset equals chapter 22's", v1 <= 0.002,
        f"{ov['td']:.4f} s (grid {g_td:.3f} s) against {CH22['offset_s']} s")
R.check("V2 Vicon marker rotation equals the ground truth's", v2 <= 0.5,
        f"{v2:.3f} deg; sensor.yaml is {ang_deg(T_BS[:3, :3], ov['R_BC']):.2f} deg from the estimate")
R["v1_td"], R["v1_td_ms"], R["v1_grid"] = f"{ov['td']:.4f}", f"{1e3 * ov['td']:.1f}", f"{g_td:.3f}"
R["v1_sd_ms"] = f"{1e3 * np.sqrt(ov['cov'][0, 0]):.2f}"
R["v2_deg"], R["v2_yaml_deg"] = f"{v2:.2f}", f"{ang_deg(T_BS[:3, :3], ov['R_BC']):.2f}"

# ---- camera against the gyro (C1-C3), online windows ----
t_vis, R_vis = a_vis.get()
print(f"stereo-only window done, {time.time() - t_start:.0f} s")
imu = (ti, gy, ac)
oc = calib.calibrate_rotation(t_vis, R_vis, imu, REF_RBC)
c2 = ang_deg(oc["R_BC"], REF_RBC)
R.check("C1 camera-IMU offset on V2_01 is zero", abs(oc["td"]) <= 0.002, f"t_d = {1e3 * oc['td']:.2f} ms "
        f"(sd {1e3 * np.sqrt(oc['cov'][0, 0]):.2f} ms)")
R.check("C2 camera rotation equals sensor.yaml", c2 <= 0.5, f"{c2:.3f} deg")
Mr = calib.marginal_info(oc["info"], [1, 2, 3])
evr = np.linalg.eigvalsh(Mr)
oc_mid = calib.calibrate_rotation(t_vis, R_vis, (ti - 0.0025, gy, ac), REF_RBC)    # (post hoc) half a sample back
R["c1_mid_td_ms"] = f"{1e3 * oc_mid['td']:.2f}"
R["c1_td_ms"], R["c1_sd_ms"] = f"{1e3 * oc['td']:.2f}", f"{1e3 * np.sqrt(oc['cov'][0, 0]):.2f}"
R["c2_deg"], R["c_sigma_mrad"], R["c_n"] = f"{c2:.2f}", f"{1e3 * oc['sigma']:.2f}", oc["n"]
R["c_sd_rot_worst_deg"], R["c_sd_rot_best_deg"] = f"{np.degrees(1 / np.sqrt(evr[0])):.3f}", f"{np.degrees(1 / np.sqrt(evr[-1])):.3f}"
R["c_td10_z"] = f"{0.010 / np.sqrt(oc['cov'][0, 0]):.0f}"
inj = []
for d in INJ:
    od = calib.calibrate_rotation(t_vis - d, R_vis, imu, REF_RBC)
    inj.append(od["td"] - oc["td"])
c3 = max(abs(e - d) for e, d in zip(inj, INJ))
R.check("C3 injected offsets recovered", c3 <= 5e-4, ", ".join(f"{1e3 * d:+.0f} -> {1e3 * e:+.2f}" for d, e in zip(INJ, inj)) + " ms")
R["c3_max_ms"] = f"{1e3 * c3:.2f}"
sweep = []
for d in np.arange(-0.040, 0.0401, 0.005):
    od = calib.calibrate_rotation(t_vis - d, R_vis, imu, REF_RBC)
    sweep.append({"inj_ms": round(1e3 * d, 1), "est_ms": round(1e3 * od["td"], 3), "sd_ms": round(1e3 * np.sqrt(od["cov"][0, 0]), 3)})

WIN, STEP = (10.0, 5.0) if SMOKE else (20.0, 5.0)
starts = np.arange(t_vis[0], t_vis[-1] - WIN + 1e-6, STEP)
wins = POOL.map(job_window, [(t_vis, R_vis, a, a + WIN, REF_RBC) for a in starts])
for w_ in wins:
    w_["t0"] = float(w_["t0"] - t_vis[0])
R["win_s"], R["win_n"] = f"{WIN:.0f}", len(wins)
R["win_sd_td_min"], R["win_sd_td_max"] = (f"{1e3 * f([w_['sd_td'] for w_ in wins]):.2f}" for f in (min, max))
R["win_rot_worst_min"], R["win_rot_worst_max"] = (f"{f([w_['sd_rot_worst_deg'] for w_ in wins]):.2f}" for f in (min, max))
R["win_frac_td10"] = f"{100 * np.mean([0.010 > 3 * w_['sd_td'] for w_ in wins]):.0f}"

# ---- F1: the rotation residual of a 10 ms offset ----
x0 = np.r_[0.0, np.zeros(3), oc["bg"]]
r_base = np.linalg.norm(calib.rot_residuals(x0, oc["t_cam"], R_vis[np.isin(t_vis, oc["t_cam"])], imu, oc["R_BC"]), axis=1)
r_10 = np.linalg.norm(calib.rot_residuals(x0, oc["t_cam"] - 0.010, R_vis[np.isin(t_vis, oc["t_cam"])], imu, oc["R_BC"]), axis=1)
tc_ = oc["t_cam"]
wk = np.array([np.mean(gy[(ti >= a) & (ti < b_)] - oc["bg"], 0) for a, b_ in zip(tc_[:-1], tc_[1:])])
dw = np.r_[np.nan, np.linalg.norm(np.diff(wk, axis=0), axis=1)]
wmag = np.linalg.norm(wk, axis=1)
ok = np.isfinite(dw)
inc = (r_10 - r_base)[ok]
q95, q50 = np.quantile(dw[ok], 0.95), np.quantile(dw[ok], 0.5)
hi, lo = inc[dw[ok] >= q95].mean(), inc[dw[ok] <= q50].mean()
R.check("F1 the 10 ms residual sits at the largest rate changes", hi >= 2 * lo,
        f"mean increase {1e3 * hi:.2f} mrad (top 5 % of |dw|, above {q95:.2f} rad/s) against {1e3 * lo:.3f} mrad "
        f"(lower half)")
R["f1_hi_mrad"], R["f1_lo_mrad"], R["f1_q95"] = f"{1e3 * hi:.2f}", f"{1e3 * lo:.3f}", f"{q95:.2f}"
R["f1_ratio"] = f"{hi / max(lo, 1e-12):.0f}"
R["f1_sigma_mrad"] = f"{1e3 * oc['sigma']:.2f}"
R["f1_pred_hi_mrad"] = f"{1e3 * 0.010 * np.mean(dw[ok][dw[ok] >= q95]):.2f}"
kmax = int(np.nanargmax(np.where(ok, r_10 - r_base, -np.inf)))
R["f1_tmax"], R["f1_wmax"] = f"{tc_[kmax + 1] - tc_[0]:.1f}", f"{wmag[kmax]:.2f}"
R["f1_dwmax"], R["f1_incmax_mrad"] = f"{dw[kmax]:.2f}", f"{1e3 * (r_10 - r_base)[kmax]:.1f}"

# ---- S2: Monte Carlo ----
mc_all = np.array(a_mc.get())
mc, mc_low = mc_all[:N_MC], mc_all[N_MC:]
R["s2_sd_ratio"] = f"{mc[:, 2].std() / mc[:, 3].mean():.2f}"                 # (post hoc) spread over reported sd
R["s2_sd_ratio_low"] = f"{mc_low[:, 2].std() / mc_low[:, 3].mean():.2f}"     # (post hoc) at a tenth of the noise
for i, (name, dof) in enumerate((("t_d", 1), ("R_BC", 3))):
    lo_, hi_ = chi2.ppf([0.005, 0.995], dof * N_MC) / N_MC
    R.check(f"S2 {name} NEES inside the 99 % band", lo_ <= mc[:, i].mean() <= hi_,
            f"mean {mc[:, i].mean():.2f}, band {lo_:.2f} to {hi_:.2f} ({N_MC} runs)")
    R[f"s2_nees_{'td' if i == 0 else 'rot'}"] = f"{mc[:, i].mean():.2f}"

# ---- the window with injected errors (M1, M2) ----
VIO = {e["name"]: e for e in a_vio.get()}
POOL.close()
print(f"windows done, {time.time() - t_start:.0f} s")
for e in VIO.values():
    for wmsg in e["warnings"]:
        print(f"WARNING in {e['name']}: {wmsg}")
R["warnings"] = sum(len(e["warnings"]) for e in VIO.values())


def T_of(e):
    T = np.tile(np.eye(4), (len(e["t"]), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = e["R"], e["p"]
    return T


rows = []
for name, rot, tr, td in RUNS:
    e = VIO[name]
    sc = repro.score(tg, Tg, e["t"], T_of(e), "se3", 0.01)
    sct = repro.score(tg, Tg, e["t"], T_of(e), "se3", 0.01, offset=td)
    half = e["t"] >= e["t"][len(e["t"]) // 2]
    rows.append({"name": name, "rot_deg": rot, "tr_cm": 100 * tr, "td_ms": 1e3 * td, "ate_mm": 1e3 * sc["ate"],
                 "ate_true_mm": 1e3 * sct["ate"], "ba": e["ba"][half].mean(0), "sec": e["sec"]})
    R[f"{name}_mm"], R[f"{name}_true_mm"] = f"{1e3 * sc['ate']:.1f}", f"{1e3 * sct['ate']:.1f}"
row = {r_["name"]: r_ for r_ in rows}
base = row["base"]["ate_mm"]
R.check("M1 rebuilt window equals chapter 20's", abs(base - float(CH20["v201_tight_mm"])) <= 1.0,
        f"{base:.1f} mm against {CH20['v201_tight_mm']} mm")
d10 = row["td10"]["ate_mm"] - base
R.check("M2 a 10 ms offset stays below the reference floor", abs(d10) < float(CH20["v201_floor_mm"]),
        f"ATE {row['td10']['ate_mm']:.1f} mm against {base:.1f} mm (change {d10:+.1f}, floor {CH20['v201_floor_mm']} mm)")
R["m2_change_mm"] = f"{d10:+.1f}"
vrms = float(R.values["a_v_rms"])
for name in ("td5", "td10", "td20", "td40"):
    td = row[name]["td_ms"] / 1e3
    R[f"{name}_pred_mm"] = f"{np.hypot(row[name]['ate_true_mm'], 1e3 * vrms * td):.1f}"
for name in ("rot1", "rot2", "rot5"):
    d = np.radians(row[name]["rot_deg"]) * AX
    pred = -np.cross(d, f_mean)
    meas = row[name]["ba"] - row["base"]["ba"]
    R[f"{name}_dba"] = ", ".join(f"{x:.3f}" for x in meas)
    R[f"{name}_dba_pred"] = ", ".join(f"{x:.3f}" for x in pred)
    R[f"{name}_dba_frac"] = f"{float(meas @ pred / (pred @ pred)):.2f}"
R["vio_sec"] = f"{np.median([r_['sec'] for r_ in rows]):.0f}"

# transfer residual: baseline against 10 ms, per keyframe
tr_b = calib.transfer_residual(FE["tracks"], K, b, FE["T_BC"], VIO["base"]["t"], VIO["base"]["R"], VIO["base"]["p"])
tr_10 = calib.transfer_residual(calib.shift_tracks(FE["tracks"], 0.010), K, b, FE["T_BC"], VIO["td10"]["t"],
                                VIO["td10"]["R"], VIO["td10"]["p"])
R["tr_base_med"], R["tr_10_med"] = f"{np.median(tr_b[1]):.2f}", f"{np.median(tr_10[1]):.2f}"
n_ = min(len(tr_b[1]), len(tr_10[1]))
R["tr_diff_p99"] = f"{np.percentile(tr_10[1][:n_] - tr_b[1][:n_], 99):.2f}"

# ---------------------------------------------------------------- figures and data
R.data("sweep", {"rot": sweep, "vio": [{k: v for k, v in r_.items() if k != "ba"} for r_ in rows]})
step = max(1, int(round(0.05 / np.median(np.diff(ti)))))
R.data("shift", {"fx": fx, "t": np.round(ti[inside][::step] - tk[0], 2).tolist(),
                 "w": np.round(w_perp[::step], 3).tolist()})
R.data("windows", wins)

f, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for a_, key, fam, lab in ((ax[0], "rot_deg", ["base", "rot1", "rot2", "rot5"], "rotation error (deg)"),
                          (ax[1], "tr_cm", ["base", "tr2", "tr5", "tr10"], "translation error (cm)"),
                          (ax[2], "td_ms", ["base", "td5", "td10", "td20", "td40"], "time offset (ms)")):
    xs_ = [row[n][key] for n in fam]
    a_.plot(xs_, [row[n]["ate_mm"] for n in fam], "o-", color=C[0], label="ATE at the stamps")
    if key == "td_ms":
        a_.plot(xs_, [row[n]["ate_true_mm"] for n in fam], "s--", color=C[1], label="ATE at the true times")
        a_.legend(loc="upper left")
    a_.axhspan(base - float(CH20["v201_floor_mm"]), base + float(CH20["v201_floor_mm"]), color="#e5e5e5", zorder=0)
    a_.set_xlabel(lab)
ax[0].set_ylabel("ATE on V2_01 (mm)")
ax[0].text(0.02, 0.95, "grey: baseline ± reference floor", transform=ax[0].transAxes, fontsize=8, va="top")
R.fig(f, "inject")

f, ax = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
tt = tc_[1:] - tc_[0]
top = 14.0                                            # mrad; the landing is far above, for both stamps
ax[0].plot(tt, 1e3 * r_10, color=C[1], lw=0.9, label="stamps 10 ms early")
ax[0].plot(tt, 1e3 * r_base, color=C[0], lw=0.9, label="stamps right")
ax[0].plot(tt[kmax], 1e3 * r_10[kmax] + 0.7, "v", color=REF, ms=7)
ax[0].text(tt[int(np.argmax(r_base))] - 2, 0.72 * top, f"both go up\nto about {1e2 * round(10 * r_base.max()):.0f} mrad", ha="right", fontsize=9)
ax[0].set(ylim=(0, top), xlabel="time in V2_01 (s)", ylabel="rotation residual (mrad)")
ax[0].legend(loc="upper left", ncols=2)
ax[1].plot(dw[ok], 1e3 * inc, ".", color=C[1], ms=4, alpha=0.6, label="one interval")
xl = np.array([0.0, 0.8])
ax[1].plot(xl, 10 * xl, color=REF, lw=1.5, label="change of rate × 10 ms")
ax[1].plot(dw[kmax], 1e3 * (r_10 - r_base)[kmax], "v", color=REF, ms=7)
ax[1].set(xlim=xl, ylim=(-3, 9), xlabel="change of rate between intervals (rad/s)", ylabel="rise of the residual (mrad)")
ax[1].legend(loc="upper left")
R.fig(f, "residual")

f, ax = plt.subplots(figsize=(9, 3))
ax.plot(ti[inside] - tk[0], shift10, color=C[0], lw=0.6)
ax.axhline(1.0, color=REF, ls="--", lw=0.8)
ax.axhline(3.0, color=REF, ls=":", lw=0.8)
ax.text(1, 1.1, "1 px", fontsize=8)
ax.text(1, 3.1, "3 px", fontsize=8)
ax.set_xlabel("time in V2_01 (s)")
ax.set_ylabel("image-centre shift for 10 ms (px)")
R.fig(f, "shift")

f, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, layout="constrained")
tw = [w_["t0"] + WIN / 2 for w_ in wins]
ax[0].plot(tw, [1e3 * w_["sd_td"] for w_ in wins], "o-", color=C[0])
ax[0].set(ylim=(0, 0.2), ylabel="sd of the time offset (ms)")
ax[1].plot(tw, [w_["sd_rot_worst_deg"] for w_ in wins], "o-", color=C[0], label="weakest direction")
ax[1].plot(tw, [w_["sd_rot_best_deg"] for w_ in wins], "s--", color=C[1], label="strongest direction")
ax[1].set(ylim=(0, 0.16), ylabel="sd of the extrinsic rotation (deg)")
ax[1].legend(loc="upper left", ncols=2, fontsize=9)
for a_ in ax:
    a_.set_xlabel(f"centre of the {WIN:.0f} s window (s)")
R.fig(f, "windows")

# ---- the reader's exercise data: features with a known offset ----
rng = np.random.default_rng(2121)
ex = {"K": K.tolist(), "td_true": 0.015, "obs": []}
for _ in range(40):
    Rw, p = exp_so3(rng.normal(0, 0.5, 3)), rng.normal(0, 1, 3)
    w, v = rng.normal(0, 0.6, 3), rng.normal(0, 0.4, 3)
    X = p + Rw @ np.r_[rng.uniform(-1, 1, 2), rng.uniform(2, 6)]
    z = calib.project_td(K, Rw, p, w, v, X, 0.015)[0] + rng.normal(0, 0.3, 2)
    ex["obs"].append({"R": Rw.tolist(), "p": p.tolist(), "w": w.tolist(), "v": v.tolist(), "X": X.tolist(), "z": z.tolist()})
R.data("exercise", ex)
tdx = 0.0
for _ in range(6):
    rr, jj = [], []
    for o_ in ex["obs"]:
        zz, Jz = calib.project_td(K, *(np.array(o_[k]) for k in ("R", "p", "w", "v", "X")), tdx)
        rr.append(zz - np.array(o_["z"])); jj.append(Jz)
    rr, jj = np.concatenate(rr), np.concatenate(jj)
    tdx -= jj @ rr / (jj @ jj)
R["ex_td_ms"] = f"{1e3 * tdx:.3f}"
R["ex_sd_ms"] = f"{1e3 * 0.3 / np.sqrt(jj @ jj):.3f}"
o_ = ex["obs"][0]
R["ex_jac0"] = f"{calib.project_td(K, *(np.array(o_[k]) for k in ('R', 'p', 'w', 'v', 'X')), 0.0)[1][0]:.4f}"

R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
if (HERE / "stamps.json").exists():
    R.add_diagnostic("stamps")
R.write()
