"""Chapter 20 lab: visual-inertial initialisation, a sliding window against an MSCKF, observability and FEJ, and
milestone M3 on EuRoC V2_01 and V2_02 against ORB-SLAM3 stereo-inertial.

Development before this script (declared, not hidden): prototypes on simulated data and on the first 30 s of V2_01
fixed the window's marginalisation policy, the behind-camera guard, the symmetrisation of the filter covariance and
the PnP start of the stereo-only window (ledger.md, entries D1 to D4). A 30 s, 12-run NEES prototype of the MSCKF
showed std and FEJ alike; N1 and N2 below were written after it, with the answerability arithmetic in the chapter.

Criteria, written before the first run of this script (2026-12-17). Independent answers in brackets.
  S1 noise-free simulation: the IMU factor at the true states is zero to 1e-9 [exact truth by construction]
  S2 noise-free simulation, 3 s: the window started at the truth stays there, position error <= 1e-6 m [same]
  H1 the worked example (three keyframes, 2 m/s^2, true scale 2): align returns s = 2 and v = (0, 1, 2) m/s to 1e-9
     [hand calculation in the chapter]
  I1 noise-free figure eight, first 2 s: free-scale alignment gives |s - 1| <= 1e-6 and |g - g_W| <= 1e-6 m/s^2
     [exact truth]
  I2 noise-free constant velocity, first 2 s: smallest singular value of the column-scaled alignment system at most
     1e-6 of the figure eight's [SLAM Handbook Table 11.1: constant acceleration leaves the scale unobservable]
  I3 EuRoC, each sequence, first 2 s: gyro bias from vision within 5 mrad/s per axis of the ground-truth bias
     [EuRoC state_groundtruth_estimate0]
  F1 (the failure) EuRoC, free-scale alignment on 2 s windows every 0.5 s along the stereo-only trajectory (true scale
     1): the median |s - 1| of the third of windows with the least acceleration is at least twice that of the third
     with the most [prediction from eq-scale-hand]
  O1 simulation, ideal linearisation (true states): the 4 smallest singular values of the observability matrix are
     below 1e-12 of the largest, the 5th is at least 1e6 times the 4th, and the numerical null space is within 1e-6
     rad of the analytic one [Huang et al. 2014 eq. 21; Handbook eq. 11.51]
  O2 the same features through the standard MSCKF: exactly 3 singular values below 1e-12 [Huang et al. 2014, p. 4]
  O3 through the FEJ MSCKF: 4 below 1e-12, null space within 1e-6 rad of the analytic one at the first estimates
  N1 16 Monte Carlo runs: the FEJ filter's mean pose NEES (6 dof) at the last frame lies inside the chi^2 99 % band
  N2 the same runs: the standard filter's mean pose NEES at the last frame differs from FEJ's by less than half the
     band width (prediction from O2's size: the spurious information is too small to show on EuRoC-grade noise)
  W1 simulation: the window's position RMSE is below the MSCKF's on the same data [prediction]
  E1 the front end's rectified row offset on V2_01 equals chapter 10's within 0.05 px [chapter 10 results.json]
  E2 every keyframe interval holds IMU samples adding up to its length within 2.5 ms [timestamp accounting]
  R1 ORB-SLAM3 stereo-inertial (this chapter's runs): the median ATE of each sequence lies inside the range of chapter
     35's ten runs [chapter 35 results.json]
  A1 answerability: the ATE floor set by the reference (largest of chapter 02's Vicon-to-ground-truth ATE and the
     marker lever arm times chapter 22's extrinsic error) is below a third of the M3 bound on each sequence
  L1 tightly coupled window ATE below the loosely coupled EKF's on each sequence [prediction]
  M3 milestone: the window's ATE (SE(3) alignment of positions, every keyframe paired with ground truth within 10 ms)
     is at most 4 times the median ATE of ORB-SLAM3 stereo-inertial (5 runs, same alignment) on V2_01 and V2_02.
     The factor: Geneva et al. 2020 Table II puts open stereo VIO without loop closure at 1.4 to 3.4 times
     ORB-SLAM3's numbers on these two sequences (OpenVINS) and up to 12 times (S-MSCKF)
Registered after the decision of 2026-12-20 (I2, W1 and M3 retired; derivations at the code):
  I2r a constant-velocity flight with no rotation and t_BC = 0, its truth written in closed form (no integration):
      the smallest singular value of the column-scaled alignment system is at most the float-rounding bound
      ||E||_F + max(m, n) eps sigma_max, E bounded entry by entry from the operations that built it
  W1r 16 simulated flights on seeds 500 to 515 (W1 used seed 7): the 95 % t-interval of the paired difference
      window RMSE minus MSCKF RMSE lies below zero
  M3r milestone M3 with the reference protocol changed: ORB-SLAM3 stereo-inertial with loop closing off
      (loopClosing: 0, run_orbslam3.py --mode si_noloop), at least 10 runs; the window's ATE over the median of those
      runs, with the median's distribution-free 95 % interval, must have its upper end at most 4 (the factor and its
      derivation unchanged); no run may report a loop or a merge; only runs that started with the 1-minute load below
      the core count count. Judged since the slamfoundry IMU hold fix of 2026-12-20 (ledger.md); before it the script
      recorded the reference runs and the status only
Smoke: V2_01's first 600 frames (30 s) and the ORB-SLAM3 smoke runs, simulations of 15 s, the same 16 NEES runs, the
same 16 W1r seeds and the same number of ORB-SLAM3 runs for M3r.
Run: python chapters/20-visual-inertial/run_orbslam3.py --mode si --runs 5 (once), then this script [--smoke].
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
from scipy.linalg import subspace_angles
from scipy.stats import binom, chi2, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import vio, vo, datasets, repro, preint as pre, features as ft
from slamfoundry.lie import log_so3, exp_so3
from slamfoundry.pose import inv_T

HERE = Path(__file__).resolve().parent
EXTRA = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
SEQS = ["V2_01_easy"] if SMOKE else ["V2_01_easy", "V2_02_medium"]
NF = 600 if SMOKE else None
SIM_T = 15.0 if SMOKE else 60.0
N_MC = 16
REC_T = 3.0 if SMOKE else 5.0
N_INIT = 21                          # keyframes in an initialisation window: 2 s at 10 Hz
FACTOR = 4.0
M3R_JUDGE = True                     # the slamfoundry IMU hold fix is in (ledger.md, 2026-12-20); False skipped M3r
P0_SD = np.r_[np.full(3, 1e-3), np.full(3, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)]
# first-keyframe prior on EuRoC. sigma_ba from 0.05 to 0.5 changes the ATE by about 1 mm (bias_prior.py; ledger.md, 2026-12-25)
SIG_EU = [0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3
CH = {c: json.loads((HERE.parent / c / "results.json").read_text())["values"]
      for c in ("02-scoring", "10-visual-odometry", "22-continuous-time", "35-reproducing-a-paper")}


def Tm(xs):
    T = np.tile(np.eye(4), (len(xs), 1, 1))
    T[:, :3, :3] = [x.R for x in xs]
    T[:, :3, 3] = [x.p for x in xs]
    return T


def sim_frames(sim):
    return [(k * sim.dt, ids, z) for k, ids, z in sim.frames]


# ---------------------------------------------------------------- jobs (run in parallel)

def job_mc(seed):
    """One Monte Carlo run: the initial estimate drawn from P0, then the standard and the FEJ MSCKF."""
    sim = vio.simulate(SIM_T, seed=100 + seed)
    fr, ks = sim_frames(sim), [f[0] for f in sim.frames]
    e0 = np.random.default_rng(seed).normal(0, P0_SD)
    xt = vio.sim_state(sim, 0)
    x0 = vio.State(exp_so3(-e0[:3]) @ xt.R, xt.p - e0[3:6], xt.v - e0[6:9], xt.bg - e0[9:12], xt.ba - e0[12:15])
    out = {}
    for name, fej in (("std", False), ("fej", True)):
        _, xs, Ps, _ = vio.run_msckf(fr, sim.cam, x0, np.diag(P0_SD**2), (sim.t, sim.gyro, sim.acc), fej=fej)
        n, y = [], []
        for x, k, P in zip(xs, ks, Ps):
            e = np.r_[log_so3(sim.R[k] @ x.R.T), sim.p[k] - x.p]
            n.append(e @ np.linalg.solve(P, e)); y.append(e[2] ** 2 / P[2, 2])
        out[name] = (np.array(n), np.array(y))
    return out


def job_obs(_):
    """Observability matrices of the first REC_T seconds: the standard and FEJ MSCKF's own Jacobians, and the same
    features at the true states."""
    sim = vio.simulate(10.0, seed=1)
    x0 = vio.sim_state(sim, 0)
    P0 = np.diag(P0_SD**2)
    out = {}
    for name, fej in (("std", False), ("fej", True)):
        _, _, _, f = vio.run_msckf(sim_frames(sim), sim.cam, x0, P0, (sim.t, sim.gyro, sim.acc), fej=fej,
                                   record_until=REC_T)
        M = vio.obs_matrix(f.Phi, f.meas)
        _, sv, Vt = np.linalg.svd(M)
        N = vio.null_basis(x0.R, x0.p, x0.v, [X for _, X, _ in f.meas])
        out[name] = {"sv": sv / sv[0], "angle": float(subspace_angles(Vt[-4:].T, N).max()), "shape": M.shape}
        if fej:
            Phis, meas = vio.truth_records(sim, f.meas)
            Mt = vio.obs_matrix(Phis, meas)
            _, svt, Vtt = np.linalg.svd(Mt)
            Nt = vio.null_basis(sim.R[0], sim.p[0], sim.v[0], [X for _, X, _ in meas])
            out["truth"] = {"sv": svt / svt[0], "angle": float(subspace_angles(Vtt[-4:].T, Nt).max()), "shape": Mt.shape}
            # one feature's blocks for the exercise: Hx, Hf, r of a single track at the first-estimate linearisation
            tr, X, bl = f.meas[0]
            out["ex"] = {"Hth": [b[1].tolist() for b in bl], "Hp": [b[2].tolist() for b in bl],
                         "Hf": [b[3].tolist() for b in bl]}
    return out


def job_simcmp(_):
    """The window and the FEJ MSCKF on the same simulated flight, both started at the truth."""
    sim = vio.simulate(SIM_T, seed=7)
    fr, ks = sim_frames(sim), np.array([f[0] for f in sim.frames])
    imu, x0 = (sim.t, sim.gyro, sim.acc), vio.sim_state(sim, 0)
    out = {}
    t0 = time.time()
    _, xw = vio.run_window(fr, sim.cam, x0, imu=imu)
    out["win_s"] = time.time() - t0
    t0 = time.time()
    _, xm, _, _ = vio.run_msckf(fr, sim.cam, x0, np.diag(P0_SD**2), imu, fej=True)
    out["msckf_s"] = time.time() - t0
    out["win_rmse"] = float(np.sqrt(np.mean([np.sum((x.p - sim.p[k]) ** 2) for x, k in zip(xw, ks)])))
    out["msckf_rmse"] = float(np.sqrt(np.mean([np.sum((x.p - sim.p[k]) ** 2) for x, k in zip(xm, ks)])))
    out["n_kf"] = len(fr)
    _, xw2 = vio.run_window(fr, sim.cam, x0, imu=imu, n_win=20)          # (post hoc) W1 diagnostic: a 2 s window
    out["win20_rmse"] = float(np.sqrt(np.mean([np.sum((x.p - sim.p[k]) ** 2) for x, k in zip(xw2, ks)])))
    out["win_err"] = [float(np.linalg.norm(x.p - sim.p[k])) for x, k in zip(xw, ks)]
    out["msckf_err"] = [float(np.linalg.norm(x.p - sim.p[k])) for x, k in zip(xm, ks)]
    return out


W1R_SEEDS = list(range(500, 516))


def job_w1r(seed):
    """W1r: the window and the FEJ MSCKF on one held-out simulated flight, both started at the truth."""
    sim = vio.simulate(SIM_T, seed=seed)
    fr, ks = sim_frames(sim), np.array([f[0] for f in sim.frames])
    imu, x0 = (sim.t, sim.gyro, sim.acc), vio.sim_state(sim, 0)
    _, xw = vio.run_window(fr, sim.cam, x0, imu=imu)
    _, xm, _, _ = vio.run_msckf(fr, sim.cam, x0, np.diag(P0_SD**2), imu, fej=True)
    return (float(np.sqrt(np.mean([np.sum((x.p - sim.p[k]) ** 2) for x, k in zip(xw, ks)]))),
            float(np.sqrt(np.mean([np.sum((x.p - sim.p[k]) ** 2) for x, k in zip(xm, ks)]))))


def job_siminit(_):
    """Known-answer tests of the initialisation on noise-free data, and the constant-velocity case with noise."""
    out = {}
    for kind in ("figure8", "const"):
        for noisy in (False, True):
            sim = vio.simulate(3.0, kind=kind, seed=3, noise=vio.Noise() if noisy else None,
                               sigma_px=1.0 if noisy else 0.0, walk=noisy)
            ks = [f[0] for f in sim.frames][:N_INIT]
            Tbc = sim.cam.T_BC
            R_B = sim.R[ks]
            pc = np.einsum("nij,j->ni", R_B, Tbc[:3, 3]) + sim.p[ks]
            pims = [pre.preintegrate(sim.gyro[a:b + 1], sim.acc[a:b + 1], sim.dt, sim.bg[a], sim.ba[a]) for a, b in zip(ks, ks[1:])]
            al = vio.align(R_B, pc, pims, Tbc[:3, 3])
            acc = np.diff(sim.v[ks], axis=0) / np.diff(ks)[:, None] / sim.dt      # (post hoc) true mean acceleration
            out[(kind, noisy)] = {"s": al["s"], "g_err": float(np.linalg.norm(al["g"] - vio.GW)), "sv_min": float(al["sv"][-1]),
                                  "acc_rms": float(np.sqrt(np.mean(np.sum(acc ** 2, 1)))),
                                  "sv_nolever": float(vio.align(R_B, pc - np.einsum("nij,j->ni", R_B, Tbc[:3, 3]), pims,
                                                                np.zeros(3))["sv"][-1]) if not noisy else None}
    # S1, S2: the IMU factor at the truth and the window started at the truth, noise-free
    sim = vio.simulate(3.0, noise=None, sigma_px=0.0, walk=False)
    ks = [f[0] for f in sim.frames]
    r = max(np.abs(pre.residual(sim.R[a], sim.v[a], sim.p[a], sim.R[b], sim.v[b], sim.p[b],
                                pre.preintegrate(sim.gyro[a:b + 1], sim.acc[a:b + 1], sim.dt, sim.bg[a], sim.ba[a]),
                                sim.bg[a], sim.ba[a])).max() for a, b in zip(ks, ks[1:]))
    _, xw = vio.run_window(sim_frames(sim), sim.cam, vio.sim_state(sim, 0), imu=(sim.t, sim.gyro, sim.acc))
    out["s1"] = float(r)
    out["s2"] = float(max(np.linalg.norm(x.p - sim.p[k]) for x, k in zip(xw, ks)))
    return out


def euroc_load(seq):
    maps, K, b, T_Br = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)
    if NF:
        t_c, files = t_c[:NF], files[:NF]
    return maps, K, b, T_Br, t_c, files


def job_frontend(seq):
    maps, K, b, T_Br, t_c, files = euroc_load(seq)

    def frames():
        for t, f in zip(t_c, files):
            yield (t, cv2.remap(cv2.imread(str(f), 0), *maps[0], cv2.INTER_LINEAR),
                   cv2.remap(cv2.imread(str(f).replace("cam0", "cam1"), 0), *maps[1], cv2.INTER_LINEAR))
    t0 = time.time()
    _, L0, R0 = next(frames())
    ro = vo.stereo_row_offset(L0, R0)
    tracks = vio.klt_tracks(frames(), ro)
    return {"tracks": tracks, "K": K, "b": b, "T_BC": T_Br, "row_offset": ro, "sec": time.time() - t0}


def init_from_vision(fe, imu):
    """eq-gyro-bias then eq-align with s = 1 (stereo is metric), on a stereo-only window over the first 2 s."""
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    TCB = inv_T(fe["T_BC"])
    x0v = vio.State(TCB[:3, :3], TCB[:3, 3], np.zeros(3), np.zeros(3), np.zeros(3))
    tr = fe["tracks"][:N_INIT]
    tv, xv = vio.run_window(tr, cam, x0v, imu=None)
    R_B = np.array([x.R for x in xv])
    pc = np.array([x.R @ fe["T_BC"][:3, 3] + x.p for x in xv])
    bg = np.zeros(3)
    for _ in range(2):
        pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(len(tv) - 1)]
        bg = vio.gyro_bias(R_B, pims)
    pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(len(tv) - 1)]
    al = vio.align(R_B, pc, pims, fe["T_BC"][:3, 3], s=1.0)
    alf = vio.align(R_B, pc, pims, fe["T_BC"][:3, 3])
    Rw = vio.gravity_rotation(al["g"])
    x0 = vio.State(Rw @ xv[0].R, Rw @ xv[0].p, Rw @ al["v"][0], bg, np.zeros(3))
    return {"x0": x0, "Rw": Rw, "bg": bg, "g": al["g"], "s_free": alf["s"], "t0": tv[0],
            "ex": {"R_B": R_B.tolist(), "pc": pc.tolist(), "t_BC": fe["T_BC"][:3, 3].tolist(),
                   "dR": [m.dR.tolist() for m in pims], "dv": [m.dv.tolist() for m in pims],
                   "dp": [m.dp.tolist() for m in pims], "dt": [m.dt for m in pims]}}


def job_estimator(args):
    seq, kind, fe = args
    imu = datasets.euroc_imu(seq)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    init = init_from_vision(fe, imu)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        if kind == "tight":
            ts, xs = vio.run_window(fe["tracks"], cam, init["x0"], imu=imu, prior_sig=SIG_EU)
        elif kind == "tight20":                    # (post hoc, after M3 failed on V2_02) a 2 s window
            ts, xs = vio.run_window(fe["tracks"], cam, init["x0"], imu=imu, prior_sig=SIG_EU, n_win=20)
        elif kind == "tight_gtba":                 # (post hoc) started at EuRoC's accelerometer bias
            tg, _, raw = datasets.euroc_groundtruth(seq)
            x = init["x0"]
            x0 = vio.State(x.R, x.p, x.v, x.bg, raw[int(np.argmin(np.abs(tg - init["t0"]))), 14:17])
            ts, xs = vio.run_window(fe["tracks"], cam, x0, imu=imu, prior_sig=SIG_EU)
        elif kind == "msckf":
            ts, xs, _, _ = vio.run_msckf(fe["tracks"], cam, init["x0"], np.diag(np.asarray(SIG_EU) ** 2), imu, fej=True)
        else:                                      # stereo-only window, in its own first-camera world
            TCB = inv_T(fe["T_BC"])
            ts, xs = vio.run_window(fe["tracks"], cam, vio.State(TCB[:3, :3], TCB[:3, 3], np.zeros(3), np.zeros(3),
                                                                  np.zeros(3)), imu=None)
    return {"seq": seq, "kind": kind, "t": ts, "x": xs, "sec": time.time() - t0, "init": init,
            "warnings": sorted({f"{x.category.__name__}: {x.message}" for x in w})}


# ---------------------------------------------------------------- run

t_start = time.time()
POOL = mp.get_context("fork").Pool(min(24, N_MC + 6))
a_mc = POOL.map_async(job_mc, range(N_MC))
a_obs = POOL.apply_async(job_obs, (0,))
a_cmp = POOL.apply_async(job_simcmp, (0,))
a_init = POOL.apply_async(job_siminit, (0,))
a_w1r = POOL.map_async(job_w1r, W1R_SEEDS)
FE = dict(zip(SEQS, POOL.map(job_frontend, SEQS)))
print(f"front end done, {time.time() - t_start:.0f} s")
EST = POOL.map(job_estimator, [(s, k, FE[s]) for s in SEQS for k in ("tight", "msckf", "vision")] +
               [(SEQS[-1], k, FE[SEQS[-1]]) for k in ("tight20", "tight_gtba")])
EST = {(e["seq"], e["kind"]): e for e in EST}
print(f"estimators done, {time.time() - t_start:.0f} s")
MC, OBS, CMP, SINIT, W1R = a_mc.get(), a_obs.get(), a_cmp.get(), a_init.get(), np.array(a_w1r.get())
POOL.close()

R = Results(__file__)
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
for (s, k), e in EST.items():
    for wmsg in e["warnings"]:
        print(f"WARNING in {s} {k}: {wmsg}")

# ---- S1, S2, H1, I1, I2 ----
R.check("S1 IMU factor zero at the simulated truth", SINIT["s1"] <= 1e-9, f"max |r| = {SINIT['s1']:.1e}")
R.check("S2 window stays at the noise-free truth", SINIT["s2"] <= 1e-6, f"max position error {SINIT['s2']:.1e} m")
R["s1_max"], R["s2_max"] = f"{SINIT['s1']:.0e}", f"{SINIT['s2']:.0e}"

dt_h, n_h = 0.005, 100                                 # the worked example: 0.5 s intervals, 2 m/s^2 along x
pim_h = pre.preintegrate(np.zeros((n_h + 1, 3)), np.tile([2.0, 0.0, 9.81], (n_h + 1, 1)), dt_h, np.zeros(3), np.zeros(3))
hand = vio.align(np.tile(np.eye(3), (3, 1, 1)), np.array([[0, 0, 0], [0.125, 0, 0], [0.5, 0, 0.0]]), [pim_h, pim_h],
                 np.zeros(3), g=vio.GW)
call_out = f"s = {hand['s']:.6f}, v_x = {np.round(hand['v'][:, 0], 6).tolist()} m/s"
print("call site output:", call_out)
R.check("H1 worked example: scale and velocities", abs(hand["s"] - 2) < 1e-9 and
        np.abs(hand["v"] - [[0, 0, 0], [1, 0, 0], [2, 0, 0]]).max() < 1e-9, call_out)
R["h1_out"] = call_out
R["h1_dp"], R["h1_dv"] = f"{pim_h.dp[0]:.4f}", f"{pim_h.dv[0]:.4f}"
fig8, cv = SINIT[("figure8", False)], SINIT[("const", False)]
R.check("I1 alignment exact on the noise-free figure eight", abs(fig8["s"] - 1) <= 1e-6 and fig8["g_err"] <= 1e-6,
        f"|s - 1| = {abs(fig8['s'] - 1):.1e}, |g - g_W| = {fig8['g_err']:.1e}")
R["i1_s_err"] = f"{abs(fig8['s'] - 1):.0e}"
ratio_sv = cv["sv_min"] / fig8["sv_min"]
R.check("I2 constant velocity leaves the scale undetermined", ratio_sv <= 1e-6,
        f"smallest singular value {cv['sv_min']:.1e} against {fig8['sv_min']:.1e} (ratio {ratio_sv:.1e})")
R["i2_sv_const"], R["i2_sv_fig8"], R["i2_ratio"] = f"{cv['sv_min']:.0e}", f"{fig8['sv_min']:.2f}", f"{ratio_sv:.0e}"
R["i2_s_const_noisy"] = f"{SINIT[('const', True)]['s']:.2f}"
R["i2_s_fig8_noisy"] = f"{SINIT[('figure8', True)]['s']:.3f}"
# (post hoc, after I2 failed in the smoke run) what the "constant velocity" simulation actually holds
R["i2_acc_const_mm"] = f"{SINIT[('const', False)]['acc_rms'] * 1000:.1f}"
R["i2_acc_fig8"] = f"{SINIT[('figure8', False)]['acc_rms']:.2f}"
R["i2_sv_const_nolever"] = f"{SINIT[('const', False)]['sv_nolever']:.0e}"

# ---- I2r (registered after the decision of 2026-12-20) ----
# I2 was retired: its "constant velocity" simulation held a 5 cm lever arm and rotation, and Euler-integrated truth
# with 1.2 mm/s^2 of acceleration (ledger.md), each of which carries scale information. Claim: with exactly zero
# acceleration, no rotation and t_BC = 0 the alignment system (eq-align) is singular, so its smallest singular value
# is rounding. Data: N_INIT keyframes 0.1 s apart, R_B = I, camera positions p0 + v t in closed form, 20 IMU samples
# per interval of the constant specific force -g (for which the preintegration sum is exact in real arithmetic).
# Bound (Weyl): sigma_min(A + E) <= sigma_min(A) + ||E||_2 = ||E||_2 <= ||E||_F, plus the SVD's backward error
# max(m, n) eps sigma_max. E per column of the column-scaled system: velocity columns hold +-1 and -T with T a sum of
# 20 steps (relative error <= 20 eps; 21 since the centred hold of 2026-12-20 takes one step per sample, both ends
# included); gravity columns hold B T^2 / 2 and B T (<= (2 * 20 + 8) eps, now 21); the scale column
# holds pc_j - pc_i, each pc rounded twice, so its error is at most 4 eps max|pc| per entry against a column norm of
# sqrt(N - 1) |v| T. Rule 8: the same system with a 0.5 m/s^2 sinusoidal acceleration along x must exceed the bound.
def i2r_system(acc_amp):
    N, n_s, dt = N_INIT, 20, 0.005
    T = n_s * dt
    tk = np.arange(N) * T
    v, p0, w = np.array([0.4, 0.3, 0.0]), np.array([-2.0, -1.0, 0.0]), 2 * np.pi / 1.5
    ex_ = np.array([1.0, 0.0, 0.0])
    pc = p0 + np.outer(tk, v) + np.outer(-acc_amp / w**2 * np.sin(w * tk), ex_)
    ts = np.arange(N * n_s + 1) * dt
    f = np.tile(-vio.GW, (len(ts), 1)) + np.outer(acc_amp * np.sin(w * ts), ex_)
    pims = [pre.preintegrate(np.zeros((n_s + 1, 3)), f[i * n_s:(i + 1) * n_s + 1], dt, np.zeros(3), np.zeros(3))
            for i in range(N - 1)]
    al = vio.align(np.tile(np.eye(3), (N, 1, 1)), pc, pims, np.zeros(3))
    eps = np.finfo(float).eps
    g_v, g_g = (n_s + 1) * eps, (2 * (n_s + 1) + 8) * eps          # n_s + 1 steps per interval (centred hold)
    g_s = np.sqrt(3) * 4 * eps * np.abs(pc).max() / (np.linalg.norm(v) * T)
    m, ncol = 6 * (N - 1), len(al["sv"])
    bound = np.sqrt(3 * N * g_v**2 + 2 * g_g**2 + g_s**2) + max(m, ncol) * eps * al["sv"][0]
    return al, bound


al_cv, bound_i2 = i2r_system(0.0)
al_acc, _ = i2r_system(0.5)
assert al_acc["sv"][-1] > bound_i2, "I2r self-test: an accelerating flight must exceed the rounding bound"
R.check("I2r zero acceleration, no rotation, no lever arm: alignment singular to rounding "
        "(registered after the decision of 2026-12-20)", al_cv["sv"][-1] <= bound_i2,
        f"smallest singular value {al_cv['sv'][-1]:.1e}, rounding bound {bound_i2:.1e}; with 0.5 m/s^2 "
        f"{al_acc['sv'][-1]:.1e}")
R["i2r_sv"], R["i2r_bound"], R["i2r_sv_acc"] = f"{al_cv['sv'][-1]:.0e}", f"{bound_i2:.0e}", f"{al_acc['sv'][-1]:.0e}"

# ---- O1 to O3 ----
for name in ("truth", "std", "fej"):
    o = OBS[name]
    R[f"o_{name}_tail"] = ", ".join(f"{x:.0e}" for x in o["sv"][-6:])
    R[f"o_{name}_angle"] = f"{o['angle']:.0e}"
    R[f"o_{name}_nzero"] = int((o["sv"] < 1e-12).sum())
o = OBS["truth"]
gap = o["sv"][-5] / o["sv"][-4]
R.check("O1 ideal linearisation: four unobservable directions",
        (o["sv"][-4:] < 1e-12).all() and gap >= 1e6 and o["angle"] <= 1e-6,
        f"smallest six {R.values['o_truth_tail']}, gap {gap:.0e}, angle to analytic {o['angle']:.0e} rad")
R["o_gap"] = f"{gap:.0e}"
R["o_shape"] = f"{o['shape'][0]} x {o['shape'][1]}"
R.check("O2 standard EKF linearisation: three", int((OBS["std"]["sv"] < 1e-12).sum()) == 3,
        f"smallest six {R.values['o_std_tail']}")
R["o_std_spurious"] = f"{OBS['std']['sv'][-4]:.0e}"
R["o_weakest_obs"] = f"{OBS['std']['sv'][-5]:.0e}"
o = OBS["fej"]
R.check("O3 FEJ restores four", int((o["sv"] < 1e-12).sum()) == 4 and o["angle"] <= 1e-6,
        f"smallest six {R.values['o_fej_tail']}, angle {o['angle']:.0e} rad")

# ---- N1, N2 ----
band = chi2.ppf([0.005, 0.995], 6 * N_MC) / N_MC
nees = {k: np.array([m[k][0] for m in MC]) for k in ("std", "fej")}
yaw = {k: np.array([m[k][1] for m in MC]) for k in ("std", "fej")}
last = {k: float(v[:, -1].mean()) for k, v in nees.items()}
R.check("N1 FEJ consistent at the last frame", band[0] <= last["fej"] <= band[1],
        f"mean NEES {last['fej']:.2f}, 99 % band {band[0]:.2f} to {band[1]:.2f}")
R.check("N2 standard and FEJ indistinguishable", abs(last["std"] - last["fej"]) < 0.5 * (band[1] - band[0]) / 2,
        f"std {last['std']:.2f}, fej {last['fej']:.2f}, half the half-width {(band[1] - band[0]) / 4:.2f}")
R["n_std"], R["n_fej"] = f"{last['std']:.2f}", f"{last['fej']:.2f}"
R["n_band"] = f"{band[0]:.2f} to {band[1]:.2f}"
R["n_yaw_std"], R["n_yaw_fej"] = f"{yaw['std'][:, -1].mean():.2f}", f"{yaw['fej'][:, -1].mean():.2f}"
R["n_runs"], R["sim_s"] = N_MC, f"{SIM_T:.0f}"
R["n_mean_std"], R["n_mean_fej"] = f"{nees['std'].mean():.2f}", f"{nees['fej'].mean():.2f}"

# ---- W1 ----
R.check("W1 window below MSCKF on the same simulation", CMP["win_rmse"] < CMP["msckf_rmse"],
        f"window {CMP['win_rmse'] * 1000:.1f} mm, MSCKF {CMP['msckf_rmse'] * 1000:.1f} mm")
R["w_win_mm"], R["w_msckf_mm"] = f"{CMP['win_rmse'] * 1000:.1f}", f"{CMP['msckf_rmse'] * 1000:.1f}"
R["w_win20_mm"] = f"{CMP['win20_rmse'] * 1000:.1f}"     # (post hoc) diagnostic after W1 failed in the smoke run
R["w_win_ms"] = f"{1000 * CMP['win_s'] / CMP['n_kf']:.0f}"
R["w_msckf_ms"] = f"{1000 * CMP['msckf_s'] / CMP['n_kf']:.0f}"

# ---- W1r (registered after the decision of 2026-12-20) ----
# W1 was retired: one seed cannot separate 39 from 32 mm. Claim: on the same simulated flight the window's position
# RMSE is below the FEJ MSCKF's. Data: seeds 500 to 515 (W1 used 7, the NEES runs 100 to 115), declared before the
# run. Statistic: the paired difference d = window - MSCKF per seed; pass if the two-sided 95 % t-interval of its mean
# (15 degrees of freedom) lies wholly below zero. Answerability: W1's one seed gave |d| = 7 mm, which 16 seeds resolve
# if the standard deviation of d is below 7 sqrt(16) / t(0.975, 15) = 13 mm; an interval across zero fails the check.
# Rule 8: the interval code on 16 draws of N(-5, 2) mm must pass and on N(+5, 2) mm must fail (asserted).
def w1r_ci(d):
    h = student_t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d))
    return np.mean(d) - h, np.mean(d) + h


_rw = np.random.default_rng(20261220)
assert w1r_ci(_rw.normal(-5e-3, 2e-3, 16))[1] < 0, "W1r self-test: a clear improvement must pass"
assert not w1r_ci(_rw.normal(5e-3, 2e-3, 16))[1] < 0, "W1r self-test: a clear loss must fail"
d_w1 = W1R[:, 0] - W1R[:, 1]
lo_w1, hi_w1 = w1r_ci(d_w1)
R.check("W1r window below MSCKF, paired over 16 held-out seeds (registered after the decision of 2026-12-20)",
        hi_w1 < 0, f"mean window - MSCKF {1000 * d_w1.mean():+.1f} mm, 95 % interval [{1000 * lo_w1:+.1f}, "
        f"{1000 * hi_w1:+.1f}] mm; window {1000 * np.median(W1R[:, 0]):.1f} mm, MSCKF {1000 * np.median(W1R[:, 1]):.1f} "
        f"mm (medians); window lower on {(d_w1 < 0).sum()} of {len(d_w1)} seeds")
R["w1r_d_mm"], R["w1r_lo_mm"], R["w1r_hi_mm"] = f"{1000 * d_w1.mean():+.1f}", f"{1000 * lo_w1:+.1f}", f"{1000 * hi_w1:+.1f}"
R["w1r_win_mm"], R["w1r_msckf_mm"] = f"{1000 * np.median(W1R[:, 0]):.1f}", f"{1000 * np.median(W1R[:, 1]):.1f}"
R["w1r_nbetter"], R["w1r_n"] = int((d_w1 < 0).sum()), len(d_w1)

# ---- E1, E2, I3 ----
ro = FE["V2_01_easy"]["row_offset"]
R.check("E1 row offset equals chapter 10's", abs(ro - float(CH["10-visual-odometry"]["eu_row_offset"])) <= 0.05,
        f"{ro:.3f} px against {CH['10-visual-odometry']['eu_row_offset']} px")
R["e1_row_offset"] = f"{ro:.2f}"
gaps = []
for s in SEQS:
    ti, _, _ = datasets.euroc_imu(s)
    tk = np.array([x[0] for x in FE[s]["tracks"]])
    i = np.searchsorted(ti, tk - 1e-6)
    gaps.append(np.abs((i[1:] - i[:-1]) * np.median(np.diff(ti)) - np.diff(tk)).max())
R.check("E2 IMU samples fill every keyframe interval", max(gaps) <= 2.5e-3, f"largest gap {max(gaps) * 1000:.2f} ms")
GT = {s: datasets.euroc_groundtruth(s) for s in SEQS}
for s in SEQS:
    init = EST[(s, "tight")]["init"]
    tg, _, raw = GT[s]
    bg_gt = raw[np.searchsorted(tg, init["t0"]), 11:14]
    d = np.abs(init["bg"] - bg_gt)
    k = s[:5].replace("_", "").lower()
    R.check(f"I3 {s} gyro bias from vision", d.max() <= 5e-3, f"{np.round(init['bg'] * 1e3, 2)} against "
            f"{np.round(bg_gt * 1e3, 2)} mrad/s")
    R[f"i3_{k}_maxdiff"] = f"{d.max() * 1e3:.1f}"
    R[f"i3_{k}_s_free"] = f"{init['s_free']:.2f}"
    R[f"n_kf_{k}"] = len(FE[s]["tracks"])
    R[f"fe_{k}_tracks"] = f"{np.mean([len(x[1]) for x in FE[s]['tracks']]):.0f}"
    R[f"fe_{k}_stereo_pct"] = f"{100 * np.mean([np.isfinite(x[2][:, 2]).mean() for x in FE[s]['tracks']]):.0f}"

# ---- loose coupling, scoring, ORB-SLAM3 ----
def score(s, t, T, mode="se3"):
    tg, Tg, _ = GT[s]
    return repro.score(tg, Tg, t, T, mode, 0.01)


def tilt_deg(s, t, T):
    tg, Tg, _ = GT[s]
    i, j = datasets_assoc(tg, t)
    zg = Tg[i, 2, :3]                     # R^T e_z: the gravity direction in the body
    ze = T[j, 2, :3]
    return np.degrees(np.arccos(np.clip(np.sum(zg * ze, 1), -1, 1)))


def datasets_assoc(tg, t):
    from slamfoundry import eval as ev
    return ev.associate(tg, t, 0.01)


# M3r rule 8: the median interval on a hand value, P(Bin(12, 1/2) <= 2) = (1 + 12 + 66) / 4096, so for 12 runs it is
# (x_(3), x_(10)) with coverage 1 - 2 * 79 / 4096 = 0.961
assert abs(binom.cdf(2, 12, 0.5) - 79 / 4096) < 1e-12 and binom.cdf(3, 12, 0.5) > 0.025, "M3r self-test: binomial interval"
SC = {}
for s in SEQS:
    k = s[:5].replace("_", "").lower()
    init = EST[(s, "tight")]["init"]
    ev_ = EST[(s, "vision")]
    Rw = init["Rw"]
    poses = [(t, Rw @ x.R, Rw @ x.p) for t, x in zip(ev_["t"], ev_["x"])]
    tl, xl = vio.run_loose(poses, init["x0"], np.diag(np.asarray(SIG_EU) ** 2), datasets.euroc_imu(s))
    Tv = Tm(ev_["x"])
    Tv[:, :3, :3] = Rw @ Tv[:, :3, :3]
    Tv[:, :3, 3] = Tv[:, :3, 3] @ Rw.T
    runs = {"tight": (EST[(s, "tight")]["t"], Tm(EST[(s, "tight")]["x"])),
            "msckf": (EST[(s, "msckf")]["t"], Tm(EST[(s, "msckf")]["x"])),
            "vision": (ev_["t"], Tv), "loose": (tl, Tm(xl))}
    for name, (t, T) in runs.items():
        sc = score(s, t, T)
        SC[(s, name)] = sc
        R[f"{k}_{name}_mm"] = f"{sc['ate'] * 1000:.1f}"
        R[f"{k}_{name}_yaw_mm"] = f"{score(s, t, T, 'yaw')['ate'] * 1000:.1f}"
        R[f"{k}_{name}_pairs"] = sc["pairs"]
        tl_ = tilt_deg(s, t, T)
        R[f"{k}_{name}_tilt_deg"] = f"{np.sqrt(np.mean(tl_ ** 2)):.2f}"
        if name in ("tight", "msckf", "vision"):
            R[f"{k}_{name}_sec"] = f"{EST[(s, name)]['sec']:.0f}"
    # ORB-SLAM3 stereo-inertial and monocular-inertial
    orb = []
    root = EXTRA / ("ch20_si_smoke" if SMOKE else "ch20_si") / s
    for d in sorted(root.glob("run_*")):
        te, Te = repro.read_orbslam3_euroc(d / "f_traj.txt")
        orb.append((score(s, te, Te)["ate"], d))
    orb_ate = np.array([a for a, _ in orb])
    R[f"{k}_orb_mm"] = f"{np.median(orb_ate) * 1000:.1f}"
    R[f"{k}_orb_runs_mm"] = ", ".join(f"{a * 1000:.1f}" for a in orb_ate)
    R[f"{k}_orb_n"] = len(orb_ate)
    best = min(orb, key=lambda a: abs(a[0] - np.median(orb_ate)))[1]
    SC[(s, "orb")] = repro.read_orbslam3_euroc(best / "f_traj.txt")
    mi = []
    for d in sorted((EXTRA / ("ch20_mi_smoke" if SMOKE else "ch20_mi") / s).glob("run_*")):
        meta = json.loads((d / "meta.json").read_text())
        te, Te = repro.read_orbslam3_euroc(d / "f_traj.txt")
        mi.append((score(s, te, Te)["ate"], meta["exit"]))
    R[f"{k}_mi_runs_mm"] = ", ".join(f"{a * 1000:.1f} (exit {e})" for a, e in mi)
    # R1, A1, L1, M3
    if not SMOKE:
        r35 = [float(x) for x in CH["35-reproducing-a-paper"][f"si_{k}_runs_mm"].split(",")]
        R.check(f"R1 {s} ORB-SLAM3 median inside chapter 35's range", min(r35) <= np.median(orb_ate) * 1000 <= max(r35),
                f"{np.median(orb_ate) * 1000:.1f} mm in [{min(r35):.1f}, {max(r35):.1f}]")
    lever = np.linalg.norm(datasets.euroc_vicon(s)[2][:3, 3])
    floor = max(float(CH["02-scoring"]["p6_ate_mm"]) / 1000, lever * np.sin(np.radians(float(CH["22-continuous-time"]["extr_deg"]))))
    bound = FACTOR * np.median(orb_ate)
    R.check(f"A1 {s} the reference resolves the M3 bound", floor <= bound / 3,
            f"floor {floor * 1000:.1f} mm, bound {bound * 1000:.1f} mm")
    R[f"{k}_floor_mm"], R[f"{k}_bound_mm"], R["lever_m"] = f"{floor * 1000:.1f}", f"{bound * 1000:.0f}", f"{lever:.3f}"
    R.check(f"L1 {s} tightly below loosely coupled", SC[(s, "tight")]["ate"] < SC[(s, "loose")]["ate"],
            f"tight {SC[(s, 'tight')]['ate'] * 1000:.1f} mm, loose {SC[(s, 'loose')]['ate'] * 1000:.1f} mm")
    ratio = SC[(s, "tight")]["ate"] / np.median(orb_ate)
    R.check(f"M3 {s} window within {FACTOR:.0f}x ORB-SLAM3 stereo-inertial", ratio <= FACTOR,
            f"{SC[(s, 'tight')]['ate'] * 1000:.1f} mm against {np.median(orb_ate) * 1000:.1f} mm, ratio {ratio:.2f}")
    R[f"{k}_m3_ratio"] = f"{ratio:.2f}"
    # ---- M3r (registered after the decision of 2026-12-20) ----
    # M3 was retired: ORB-SLAM3 closed a loop on V2_02 in every run, the window cannot, and 5 runs put the ratio
    # anywhere in 2.8 to 6.1. The milestone and its factor 4 stay; what changed is the reference
    # protocol (loop closing off, run_orbslam3.py --mode si_noloop) and the run count (at least 10; 12 were started).
    # The window's run is the one M3 scored (deterministic, not new data); the new data are the ORB-SLAM3 runs.
    # Interval: for the median of n runs, the order statistics (x_(r), x_(n+1-r)) with the largest r such that
    # P(Bin(n, 1/2) <= r - 1) <= 0.025 cover it with probability >= 95 % (no distribution assumed). Pass if, with at
    # least 10 runs that exited 0 and no loop or merge in any log (premise), window ATE / x_(r) <= 4.
    # Validity (added on 2026-12-20, before any valid run existed): a run counts only
    # if meta.json records the load before it started and that load was below the core count (rule 9; the example
    # paces itself to real time). With fewer than 10 valid runs M3r is not measured: no check is recorded.
    nl, nloop, n_invalid = [], 0, 0
    for d in sorted((EXTRA / "ch20_noloop" / ("smoke" if SMOKE else "") / s).glob("run_*")):
        if not (d / "meta.json").exists():                   # unfinished or still waiting for a quiet machine
            continue
        meta = json.loads((d / "meta.json").read_text())
        if meta["exit"] != 0:
            continue
        if "load_before" not in meta or meta["load_before"][0] >= os.cpu_count():
            n_invalid += 1
            continue
        log = (d / "log.txt").read_text(errors="replace")
        nloop += log.count("Loop detected") + log.count("Merge detected")
        te, Te = repro.read_orbslam3_euroc(d / "f_traj.txt")
        nl.append(score(s, te, Te)["ate"])
    nl = np.sort(nl)
    n_nl = len(nl)
    r_nl = max([r for r in range(1, n_nl // 2 + 1) if binom.cdf(r - 1, n_nl, 0.5) <= 0.025], default=0)
    win_ate = SC[(s, "tight")]["ate"]
    if r_nl:
        hi_r, lo_r = win_ate / nl[r_nl - 1], win_ate / nl[n_nl - r_nl]
        cover = 1 - 2 * binom.cdf(r_nl - 1, n_nl, 0.5)
    else:
        hi_r = lo_r = cover = np.nan
    ok_m3r = n_nl >= 10 and nloop == 0 and r_nl > 0 and hi_r <= FACTOR
    R[f"{k}_m3r_invalid"] = n_invalid
    # Judged after the slamfoundry IMU hold fix (2026-12-20; before it the forward hold's 2.48 ms lag moved the window's
    # ATE, ledger.md), on the same design.
    if not M3R_JUDGE or n_nl < 10:
        R[f"{k}_m3r_status"] = ("not yet measured: slamfoundry IMU hold fix pending (ledger)" if not M3R_JUDGE else
                                f"not yet measured: {n_nl} runs on a quiet machine, 10 needed")
        print(f"M3r {s}: {R.values[f'{k}_m3r_status']} ({n_nl} valid runs, {n_invalid} started under load)")
    else:
      R[f"{k}_m3r_status"] = "measured"
      R.check(f"M3r {s} window within {FACTOR:.0f}x ORB-SLAM3 stereo-inertial without loop closing, "
            f"95 % interval (registered after the decision of 2026-12-20)", ok_m3r,
            f"{win_ate * 1000:.1f} mm against median {np.median(nl) * 1000 if n_nl else np.nan:.1f} mm of {n_nl} runs; ratio "
            f"{win_ate / np.median(nl) if n_nl else np.nan:.2f}, interval [{lo_r:.2f}, {hi_r:.2f}] "
            f"(coverage {cover:.3f}); loops or merges in logs: {nloop}")
    R[f"{k}_m3r_orb_mm"] = f"{np.median(nl) * 1000:.1f}" if n_nl else "nan"
    R[f"{k}_m3r_runs_mm"] = ", ".join(f"{a * 1000:.1f}" for a in nl)
    R[f"{k}_m3r_n"], R[f"{k}_m3r_loops"] = n_nl, nloop
    R[f"{k}_m3r_ratio"] = f"{win_ate / np.median(nl):.2f}" if n_nl else "nan"
    R[f"{k}_m3r_lo"], R[f"{k}_m3r_hi"], R[f"{k}_m3r_cover"] = f"{lo_r:.2f}", f"{hi_r:.2f}", f"{cover:.3f}"
    R[f"{k}_msckf_ratio"] = f"{SC[(s, 'msckf')]['ate'] / np.median(orb_ate):.2f}"
    tg, _, raw = GT[s]                             # (post hoc) final accelerometer bias against EuRoC's estimate
    te, xe = EST[(s, "tight")]["t"], EST[(s, "tight")]["x"]
    R[f"{k}_ba_dy_end"] = f"{xe[-1].ba[1] - raw[int(np.argmin(np.abs(tg - te[-1]))), 15]:.3f}"
s, k = SEQS[-1], SEQS[-1][:5].replace("_", "").lower()       # (post hoc) diagnostics of the M3 result
for name in ("tight20", "tight_gtba"):
    R[f"{k}_{name}_mm"] = f"{score(s, EST[(s, name)]['t'], Tm(EST[(s, name)]['x']))['ate'] * 1000:.1f}"

# ---- F1: initialisation along the flight ----
rows = []
for s in SEQS:
    tg, _, raw = GT[s]
    a_gt = np.gradient(raw[:, 8:11], tg, axis=0)
    ker = np.ones(20) / 20                                   # 0.1 s moving average of the differentiated velocity
    a_gt = np.stack([np.convolve(a_gt[:, j], ker, "same") for j in range(3)], 1)
    ev_ = EST[(s, "vision")]
    tv, xv = ev_["t"], ev_["x"]
    imu = datasets.euroc_imu(s)
    T_BC = FE[s]["T_BC"]
    for i0 in range(0, len(tv) - N_INIT, 5):
        sl = slice(i0, i0 + N_INIT)
        if tv[i0] < tg[0] or tv[i0 + N_INIT - 1] > tg[-1]:
            continue
        R_B = np.array([x.R for x in xv[sl]])
        pc = np.array([x.R @ T_BC[:3, 3] + x.p for x in xv[sl]])
        bg = np.zeros(3)
        for _ in range(2):
            pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(i0, i0 + N_INIT - 1)]
            bg = vio.gyro_bias(R_B, pims)
        pims = [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), vio.Noise()) for i in range(i0, i0 + N_INIT - 1)]
        al = vio.align(R_B, pc, pims, T_BC[:3, 3])
        m = (tg >= tv[i0]) & (tg <= tv[i0 + N_INIT - 1])
        exc = float(np.sqrt(np.mean(np.sum(a_gt[m] ** 2, 1))))
        rows.append((s, tv[i0] - tv[0], exc, al["s"], float(al["sv"][-1])))
exc = np.array([r[2] for r in rows]); sc_ = np.array([r[3] for r in rows])
err = np.abs(sc_ - 1)
lo, hi = np.quantile(exc, [1 / 3, 2 / 3])
m_lo, m_hi = np.median(err[exc <= lo]), np.median(err[exc >= hi])
R.check("F1 little acceleration, wrong scale", m_lo >= 2 * m_hi,
        f"median |s - 1|: {m_lo:.3f} (least third, below {lo:.2f} m/s^2) against {m_hi:.3f} (most, above {hi:.2f})")
R["f1_lo"], R["f1_hi"], R["f1_ratio"] = f"{m_lo:.2f}", f"{m_hi:.3f}", f"{m_lo / m_hi:.1f}"
R["f1_exc_lo"], R["f1_exc_hi"], R["f1_n"] = f"{lo:.2f}", f"{hi:.2f}", len(rows)
R["f1_worst"] = f"{sc_[np.argmax(err)]:.2f}"
R["f1_frac10"] = f"{100 * np.mean(err > 0.1):.0f}"
R["f1_below_frac"] = f"{100 * np.mean(sc_ < 1):.0f}"
R.data("init", {"rows": [{"seq": r[0][:5], "t": round(r[1], 1), "exc": round(r[2], 3), "s": round(r[3], 4)} for r in rows]})

# ---- figures ----
f, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for s, c, mk in zip(SEQS, C, "os"):
    m = np.array([r[0] == s for r in rows])
    ax[0].scatter(exc[m], sc_[m], s=12, color=c, marker=mk, label=s[:5], alpha=0.8)
ax[0].axhline(1, color=REF, lw=1)
ax[0].set_xscale("log"); ax[0].set_ylim(-1, 3)
ax[0].set_xlabel("RMS acceleration in the 2 s window (m/s²)"); ax[0].set_ylabel("estimated scale (truth 1)")
ax[0].legend()
for s, c, mk in zip(SEQS, C, "os"):
    m = np.array([r[0] == s for r in rows])
    ax[1].plot(np.array([r[1] for r in rows])[m], err[m], mk, ms=3, color=c, label=s[:5])
ax[1].set_yscale("log"); ax[1].set_xlabel("window start (s)"); ax[1].set_ylabel("scale error |s − 1|")
R.fig(f, "init")

f, ax = plt.subplots(figsize=(6, 3.4))
for (name, lab), c in zip((("truth", "true states"), ("std", "standard EKF"), ("fej", "FEJ")), (REF, C[1], C[0])):
    sv = OBS[name]["sv"][-12:]
    dx, mk = {"truth": (-0.2, "s"), "std": (0.0, "^"), "fej": (0.2, "o")}[name]            # side by side, so none hides another
    ax.semilogy(np.arange(len(sv), 0, -1) - dx, sv, mk, ms=6, color=c, label=lab)
ax.axhline(1e-12, color="#666666", ls="--", lw=1)
ax.text(12.4, 2e-12, "below this line: zero up to rounding", fontsize=8, color="#666666")
ax.set(xlim=(12.6, 0.4), xticks=range(12, 0, -1), xlabel="singular values, counted from the smallest", ylabel=r"$\sigma\,/\,\sigma_1$")
ax.legend(loc="lower left")
R.fig(f, "obs-sv")

f, ax = plt.subplots(figsize=(6.5, 3.4))
tt = np.arange(nees["std"].shape[1]) * 0.1
ax.fill_between(tt, band[0], band[1], color="#e5e5e5", label="χ² 99 % band")
ax.plot(tt, nees["std"].mean(0), "--", color=C[1], label="standard")
ax.plot(tt, nees["fej"].mean(0), color=C[0], label="FEJ")
ax.set_xlabel("time (s)"); ax.set_ylabel(f"mean pose NEES, {N_MC} runs")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)       # below the axes, off the curves
R.fig(f, "nees")

f, ax = plt.subplots(1, len(SEQS), figsize=(4.8 * len(SEQS), 4.2), squeeze=False)
for a, s in zip(ax[0], SEQS):
    tg, Tg, _ = GT[s]
    a.plot(Tg[:, 0, 3], Tg[:, 1, 3], color=REF, lw=1.2, label="ground truth")
    for name, c, ls in (("tight", C[0], "-"), ("msckf", C[2], ":")):
        t, T = EST[(s, name)]["t"], Tm(EST[(s, name)]["x"])
        A, _ = repro.ev.align(Tg[SC[(s, name)]["i_gt"]], T[SC[(s, name)]["i_est"]], "se3")
        a.plot(A[:, 0, 3], A[:, 1, 3], ls, color=c, lw=1, label={"tight": "window", "msckf": "MSCKF"}[name])
    a.set_aspect("equal"); a.set_title(s); a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
ax[0, 0].legend(loc="lower left")
R.fig(f, "euroc")

# ---- exercise reference: the same inputs exercise.py reads, through slamfoundry ----
ex = {"init": EST[("V2_01_easy", "tight")]["init"]["ex"], "msckf": OBS["ex"]}
(R.out("data") / "exercise.json").write_text(json.dumps(ex))
ex = json.loads((R.out("data") / "exercise.json").read_text())
Hx, Hf, r = vio.exercise_feature(ex["msckf"])
Ho, ro = vio.nullspace_project(Hx, Hf, r)
R["ex_rows"], R["ex_ro_norm"], R["ex_hro_norm"] = len(ro), f"{np.linalg.norm(ro):.6f}", f"{np.linalg.norm(Ho.T @ ro):.6f}"
pims = vio.exercise_pims(ex["init"])
al = vio.align(np.array(ex["init"]["R_B"]), np.array(ex["init"]["pc"]), pims, np.array(ex["init"]["t_BC"]))
R["ex_s"], R["ex_g_z"] = f"{al['s']:.4f}", f"{al['g'][2]:.4f}"
al0 = vio.align(np.array(ex["init"]["R_B"]), np.array(ex["init"]["pc"]), pims, np.array(ex["init"]["t_BC"]), refine=False)
R["ex_s_lin"], R["ex_g_lin_norm"] = f"{al0['s']:.4f}", f"{np.linalg.norm(al0['g']):.4f}"
if not SMOKE:
    R.add_diagnostic("window_damping")             # the two dampings of the window (window_damping.py, not a check here)
    R.add_diagnostic("bias_prior")                 # the prior on the first bias (bias_prior.py, not a check here)
R.write()
