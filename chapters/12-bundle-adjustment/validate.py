"""Chapter 12 lab: bundle adjustment. The reprojection Jacobians, the Schur complement, robust kernels and the gauge on
synthetic scenes with known answers; two BAL problems [Agarwal et al. 2010] against GTSAM; local bundle adjustment
over the keyframes of chapter 10's stereo VO on KITTI 00 (and EuRoC V2_01), against chapter 10's runs and ORB-SLAM3.

Pre-registration, written 2026-12-17 before the first run of this script.
Seen before this was written (prototypes in a scratch folder, all on development data):
  - the Jacobian, Schur and solver identities on one synthetic stereo scene (8 cameras, 200 points), the null-space
    sizes 6 and 7, and the step identity G^T D dx = 0 on that scene;
  - BAL problem-49-7776 (Ladybug): its start has 31 observations behind their camera; GTSAM 4.2's default LM throws
    the points behind the cameras (cost 2399, 31737 of 31812 observations behind), its diagonal-damping LM reaches
    13308.96; slamfoundry.ba reaches 13308.41 with the gauge held and ends with a failed factorisation when nothing is
    held (that is why K4 is labelled post hoc). Problem-16-22106 (Dubrovnik) was downloaded and never opened: B1 runs
    on it first in the full run;
  - KITTI 00 frames 0 to 999 (development frames, as in chapter 10): mean t_err 1.40 % without local BA, 1.08 % with
    a 10-keyframe window and 5 LM iterations, 1.18 % with 10 iterations, 1.12 % with a 20-keyframe window. These
    differ from each other by less than the 0.2-point floor below, so the cheapest (window 10, 5 iterations, 148 s
    per 1000 frames) was chosen; frames 0 to 299 also ran (1.65 % without, 1.39 % with a 10-iteration window).

The KITTI question and its answerability. Does local BA close part of the gap between chapter 10's stereo VO (held-out
t_err 1.59 %) and ORB-SLAM3 with loops off (0.83 %, chapter 10)? Chapter 10 puts KITTI's ground-truth floor on the
segment metric at about 0.2 % (loop inconsistency up to about 2 m per km), so a difference of 0.2 points between two
runs on the same ground truth is the smallest this data resolves; it is a paired design (the same frames and the same
ground truth), so most of the ground-truth error cancels, and 0.2 is a conservative minimum detectable effect.
The development frames gave a gain of 0.32 points (23 %); a third of the held-out gap is 0.25 points. The comparison
is answerable, only just: a gain between 0 and 0.2 points would be reported as unresolved, not as a gain.
  B1 held-out segments (first frame >= 1000): t_err with local BA <= t_err without - 0.2 points.
  B2 the gain closes at least a third of the gap to ORB-SLAM3: (no BA - BA) / (no BA - ORB-SLAM3) >= 1/3, with the
     ORB-SLAM3 held-out t_err read from chapter 10's results.
  Expected: B1 and B2 pass, with a gain near 0.3 points.
  E1 (EuRoC V2_01, used while debugging chapter 10, so not held out): ATE with local BA below ATE without.

Smoke (--smoke): KITTI and EuRoC frames 0 to 299 (as chapter 10's smoke), BAL problem-49 in place of problem-16, every
synthetic check at full size. It passes when every check passes; B1, B2 and E1 are reported but not checked in the
smoke, because 300 frames hold too few held-out segments to resolve 0.2 points. Known answers from independent
sources: central differences (J1), the dense full solve (S1, S2), slamfoundry.opt.solve (S4), GTSAM (G1, B0, B1), the
chi-square distribution (C1, C2), the analytic gauge (K1, K2) and chapter 10's numbers (KB0).

Checks:
  J1 Jacobians (pinhole, stereo, BAL) equal central differences through the retraction: max |J_num - J| over 50
     observations <= 1e-6 max |J|, the step of each column scaled so that the residual moves by about 1e-4
  S1 the Schur step equals the full solve: 1e-9 relative (synthetic stereo, damped; and a real KITTI window)
  S2 S^-1 equals the camera block of H^-1 (the marginal covariance of the cameras): 1e-8 relative
  S3 cond(S) <= cond(H) (Cauchy interlacing)
  S4 slamfoundry.ba.solve equals slamfoundry.opt.solve on the full sparse system: costs at common iterations 1e-9 relative,
     iteration counts within 1, final states 1e-8
  T1 time of one solve against the number of points (10 cameras): log-log slope of the Schur solve <= 1.3, of the
     dense solve >= 2, dense / Schur >= 10 at the largest size; the sparse full solve (SuperLU) is reported
  G1 GTSAM GenericProjectionFactorCal3_S2, cameras 0 and 1 held at the truth by NonlinearEquality, same start: final
     cost 1e-6 relative, poses 1e-6 (m, rad), points 1e-5 m
  C1 the final 2F over 50 noise draws: mean within dof +- 3 sqrt(2 dof / 50)
  C2 NEES of the free state with the inverse Gauss-Newton H as covariance, over the same 50 draws: mean within
     n_free +- 3 sqrt(2 n_free / 50)
  K1 null space of H: 7 (monocular), 6 (stereo), 7 (BAL, counted on the Jacobi-scaled S) eigenvalues below 1e-10 of
     the largest, and |H G| <= 1e-9 |H| for the analytic gauge basis G
  K2 every LM step with nothing held satisfies G^T D dx = 0: |G^T D dx| <= 1e-8 |G| |D dx|, Marquardt and Levenberg
  K3 nothing held (synthetic monocular): the final cost equals the gauge-fixed one (1e-9 relative), the map equals it
     after a similarity fit (RMS 1e-5 m), and the map drifts further (RMS distance from the gauge-fixed map) with
     Marquardt's damping than with Levenberg's
  K4 (post hoc) BAL with nothing held ends with a failed factorisation
  K5 one KITTI window (its own observations, Huber): nothing held reaches the cost of the oldest keyframe held
     (1e-6 relative) and the same map after an SE(3) fit (RMS 1 mm); Gauss-Newton with nothing held fails to factorise
  R1 10 % outliers (synthetic monocular, cameras 0 and 1 held): point RMS error with L2 > 2 x clean, Huber < L2,
     Cauchy <= 1.5 x clean, k = c = sqrt(5.991)
  B0 BAL start cost equals GTSAM's GeneralSFMFactorCal3Bundler graph built from the same numbers: 1e-12 relative
  B1 BAL problem-16 (smoke: 49): slamfoundry.ba with the gauge held and GTSAM's LM (diagonal damping, lambda_0 1e-3)
     from the same start reach the same cost within 1e-4 relative, with no point behind a camera in either
  KB0 window 0 reproduces chapter 10: the same number of keyframes and t_err within 0.005 points; EuRoC ATE within
     0.0005 m
  B1, B2, E1 as above (full run only)
  W1 no Python warning in any run
Added after the first smoke run (post hoc; K2, K3 and K5 failed there, causes in ledger.md):
  K3b the drift of K3 measured from the copy of the gauge-fixed map nearest the start (similarity fit to the start's
      points) instead of from the gauge-fixed map itself: Marquardt's is larger than Levenberg's
  K5b K5's map comparison without the points that have fewer than 3 rows in the window: RMS 1 mm after the SE(3) fit
Replacements (registered after the decision of 2026-12-20, written 2026-12-20 before their first run; K2, K3,
K4 and K5 were retired by that ruling and stay in results.json as measured). Held-out data, declared here: synthetic
monocular scenes with seeds 1000 to 1009 (the script's other scenes use seeds 0, 1, 3, 7, 100 to 149 and the T1 sizes),
BAL problem-21-11315 (Trafalgar, fetched 2026-12-20 and not opened before this was written), and a KITTI 00 window
from a separate run on frames 2000 to 2199 (held-out frames, never drawn as a window before). Smoke and full use the
same held-out data (each is small).
  K2r the rounding floor of the step's gauge part, every accepted LM step on the 10 held-out scenes, Marquardt and
      Levenberg. Derivation: with G^T H = 0 and G^T g = 0 in exact arithmetic, the computed step satisfies
      mu G^T D dx = -G^T (e_g + e_H dx + e_s), where e_g, e_H are the rounding errors of g = J^T r and H = J^T J and
      e_s the solve's backward error. A sum of m products has error <= m eps sum |terms| (Higham's gamma_m), so
      |e_g| <= m eps |g_abs| with g_abs = |J|^T |r|, |e_H| <= m eps tr(H) (since | |J|^T |J| |_F <= |J|_F^2 = tr H),
      and the Cholesky backward error is <= N eps |H + mu D| |dx| <= N eps tr(H + mu D) |dx|. Bound, per step:
      mu |G^T D dx| <= eps |G|_F (m + N) (|g_abs| + tr(H + mu D) |dx|), m = 2 x the most observations of one camera,
      N = the state dimension, every factor computed at the state the step started from. The check is tested on a
      case that must pass (seed 0's first step) and one that must fail (the same step plus a gauge component of 1e-4
      of its length) before the held-out run. The first smoke used 1e-6 for the must-fail case and it passed (0.66 of
      the floor): these worst-case rounding bounds put the floor near 1e-6 of the step, so K2r resolves a gauge part
      of the step above about that size and no smaller (the original K2 asked for 1e-8)
  K3r the drift measured from the gauge-equivalent copy of the gauge-fixed minimum nearest the start (K3b's design),
      on the 10 held-out scenes: in every scene both free runs reach the gauge-fixed cost (1e-9 relative) and its map
      after a similarity fit (RMS 1e-5 m), as in K3; and Marquardt's drift exceeds Levenberg's in at least 9 of 10.
      Derivation: by eq-ba-gauge-step a Levenberg step (D = I) has no Euclidean component along the gauge, so to
      first order the free run stays at the copy nearest the start; a Marquardt step (D = diag H) does not. The map
      metric is not the parameter metric, so the prediction is a sign, not a size; 9 of 10 has probability 0.011
      under no difference (one-sided sign test)
  K4r the mu = 0 case: BAL problem-21 with nothing held, the reduced camera matrix S without damping (the matrix
      Gauss-Newton factorises), Jacobi-scaled, at the start has exactly 7 eigenvalues of size at most its rounding
      floor, eps (m + n) |q |U| q + q |Y| |E|^T q|_2 (n = 9 C the size of S, m the most points seen by one camera,
      q the Jacobi scaling, |Y| |E|^T bounding the Schur products entrywise; Higham's gamma bounds for the sums and
      for the symmetric eigensolver). Damping makes S + mu diag(S) positive definite for any mu > 0 in exact
      arithmetic, so only the mu = 0 case has a known answer. Whether Cholesky stops at a pivot of rounding size
      depends on its sign, so Gauss-Newton's failed factorisation is reported, not checked. Tested before the
      held-out run on problem-49 with nothing held (must give 7) and with the gauge held (must give 0)
  K5r K5 on the held-out KITTI window (frames 2000 to 2199, the 30th keyframe), comparing the points with 3 rows or
      more and the camera centres: the free and held runs reach the same cost (1e-6 relative, as K5) and, after an
      SE(3) fit on those points, the points' RMS difference and the largest camera-centre difference are both at
      most a tenth of the smallest standard deviation any of those points can have: z sigma / (f sqrt(n_obs)) per
      point (its lateral pixel noise at its nearest observation, averaged over its observations), minimised over
      the points. Gauss-Newton's failed factorisation is reported, not checked (see K4r)
Run: python chapters/12-bundle-adjustment/validate.py [--smoke]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                      # one thread per process: the pool runs the long jobs side by side
import copy
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import ba, datasets, lie, opt, pose, vo
from slamfoundry import camera as cam
from slamfoundry import eval as ev
from slamfoundry import features as ft

R = Results(__file__)
DEV = {"w0": 1.40, "ba": 1.08}              # KITTI frames 0 to 999, prototype runs before this script (docstring)
HERE = Path(__file__).resolve().parent
CH10 = json.loads((HERE.parent / "10-visual-odometry" / ("results.smoke.json" if SMOKE else "results.json"))
                  .read_text())["values"]
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
F_PX, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TG = datasets.kitti_poses("00")
NK = 300 if SMOKE else len(TG)
NE = 300 if SMOKE else None
HELD = 100 if SMOKE else 1000
TG = TG[:NK]
WIN, ITERS, SNAP = 10, 5, 40                 # chosen on frames 0 to 999 (docstring); SNAP: the keyframe drawn
BAL = Path(os.environ["SLAM_EXTRA"]) / "bal"
BAL_B1 = BAL / ("problem-49-7776-pre.txt.bz2" if SMOKE else "problem-16-22106-pre.txt.bz2")
CHI2 = {2: np.sqrt(5.991), 3: np.sqrt(7.815)}
BAL_K4R = BAL / "problem-21-11315-pre.txt.bz2"     # held-out for K4r (docstring)
K5R_FRAMES, K5R_SNAP = (2000, 2200), 30          # held-out KITTI window for K5r (docstring)
K2R_SEEDS = range(1000, 1010)                    # held-out scenes for K2r and K3r (docstring)


def kitti_frames(i0, i1):
    for i in range(i0, i1):
        yield (cv2.imread(str(KD / "image_0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE),
               cv2.imread(str(KD / "image_1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE))


def euroc_setup():
    maps, Ke, be, T_Br = vo.euroc_rectify()
    t, files, T_RC0, ok = ft.euroc_camera_poses()
    T_C0r = pose.inv_T(datasets.yaml_T(datasets.euroc_dir() / "cam0" / "sensor.yaml")) @ T_Br
    n = len(files) if NE is None else NE
    return maps, Ke, be, files[:n], T_RC0[:n] @ T_C0r, ok[:n]


def euroc_frames(maps, files):
    for f in files:
        L, Rr = cv2.imread(str(f), 0), cv2.imread(str(f).replace("cam0", "cam1"), 0)
        yield cv2.remap(L, *maps[0], cv2.INTER_LINEAR), cv2.remap(Rr, *maps[1], cv2.INTER_LINEAR)


def bal_problem(path):
    """A BAL problem without the observations whose point is behind the camera at the start (BAL's camera looks
    down -z, so P_z >= 0; GTSAM's factor gives them zero error, slamfoundry.ba would not) and without the points left
    with fewer than two observations. Returns (problem, start, observations dropped, points dropped)."""
    p, s = ba.read_bal(path)
    Pz = np.einsum("nij,nj->ni", s.T[p.ci, :3, :3], s.X[p.pj])[:, 2] + s.T[p.ci, 2, 3]
    keep = Pz < 0
    keep &= np.bincount(p.pj[keep], minlength=len(s.X))[p.pj] >= 2
    u, pj = np.unique(p.pj[keep], return_inverse=True)
    return ba.BA(p.ci[keep], pj, p.z[keep]), ba.State(s.T, s.X[u], s.c), int((~keep).sum()), len(s.X) - len(u)


def behind(p, s):
    return int((np.einsum("nij,nj->ni", s.T[p.ci, :3, :3], s.X[p.pj])[:, 2] + s.T[p.ci, 2, 3] >= 0).sum())


FLIP = np.diag([1.0, -1.0, -1.0])               # BAL's camera (looking down -z, y up) to GTSAM's (+z, y down)


def gtsam_bal(p, s):
    """The BAL problem as a GTSAM graph: PinholeCameraCal3Bundler per camera (pose T_WC with the axes flipped), the
    measured y negated to match the flipped axes, unit noise. Built from our doubles, not GTSAM's float reader."""
    import gtsam
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    nm = gtsam.noiseModel.Unit.Create(2)
    for i, (T, c) in enumerate(zip(s.T, s.c)):
        Tg = np.eye(4); Tg[:3, :3], Tg[:3, 3] = FLIP @ T[:3, :3], FLIP @ T[:3, 3]
        v.insert(i, gtsam.PinholeCameraCal3Bundler(gtsam.Pose3(np.linalg.inv(Tg)), gtsam.Cal3Bundler(*c, 0, 0)))
    for j, X in enumerate(s.X):
        v.insert(gtsam.symbol("p", j), X)
    for k in range(len(p.ci)):
        g.add(gtsam.GeneralSFMFactorCal3Bundler(np.array([p.z[k, 0], -p.z[k, 1]]), nm, int(p.ci[k]),
                                                gtsam.symbol("p", int(p.pj[k]))))
    return g, v


def gtsam_bal_state(r, s):
    import gtsam
    T, c = np.zeros_like(s.T), np.zeros_like(s.c)
    for i in range(len(s.T)):
        cm = r.atPinholeCameraCal3Bundler(i)
        Tg = np.linalg.inv(cm.pose().matrix())
        T[i] = Tg; T[i, :3, :3], T[i, :3, 3] = FLIP @ Tg[:3, :3], FLIP @ Tg[:3, 3]
        k = cm.calibration(); c[i] = [k.fx(), k.k1(), k.k2()]
    return ba.State(T, np.array([r.atPoint3(gtsam.symbol("p", j)) for j in range(len(s.X))]), c)


JOBS = {
    "kitti_w0": ("kitti", dict(window=0)),
    "kitti_ba": ("kitti", dict(window=WIN, iters=ITERS, snap=SNAP)),
    "eu_w0": ("euroc", dict(window=0, n=1200)),
    "eu_ba": ("euroc", dict(window=WIN, iters=ITERS, n=1200)),
    "bal_mine": ("bal", "fixed"),
    "bal_free": ("bal", "free"),
    "bal_gtsam": ("bal", "gtsam"),
    "bal49": ("bal49", None),                  # reported, not checked: what the prototype showed, measured here
    "k4r": ("k4r", None),                      # registered after the decision of 2026-12-20 (docstring)
    "kitti_k5r": ("kitti_k5r", dict(window=WIN, iters=ITERS, snap=K5R_SNAP)),
}


def run_job(item):
    name, (kind, kw) = item
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = {}
        if kind == "kitti":
            out["T"], out["st"] = ba.stereo_vo_ba(kitti_frames(0, NK), K, B_M, **kw)
        elif kind == "kitti_k5r":
            out["T"], out["st"] = ba.stereo_vo_ba(kitti_frames(*K5R_FRAMES), K, B_M, **kw)
        elif kind == "k4r":
            def null_count(p, s, fixed=()):
                """Eigenvalues of the Jacobi-scaled, undamped reduced camera matrix (free coordinates) at or below
                its rounding floor (K4r's docstring); returns (count, floor, eigenvalues / largest)."""
                U, V, W, gc, gp = ba.normal_blocks(p, s)
                S, Y, E, _ = ba.reduced_camera_matrix(U, V, W, p.ci, p.pj)
                fr = ba.free_mask(len(s.T), p.cdim, fixed)
                Sab = np.abs((abs(Y) @ abs(E).T).toarray())
                i = np.arange(len(U))
                Sab.reshape(len(U), p.cdim, len(U), p.cdim)[i, :, i, :] += np.abs(U)
                q = 1 / np.sqrt(np.diag(S)[fr])
                Ss = S[np.ix_(fr, fr)] * q[:, None] * q[None, :]
                Sa = Sab[np.ix_(fr, fr)] * q[:, None] * q[None, :]
                m = np.bincount(p.ci, minlength=len(s.T)).max()
                floor = np.finfo(float).eps * (m + len(Ss)) * np.linalg.norm(Sa, 2)
                e = np.linalg.eigvalsh(Ss)
                return int((np.abs(e) <= floor).sum()), floor, e / e[-1]
            p49, s49, _, _ = bal_problem(BAL / "problem-49-7776-pre.txt.bz2")      # the check's own test (seen data)
            out["self_free"] = null_count(p49, s49)[0]
            out["self_held"] = null_count(p49, s49, ba.gauge_fix(p49, s49))[0]
            p, s, _, _ = bal_problem(BAL_K4R)
            out["count"], out["floor"], out["eig"] = null_count(p, s)
            out["n"], out["C"], out["P"], out["obs"] = 9 * len(s.T), len(s.T), len(s.X), len(p.ci)
            out["gn_singular"] = ba.solve(p, s, method="gn", max_iter=1)[1]["singular"]
        elif kind == "euroc":
            maps, Ke, be, files, _, _ = euroc_setup()
            out["T"], out["st"] = ba.stereo_vo_ba(euroc_frames(maps, files), Ke, be, **kw)
        elif kind == "bal49":
            import bz2
            import tempfile
            import gtsam
            path = BAL / "problem-49-7776-pre.txt.bz2"
            p, s = ba.read_bal(path)
            out["behind0"] = behind(p, s)
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as fh:          # GTSAM's own reader
                fh.write(bz2.open(path, "rt").read()); fh.flush()
                d = gtsam.readBal(fh.name)
            out["reader_rel"] = max(np.abs(np.array([d.camera(i).calibration().fx() for i in range(len(s.T))])
                                           / s.c[:, 0] - 1).max(),
                                    (np.abs(np.array([d.track(j).point3() for j in range(len(s.X))]) - s.X)
                                     / np.abs(s.X).max()).max())
            g, v = gtsam_bal(p, s)                                                # every observation, default LM
            r = gtsam.LevenbergMarquardtOptimizer(g, v).optimize()
            out["default_cost"], out["default_behind"] = g.error(r), behind(p, gtsam_bal_state(r, s))
            out["n_obs"] = len(p.ci)
            p, s, _, _ = bal_problem(path)
            out["overfix"] = ba.solve(p, s, fixed=[0], max_iter=200)[1]["cost"][-1]   # all 9 parameters of camera 0
            out["gaugefix"] = ba.solve(p, s, fixed=ba.gauge_fix(p, s), max_iter=200)[1]["cost"][-1]
        else:
            p, s, out["drop_obs"], out["drop_pts"] = bal_problem(BAL_B1)
            if kw == "gtsam":
                import gtsam
                g, v = gtsam_bal(p, s)
                prm = gtsam.LevenbergMarquardtParams()
                prm.setDiagonalDamping(True); prm.setlambdaInitial(1e-3); prm.setUseFixedLambdaFactor(False)
                o = gtsam.LevenbergMarquardtOptimizer(g, v, prm)
                cost = [o.error()]
                for _ in range(200):                                   # until the relative decrease is below 1e-12
                    o.iterate()
                    cost.append(o.error())
                    if cost[-2] - cost[-1] < 1e-12 * cost[-2]:
                        break
                out["s"], out["hist"] = gtsam_bal_state(o.values(), s), {"cost": cost}
                out["start_cost"] = g.error(v)
            else:
                fixed = ba.gauge_fix(p, s) if kw == "fixed" else ()
                out["s"], out["hist"] = ba.solve(p, s, fixed=fixed, max_iter=200)
            out["behind"] = behind(p, out["s"])
    out["warnings"] = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    out["sec"] = time.time() - t0
    return name, out


print(f"running {len(JOBS)} jobs in parallel on {'smoke' if SMOKE else 'full'} data")
POOL = mp.get_context("fork").Pool(len(JOBS))
ASYNC = POOL.map_async(run_job, JOBS.items())
t_start = time.time()
_wcat = warnings.catch_warnings(record=True)       # warnings in this process (the synthetic checks)
WARN = _wcat.__enter__()
warnings.simplefilter("always")

# ================================================================ J1: Jacobians against central differences


def numjac(p, s, k):
    """Central differences of observation k's whitened residual through the retraction, one column at a time,
    each step scaled so that the residual moves by about 1e-4."""
    _, Jc, Jp = p.blocks(s)
    C_, P_ = len(s.T), len(s.X)
    out = []
    for J, n, who in ((Jc[k], p.cdim, "c"), (Jp[k], 3, "p")):
        cols = []
        for j in range(n):
            h = 1e-4 / max(np.abs(J[:, j]).max(), 1e-12)
            def r(e):
                dc, dp = np.zeros((C_, p.cdim)), np.zeros((P_, 3))
                (dc[p.ci[k]] if who == "c" else dp[p.pj[k]])[j] = e
                return p.residual(p.retract(s, dc.ravel(), dp.ravel()))[k]
            cols.append((r(h) - r(-h)) / (2 * h))
        out.append(np.stack(cols, 1))
    return out


def j1(p, s, ks):
    _, Jc, Jp = p.blocks(s)
    worst = 0.0
    for k in ks:
        nc, npt = numjac(p, s, k)
        worst = max(worst, np.abs(nc - Jc[k]).max() / np.abs(Jc[k]).max(), np.abs(npt - Jp[k]).max() / np.abs(Jp[k]).max())
    return worst


rng = np.random.default_rng(0)
mono = ba.synthetic_scene(n_cams=8, n_pts=200)
stereo = ba.synthetic_scene(n_cams=8, n_pts=200, stereo=True)
st_mono = stereo["prob"]
# stereo with a fifth of the u_R missing, as on KITTI
zs = st_mono.z.copy(); zs[rng.random(len(zs)) < 0.2, 2] = np.nan
st_mixed = ba.BA(st_mono.ci, st_mono.pj, zs, 1.0, st_mono.K, st_mono.b)
bal_p, bal_s = ba.read_bal(BAL / "problem-49-7776-pre.txt.bz2")
sel = rng.choice(len(bal_p.ci), 50, replace=False)
bal_small = ba.BA(bal_p.ci[sel], bal_p.pj[sel], bal_p.z[sel])
j1v = {nm: j1(p, s, rng.choice(len(p.ci), 50, replace=False) if len(p.ci) > 50 else range(len(p.ci)))
       for nm, p, s in (("pinhole", mono["prob"], mono["init"]), ("stereo", st_mixed, stereo["init"]),
                        ("BAL", bal_small, bal_s))}
R.check("J1 Jacobians equal central differences", max(j1v.values()) <= 1e-6,
        ", ".join(f"{k} {v:.1e}" for k, v in j1v.items()))
for k_, v_ in j1v.items():
    R[f"j1_{k_.lower()}"] = f"{v_:.0e}"

# ================================================================ S1-S4: the Schur complement


def damped(p, s, mu=1.0, kernel=opt.L2):
    U, V, W, gc, gp = ba.normal_blocks(p, s, kernel)
    return U + mu * np.eye(U.shape[1]), V + mu * np.eye(3), W, gc, gp


def full_step(U, V, W, ci, pj, gc, gp, free):
    H = ba.full_hessian(U, V, W, ci, pj).tocsc()
    f = np.r_[free, np.ones(3 * len(V), bool)]
    x = np.zeros(len(f))
    x[f] = opt._solve(H[f][:, f], -np.r_[gc.ravel(), gp.ravel()][f])
    return x


p, s = stereo["prob"], stereo["init"]
U, V, W, gc, gp = damped(p, s)
free = ba.free_mask(len(s.T), 6, [0])
dc, dp = ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free)
x = full_step(U, V, W, p.ci, p.pj, gc, gp, free)
s1_syn = np.abs(np.r_[dc, dp] - x).max() / np.abs(x).max()

# S2, S3 at the truth, undamped, camera 0 held (stereo: the gauge is then removed)
U, V, W, gc, gp = ba.normal_blocks(p, stereo["truth"])
S, *_ = ba.reduced_camera_matrix(U, V, W, p.ci, p.pj)
H = ba.full_hessian(U, V, W, p.ci, p.pj).toarray()
f = np.r_[free, np.ones(3 * len(s.X), bool)]
Hf, Sf = H[np.ix_(f, f)], S[np.ix_(free, free)]
Hi = np.linalg.inv(Hf)
nf = free.sum()
s2 = np.abs(np.linalg.inv(Sf) - Hi[:nf, :nf]).max() / np.abs(Hi[:nf, :nf]).max()
R.check("S2 S^-1 is the camera block of H^-1", s2 <= 1e-8, f"{s2:.1e}")
kS, kH = np.linalg.cond(Sf), np.linalg.cond(Hf)
R.check("S3 cond(S) <= cond(H)", kS <= kH, f"{kS:.3g} <= {kH:.3g}")
R["s2_rel"], R["cond_S"], R["cond_H"] = f"{s2:.0e}", f"{kS:.2g}", f"{kH:.2g}"

# S4: the Schur LM against opt.solve on the full sparse system
sA, hA = ba.solve(p, s, fixed=[0])
sB, hB = opt.solve(ba.FullProblem(p, len(s.T), len(s.X), [0]), s)
m = min(len(hA["cost"]), len(hB["cost"]))
s4c = np.abs(np.array(hA["cost"][:m]) - np.array(hB["cost"][:m])).max() / hA["cost"][-1]
s4s = max(np.abs(sA.T - sB.T).max(), np.abs(sA.X - sB.X).max())
R.check("S4 Schur LM equals opt.solve", s4c <= 1e-9 and abs(len(hA["cost"]) - len(hB["cost"])) <= 1 and s4s <= 1e-8,
        f"costs {s4c:.1e}, iterations {len(hA['cost']) - 1} and {len(hB['cost']) - 1}, states {s4s:.1e}")
R["s4_cost"], R["s4_state"], R["s4_iters"] = f"{s4c:.0e}", f"{s4s:.0e}", len(hA["cost"]) - 1

# ================================================================ T1: timing


def best_time(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return min(t)


sizes = [150, 300, 600, 1200, 2400]
tim = []
for n in sizes:
    sc = ba.synthetic_scene(n_cams=10, n_pts=n, stereo=True, seed=n)
    p, s = sc["prob"], sc["init"]
    U, V, W, gc, gp = damped(p, s)
    free = ba.free_mask(10, 6, [0])
    Hs = ba.full_hessian(U, V, W, p.ci, p.pj).tocsc()
    fr = np.r_[free, np.ones(3 * n, bool)]
    Hs, rhs = Hs[fr][:, fr], -np.r_[gc.ravel(), gp.ravel()][fr]
    Hd = Hs.toarray()
    rep = 3 if n <= 600 else 1
    tim.append((n, best_time(lambda: ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, free), rep),
                best_time(lambda: opt._solve(Hs, rhs), rep),
                best_time(lambda: cho_solve(cho_factor(Hd), rhs), rep)))
tim = np.array(tim)
slope = [np.polyfit(np.log(tim[:, 0]), np.log(tim[:, j]), 1)[0] for j in (1, 2, 3)]
ratio = tim[-1, 3] / tim[-1, 1]
R.check("T1 Schur scales linearly in the points, dense does not", slope[0] <= 1.3 and slope[2] >= 2 and ratio >= 10,
        f"slopes Schur {slope[0]:.2f}, sparse {slope[1]:.2f}, dense {slope[2]:.2f}; dense/Schur at {sizes[-1]} points "
        f"{ratio:.0f}")
R["t1_slope_schur"], R["t1_slope_sparse"], R["t1_slope_dense"] = (f"{v:.2f}" for v in slope)
R["t1_ratio"], R["t1_n"] = f"{ratio:.0f}", sizes[-1]
R["t1_ms_schur"], R["t1_ms_sparse"], R["t1_ms_dense"] = (f"{1000 * tim[-1, j]:.0f}" for j in (1, 2, 3))

# ================================================================ G1: GTSAM on a synthetic monocular scene
import gtsam

g1 = ba.synthetic_scene(n_cams=8, n_pts=200, seed=1)
p, s0 = g1["prob"], g1["init"]
sM, hM = ba.solve(p, s0, fixed=[0, 1], max_iter=200)
g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
Kg = gtsam.Cal3_S2(g1["K"][0, 0], g1["K"][1, 1], 0.0, g1["K"][0, 2], g1["K"][1, 2])
nm = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
for i, T in enumerate(s0.T):
    v.insert(gtsam.symbol("x", i), gtsam.Pose3(np.linalg.inv(T)))
for j, X in enumerate(s0.X):
    v.insert(gtsam.symbol("l", j), X)
for k in range(len(p.ci)):
    g.add(gtsam.GenericProjectionFactorCal3_S2(p.z[k], nm, gtsam.symbol("x", int(p.ci[k])),
                                               gtsam.symbol("l", int(p.pj[k])), Kg))
for i in (0, 1):
    g.add(gtsam.NonlinearEqualityPose3(gtsam.symbol("x", i), gtsam.Pose3(np.linalg.inv(g1["truth"].T[i]))))
prm = gtsam.LevenbergMarquardtParams()
prm.setMaxIterations(200); prm.setRelativeErrorTol(1e-15); prm.setAbsoluteErrorTol(0)
rG = gtsam.LevenbergMarquardtOptimizer(g, v, prm).optimize()
TgG = np.array([np.linalg.inv(rG.atPose3(gtsam.symbol("x", i)).matrix()) for i in range(len(s0.T))])
XgG = np.array([rG.atPoint3(gtsam.symbol("l", j)) for j in range(len(s0.X))])
g1c = abs(g.error(rG) / hM["cost"][-1] - 1)
g1t = max(np.abs(TgG[:, :3, 3] - sM.T[:, :3, 3]).max(),
          max(pose.rotation_angle(a[:3, :3].T @ b_[:3, :3]) for a, b_ in zip(TgG, sM.T)))
g1x = np.abs(XgG - sM.X).max()
R.check("G1 equals GTSAM's projection factors", g1c <= 1e-6 and g1t <= 1e-6 and g1x <= 1e-5,
        f"cost {g1c:.1e}, poses {g1t:.1e}, points {g1x:.1e} m")
R["g1_cost"], R["g1_pose"], R["g1_pts"] = f"{g1c:.0e}", f"{g1t:.0e}", f"{g1x:.0e}"

# ================================================================ C1, C2: is the minimum where the noise puts it?
two_f, nees = [], []
for seed in range(50):
    sc = ba.synthetic_scene(n_cams=8, n_pts=200, seed=100 + seed)
    p, tr = sc["prob"], sc["truth"]
    sF, hF = ba.solve(p, sc["init"], fixed=[0, 1], max_iter=200)
    two_f.append(2 * hF["cost"][-1])
    U, V, W, gc, gp = ba.normal_blocks(p, sF)
    free = ba.free_mask(8, 6, [0, 1])
    Hn = ba.full_hessian(U, V, W, p.ci, p.pj).toarray()
    fr = np.r_[free, np.ones(3 * len(tr.X), bool)]
    d = np.r_[np.concatenate([lie.log_se3(pose.inv_T(a) @ b_) for a, b_ in zip(sF.T, tr.T)])[free],
              (tr.X - sF.X).ravel()]
    nees.append(d @ Hn[np.ix_(fr, fr)] @ d)
n_free = int(fr.sum())
dof = 2 * len(p.ci) - n_free
c1, c2 = np.mean(two_f), np.mean(nees)
R.check("C1 2F follows chi-square(dof)", abs(c1 - dof) <= 3 * np.sqrt(2 * dof / 50),
        f"mean {c1:.1f}, dof {dof}, bound +-{3 * np.sqrt(2 * dof / 50):.1f}")
R.check("C2 NEES follows chi-square(n_free)", abs(c2 - n_free) <= 3 * np.sqrt(2 * n_free / 50),
        f"mean {c2:.1f}, n_free {n_free}, bound +-{3 * np.sqrt(2 * n_free / 50):.1f}")
R["c1_mean"], R["c1_dof"], R["c2_mean"], R["c2_n"] = f"{c1:.0f}", dof, f"{c2:.0f}", n_free

# ================================================================ K1-K3: the gauge
eigs, k1 = {}, []
for nm_, sc, scale, want in (("mono", mono, True, 7), ("stereo", stereo, False, 6)):
    p, tr = sc["prob"], sc["truth"]
    U, V, W, gc, gp = ba.normal_blocks(p, tr)
    H = ba.full_hessian(U, V, W, p.ci, p.pj).toarray()
    e = np.linalg.eigvalsh(H)
    G = ba.gauge_basis(p, tr, scale=scale)
    eigs[nm_] = e[:14] / e[-1]
    k1.append((nm_, int((e < 1e-10 * e[-1]).sum()), want, np.abs(H @ G).max() / np.abs(H).max()))
U, V, W, gc, gp = ba.normal_blocks(bal_p, bal_s)
Sb, *_ = ba.reduced_camera_matrix(U, V, W, bal_p.ci, bal_p.pj)
q = 1 / np.sqrt(np.diag(Sb))
eb = np.linalg.eigvalsh(Sb * q[:, None] * q[None, :])
eigs["BAL"] = eb[:14] / eb[-1]
k1.append(("BAL", int((eb < 1e-10 * eb[-1]).sum()), 7, 0.0))
R.check("K1 null space of H is the gauge", all(n == w and hg <= 1e-9 for _, n, w, hg in k1),
        "; ".join(f"{a}: {n} (want {w}), |HG| {hg:.0e}" for a, n, w, hg in k1))
R["k1_gap_mono"] = f"{eigs['mono'][7]:.0e}"
R["k1_gap_stereo"] = f"{eigs['stereo'][6]:.0e}"


def gauge_identity(p, s0, hist):
    """Per step: |G^T D dx| / (|G| |D dx|), the step size |dx|, and |mu G^T D dx| / |G^T g| (the gauge part of the
    step over that of the computed gradient), with G, D and g at the state each step started from."""
    out, s_ = [], s0
    for dcx, dpx, D, mu in hist["steps"]:
        G = ba.gauge_basis(p, s_, scale=p.b is None)
        _, _, _, gc_, gp_ = ba.normal_blocks(p, s_)
        Dd = D * np.r_[dcx, dpx]
        out.append((np.abs(G.T @ Dd).max() / (np.linalg.norm(G) * np.linalg.norm(Dd)), np.linalg.norm(np.r_[dcx, dpx]),
                    mu * np.linalg.norm(G.T @ Dd) / np.linalg.norm(G.T @ np.r_[gc_.ravel(), gp_.ravel()])))
        s_ = p.retract(s_, dcx, dpx)
    return np.array(out)


p, s0 = mono["prob"], mono["init"]
gfix = ba.gauge_fix(p, s0)
sFx, hFx = ba.solve(p, s0, fixed=gfix, max_iter=200)
c_, R_, t_ = ev.umeyama(sFx.X, s0.X, with_scale=True)
X_near = c_ * sFx.X @ R_.T + t_           # the gauge-fixed map moved to the copy of it nearest the start (K3b)
k3 = {}
for sc_ in ("marquardt", "levenberg"):
    sFr, hFr = ba.solve(p, s0, scaling=sc_, max_iter=200, keep_steps=True)
    c_, R_, t_ = ev.umeyama(sFr.X, sFx.X, with_scale=True)
    k3[sc_] = dict(gid=gauge_identity(p, s0, hFr), cost=abs(hFr["cost"][-1] / hFx["cost"][-1] - 1),
                   fit=np.sqrt(((c_ * sFr.X @ R_.T + t_ - sFx.X) ** 2).sum(1).mean()),
                   drift=np.sqrt(((sFr.X - sFx.X) ** 2).sum(1).mean()), singular=hFr["singular"],
                   drift_near=np.sqrt(((sFr.X - X_near) ** 2).sum(1).mean()), iters=len(hFr["cost"]) - 1, hist=hFr)
gid = max(v_["gid"][:, 0].max() for v_ in k3.values())
R.check("K2 every LM step is D-orthogonal to the gauge", gid <= 1e-8, f"worst {gid:.1e} over "
        f"{sum(len(v_['hist']['steps']) for v_ in k3.values())} steps")
R["k2_worst"] = f"{gid:.0e}"
# after K2 failed in the smoke run: the departure grows as the steps shrink, and at the last steps the gauge part of
# the step is the gauge part of the computed gradient (rounding) divided by mu (ledger.md)
for k_, v_ in k3.items():
    gi = v_["gid"]
    R[f"k2_{k_[0]}_big"] = f"{gi[gi[:, 1] >= 1e-3 * gi[0, 1], 0].max():.0e}"     # steps above 1e-3 of the first
    R[f"k2_{k_[0]}_last"], R[f"k2_{k_[0]}_last_step"] = f"{gi[-1, 0]:.0e}", f"{gi[-1, 1]:.0e}"
    R[f"k2_{k_[0]}_last_ratio"] = f"{gi[-1, 2]:.3f}"
km, kl = k3["marquardt"], k3["levenberg"]
R.check("K3 nothing held: same minimum, the map drifts", max(km["cost"], kl["cost"]) <= 1e-9 and
        max(km["fit"], kl["fit"]) <= 1e-5 and km["drift"] > kl["drift"],
        f"cost {km['cost']:.0e} / {kl['cost']:.0e}, fit RMS {km['fit']:.0e} / {kl['fit']:.0e} m, drift Marquardt "
        f"{km['drift']:.3g} m, Levenberg {kl['drift']:.3g} m (ended singular: {km['singular']}, {kl['singular']})")
R.check("K3b (post hoc) drift from the gauge-fixed map's copy nearest the start: Marquardt > Levenberg",
        km["drift_near"] > kl["drift_near"], f"Marquardt {1000 * km['drift_near']:.1f} mm, Levenberg "
        f"{1000 * kl['drift_near']:.1f} mm; that copy is {1000 * np.sqrt(((X_near - sFx.X) ** 2).sum(1).mean()):.0f} mm "
        f"from the gauge-fixed map")
R["k3_drift_m"], R["k3_drift_l"] = f"{1000 * km['drift']:.0f}", f"{1000 * kl['drift']:.0f}"
R["k3_near_m"], R["k3_near_l"] = f"{1000 * km['drift_near']:.0f}", f"{1000 * kl['drift_near']:.0f}"
R["k3_near_fix"] = f"{1000 * np.sqrt(((X_near - sFx.X) ** 2).sum(1).mean()):.0f}"
R["k3_cost"], R["k3_fit"] = f"{max(km['cost'], kl['cost']):.0e}", f"{max(km['fit'], kl['fit']):.0e}"
R["k3_iters_m"], R["k3_iters_l"], R["k3_iters_fix"] = km["iters"], kl["iters"], len(hFx["cost"]) - 1


# ---------------------------------------------------------------- K2r, K3r (registered after the decision of 2026-12-20)
def gauge_floor(p, s_, step, D, mu):
    """K2r: mu |G^T D dx| over its rounding floor eps |G|_F (m + N) (|g_abs| + tr(H + mu D) |dx|) (docstring)."""
    G = ba.gauge_basis(p, s_, scale=p.b is None)
    r_, Jc_, Jp_ = p.blocks(s_)
    ga = np.zeros((len(s_.T), p.cdim)); gpa = np.zeros((len(s_.X), 3))
    np.add.at(ga, p.ci, np.einsum("nid,ni->nd", np.abs(Jc_), np.abs(r_)))
    np.add.at(gpa, p.pj, np.einsum("nid,ni->nd", np.abs(Jp_), np.abs(r_)))
    trH = (Jc_ ** 2).sum() + (Jp_ ** 2).sum()
    m, N = 2 * np.bincount(p.ci).max(), len(step)
    floor = np.finfo(float).eps * np.linalg.norm(G) * (m + N) * (
        np.linalg.norm(np.r_[ga.ravel(), gpa.ravel()]) + (trH + mu * D.sum()) * np.linalg.norm(step))
    return mu * np.linalg.norm(G.T @ (D * step)) / floor


sM, hM = ba.solve(p, s0, max_iter=1, keep_steps=True)                # the check's own test on seed 0 (seen data)
dcx, dpx, D0, mu0 = hM["steps"][0]
st0 = np.r_[dcx, dpx]
G0 = ba.gauge_basis(p, s0, scale=True)
bad = st0 + G0 @ np.ones(7) * 1e-4 * np.linalg.norm(st0) / np.linalg.norm(G0 @ np.ones(7))
k2r_self = (gauge_floor(p, s0, st0, D0, mu0), gauge_floor(p, s0, bad, D0, mu0))
assert k2r_self[0] <= 1 < k2r_self[1], f"K2r's own test: {k2r_self}"
k2r, k3r = [], []
for sd in K2R_SEEDS:
    sc_ = ba.synthetic_scene(n_cams=8, n_pts=200, seed=sd)
    pr, s0r = sc_["prob"], sc_["init"]
    sFxr, hFxr = ba.solve(pr, s0r, fixed=ba.gauge_fix(pr, s0r), max_iter=200)
    c_, R_, t_ = ev.umeyama(sFxr.X, s0r.X, with_scale=True)
    Xn = c_ * sFxr.X @ R_.T + t_
    row = {}
    for sc in ("marquardt", "levenberg"):
        sFr, hFr = ba.solve(pr, s0r, scaling=sc, max_iter=200, keep_steps=True)
        s_ = s0r
        for dcx, dpx, D, mu in hFr["steps"]:
            k2r.append(gauge_floor(pr, s_, np.r_[dcx, dpx], D, mu))
            s_ = pr.retract(s_, dcx, dpx)
        c_, R_, t_ = ev.umeyama(sFr.X, sFxr.X, with_scale=True)
        row[sc] = (abs(hFr["cost"][-1] / hFxr["cost"][-1] - 1),
                   np.sqrt(((c_ * sFr.X @ R_.T + t_ - sFxr.X) ** 2).sum(1).mean()),
                   np.sqrt(((sFr.X - Xn) ** 2).sum(1).mean()))
    k3r.append(row)
k2r = np.array(k2r)
R.check("K2r (registered after the decision of 2026-12-20) the step's gauge part is at its rounding floor",
        k2r.max() <= 1, f"largest mu |G^T D dx| / floor {k2r.max():.2g} over {len(k2r)} steps, seeds "
        f"{K2R_SEEDS[0]} to {K2R_SEEDS[-1]}; own test: {k2r_self[0]:.1g} (must pass), {k2r_self[1]:.1g} (must fail)")
R["k2r_worst"], R["k2r_steps"], R["k2r_median"] = f"{k2r.max():.1g}", len(k2r), f"{np.median(k2r):.0e}"
k3r_cost = max(v[s][0] for v in k3r for s in v)
k3r_fit = max(v[s][1] for v in k3r for s in v)
k3r_wins = sum(v["marquardt"][2] > v["levenberg"][2] for v in k3r)
R.check("K3r (registered after the decision of 2026-12-20) drift from the nearest copy: Marquardt > Levenberg",
        k3r_cost <= 1e-9 and k3r_fit <= 1e-5 and k3r_wins >= 9,
        f"cost {k3r_cost:.0e}, fit RMS {k3r_fit:.0e} m; Marquardt drifts further in {k3r_wins} of {len(k3r)} scenes "
        f"(median {1000 * np.median([v['marquardt'][2] for v in k3r]):.0f} mm against "
        f"{1000 * np.median([v['levenberg'][2] for v in k3r]):.0f} mm)")
R["k3r_wins"], R["k3r_n"] = k3r_wins, len(k3r)
R["k3r_med_m"] = f"{1000 * np.median([v['marquardt'][2] for v in k3r]):.0f}"
R["k3r_med_l"] = f"{1000 * np.median([v['levenberg'][2] for v in k3r]):.0f}"

# ================================================================ R1: robust kernels
kc = np.sqrt(5.991)
kernels = {"L2": opt.L2, "Huber": opt.huber(kc), "Cauchy": opt.cauchy(kc)}
fracs = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
rob = {k_: [] for k_ in kernels}
for fr_ in fracs:
    sc = ba.synthetic_scene(n_cams=10, n_pts=400, outliers=fr_, seed=7)
    for k_, ker in kernels.items():
        sR, _ = ba.solve(sc["prob"], sc["init"], ker, fixed=[0, 1], max_iter=100)
        rob[k_].append(np.sqrt(((sR.X - sc["truth"].X) ** 2).sum(1).mean()))
i10, clean_err = fracs.index(0.1), rob["L2"][0]
r1 = (rob["L2"][i10] > 2 * clean_err, rob["Huber"][i10] < rob["L2"][i10], rob["Cauchy"][i10] <= 1.5 * clean_err)
R.check("R1 robust kernels with 10 % outliers", all(r1),
        f"point RMS clean {1000 * clean_err:.1f} mm; 10 %: L2 {1000 * rob['L2'][i10]:.1f}, Huber "
        f"{1000 * rob['Huber'][i10]:.1f}, Cauchy {1000 * rob['Cauchy'][i10]:.1f} mm")
for k_ in kernels:
    R[f"r1_{k_.lower()}_mm"] = f"{1000 * rob[k_][i10]:.1f}"
R["r1_clean_mm"] = f"{1000 * clean_err:.1f}"
R["r1_cauchy40_mm"], R["r1_huber40_mm"] = f"{1000 * rob['Cauchy'][-1]:.1f}", f"{1000 * rob['Huber'][-1]:.1f}"

# ================================================================ the exercise's numbers (exercise.py, same scene)
ex = ba.synthetic_scene(n_cams=6, n_pts=100, seed=3)
p, s0 = ex["prob"], ex["init"]
_, Jc, Jp = p.blocks(s0)
U, V, W, gc, gp = ba.normal_blocks(p, s0)
dc, dp = ba.schur_solve(U, V, W, p.ci, p.pj, gc, gp, ba.free_mask(6, 6, [0, 1]))
sE, hE = ba.solve(p, s0, fixed=[0, 1])
R["ex_jac_abs_sum"] = f"{np.abs(Jc).sum() + np.abs(Jp).sum():.6e}"
R["ex_gn_step_norm"] = f"{np.linalg.norm(np.r_[dc, dp]):.6e}"
R["ex_cost"], R["ex_iters"] = f"{hE['cost'][-1]:.6e}", len(hE["cost"]) - 1
R["ex_pt_rms_mm"] = f"{1000 * np.sqrt(((sE.X - ex['truth'].X) ** 2).sum(1).mean()):.4f}"

R["main_min"] = f"{(time.time() - t_start) / 60:.1f}"
print(f"synthetic checks done in {R.values['main_min']} min; waiting for the jobs")
_wcat.__exit__(None, None, None)
RES = dict(ASYNC.get())
POOL.close()
for k_, r_ in RES.items():
    print(f"  {k_}: {r_['sec']:.0f} s, warnings {len(r_['warnings'])}")
R["run_minutes"] = f"{(time.time() - t_start) / 60:.1f}"

# ================================================================ BAL
p, s, R["bal_drop_obs"], R["bal_drop_pts"] = bal_problem(BAL_B1)
R["bal_name"] = BAL_B1.name.replace("-pre.txt.bz2", "")
R["bal_cams"], R["bal_pts"], R["bal_obs"] = len(s.T), len(s.X), len(p.ci)
Gm, Gg = RES["bal_mine"], RES["bal_gtsam"]
b0 = abs(Gg["start_cost"] / ba.cost(p, s) - 1)
R.check("B0 BAL start cost equals GTSAM's", b0 <= 1e-12, f"{ba.cost(p, s):.6f} against {Gg['start_cost']:.6f} "
        f"({b0:.0e})")
fm, fg = Gm["hist"]["cost"][-1], Gg["hist"]["cost"][-1]
b1 = abs(fm / fg - 1)
R.check(f"B1 BAL {R.values['bal_name']}: the same minimum as GTSAM", b1 <= 1e-4 and Gm["behind"] == 0 and
        Gg["behind"] == 0, f"slamfoundry.ba {fm:.4f} ({len(Gm['hist']['cost']) - 1} iterations), GTSAM {fg:.4f} "
        f"({len(Gg['hist']['cost']) - 1}); relative {b1:.1e}; behind a camera {Gm['behind']}, {Gg['behind']}")
R["bal_start"], R["bal_mine"], R["bal_gtsam"], R["bal_rel"] = f"{ba.cost(p, s):.1f}", f"{fm:.3f}", f"{fg:.3f}", f"{b1:.0e}"
R["bal_iters_mine"], R["bal_iters_gtsam"] = len(Gm["hist"]["cost"]) - 1, len(Gg["hist"]["cost"]) - 1
R["bal_px_rms"] = f"{np.sqrt(2 * fm / len(p.ci) / 2):.2f}"
R["bal_sec_mine"], R["bal_sec_gtsam"] = f"{Gm['sec']:.0f}", f"{Gg['sec']:.0f}"
Gf = RES["bal_free"]
R.check("K4 (post hoc) BAL with nothing held fails to factorise", Gf["hist"]["singular"],
        f"ended singular: {Gf['hist']['singular']} after {len(Gf['hist']['cost']) - 1} iterations at mu "
        f"{Gf['hist']['mu'][-1]:.0e}, cost {Gf['hist']['cost'][-1]:.4f}")
B49 = RES["bal49"]
R["b49_behind0"], R["b49_reader_rel"] = B49["behind0"], f"{B49['reader_rel']:.0e}"
R["b49_default_cost"], R["b49_default_behind"], R["b49_obs"] = f"{B49['default_cost']:.0f}", B49["default_behind"], B49["n_obs"]
R["b49_overfix"], R["b49_gaugefix"] = f"{B49['overfix']:.1f}", f"{B49['gaugefix']:.1f}"
R["k4_mu"], R["k4_cost"] = f"{Gf['hist']['mu'][-1]:.0e}", f"{Gf['hist']['cost'][-1]:.3f}"
K4 = RES["k4r"]
assert K4["self_free"] == 7 and K4["self_held"] == 0, f"K4r's own test: {K4['self_free']}, {K4['self_held']}"
R.check("K4r (registered after the decision of 2026-12-20) mu = 0, nothing held: 7 eigenvalues at rounding level",
        K4["count"] == 7, f"problem-21-11315: {K4['count']} of {K4['n']} at or below the floor {K4['floor']:.1e}; "
        f"8 smallest / largest {', '.join(f'{x:.0e}' for x in K4['eig'][:8])}; Gauss-Newton failed to factorise: "
        f"{K4['gn_singular']} (reported); own test on problem-49: {K4['self_free']} free, {K4['self_held']} held")
R["k4r_count"], R["k4r_floor"], R["k4r_eig8"] = K4["count"], f"{K4['floor']:.0e}", f"{K4['eig'][7]:.0e}"
R["k4r_eig7"] = f"{np.abs(K4['eig'][:7]).max():.0e}"
R["k4r_gn"], R["k4r_cams"], R["k4r_pts"] = K4["gn_singular"], K4["C"], K4["P"]

# ================================================================ KITTI


def seg_rows(T_est, T_gt=TG):
    return ev.kitti_segment_errors(T_gt, T_est)


def pct(rows):
    return 100 * rows[:, 2].mean() if len(rows) else np.nan


T0_, Tb_ = RES["kitti_w0"]["T"], RES["kitti_ba"]["T"]
rw0, rba = seg_rows(T0_), seg_rows(Tb_)
hw0, hba = rw0[rw0[:, 0] >= HELD], rba[rba[:, 0] >= HELD]
kf0, kfb = int(RES["kitti_w0"]["st"]["keyframe"].sum()), int(RES["kitti_ba"]["st"]["keyframe"].sum())
R["kb_w0_terr"], R["kb_ba_terr"] = f"{pct(rw0):.2f}", f"{pct(rba):.2f}"
R["kb_w0_held"], R["kb_ba_held"] = f"{pct(hw0):.2f}", f"{pct(hba):.2f}"
R["kb_w0_rerr"], R["kb_ba_rerr"] = (f"{np.degrees(r_[:, 3].mean()) * 100:.2f}" for r_ in (hw0, hba))
R["kb_w0_kf"], R["kb_ba_kf"], R["kb_n_held"] = kf0, kfb, len(hba)
R["kb_lost"] = int(RES["kitti_ba"]["st"]["lost"].sum())
for nm_, T_ in (("w0", T0_), ("ba", Tb_)):
    R[f"kb_{nm_}_ate"] = f"{ev.ate(TG, ev.align(TG, T_, 'se3')[0])[1]:.2f}"
st_ba = RES["kitti_ba"]["st"]["ba"]
R["kb_ba_cams"], R["kb_ba_pts"], R["kb_ba_obs"] = (int(np.median(st_ba[:, j])) for j in (0, 1, 2))
R["kb_ba_ms"], R["kb_ba_total_s"] = f"{1000 * np.median(st_ba[:, 4]):.0f}", f"{st_ba[:, 4].sum():.0f}"
R["kb_ms_frame_w0"], R["kb_ms_frame_ba"] = (f"{1000 * RES[k_]['sec'] / NK:.0f}" for k_ in ("kitti_w0", "kitti_ba"))
kb0 = kf0 == int(CH10["st_kf"]) and abs(pct(rw0) - float(CH10["st_terr"])) <= 0.005
_, Ke, be, _, TgE, okE = euroc_setup()
ateE = {k_: ev.ate(TgE[okE], ev.align(TgE[okE], RES[k_]["T"][okE], "se3")[0])[1] for k_ in ("eu_w0", "eu_ba")}
kb0e = abs(ateE["eu_w0"] - float(CH10["eu_ate_m"])) <= 0.0005
R.check("KB0 window 0 reproduces chapter 10", kb0 and kb0e,
        f"keyframes {kf0} (chapter 10: {CH10['st_kf']}), t_err {pct(rw0):.3f} % ({CH10['st_terr']}), EuRoC ATE "
        f"{ateE['eu_w0']:.4f} m ({CH10['eu_ate_m']})")
R["eu_w0_ate"], R["eu_ba_ate"] = f"{ateE['eu_w0']:.3f}", f"{ateE['eu_ba']:.3f}"
R["eu_lost"] = int(RES["eu_ba"]["st"]["lost"].sum())
orb_held = float(CH10["orb_st_terr_held"])
gain = pct(hw0) - pct(hba)
closed = gain / (pct(hw0) - orb_held)
R["dev_w0"], R["dev_ba"], R["dev_gain"] = f"{DEV['w0']:.2f}", f"{DEV['ba']:.2f}", f"{DEV['w0'] - DEV['ba']:.2f}"
R["gap_third"] = f"{(pct(hw0) - orb_held) / 3:.2f}"
R["kb_gain"], R["kb_closed"], R["orb_held"] = f"{gain:.2f}", f"{100 * closed:.0f}", f"{orb_held:.2f}"
if SMOKE:
    print(f"(smoke, not checked) B1 gain {gain:.2f} points, B2 gap closed {closed:.2f}, E1 EuRoC {ateE['eu_w0']:.3f} "
          f"-> {ateE['eu_ba']:.3f} m")
else:
    R.check("B1 local BA lowers held-out t_err by 0.2 points or more", gain >= 0.2,
            f"{pct(hw0):.2f} % -> {pct(hba):.2f} % ({len(hba)} segments), gain {gain:.2f}")
    R.check("B2 local BA closes a third of the gap to ORB-SLAM3", closed >= 1 / 3,
            f"gap {pct(hw0) - orb_held:.2f} points, closed {100 * closed:.0f} %")
    R.check("E1 EuRoC: local BA lowers the ATE", ateE["eu_ba"] < ateE["eu_w0"],
            f"{ateE['eu_w0']:.3f} m -> {ateE['eu_ba']:.3f} m")

# ---------------------------------------------------------------- one real window: S1 on real data, K5, figures
kfT, Xs, ob = RES["kitti_ba"]["st"]["snap"]
pw, sw, cams, pts, held, idx = ba.local_problem(kfT, Xs, ob, K, B_M, window=WIN)
R["snap_cams"], R["snap_held"], R["snap_pts"], R["snap_obs"] = len(cams), len(held), len(pts), len(idx)
hub = opt.huber(2.0)
U, V, W, gc, gp = damped(pw, sw, 1e-3, hub)
free = ba.free_mask(len(cams), 6, held)
dc, dp = ba.schur_solve(U, V, W, pw.ci, pw.pj, gc, gp, free)
x = full_step(U, V, W, pw.ci, pw.pj, gc, gp, free)
s1_real = np.abs(np.r_[dc, dp] - x).max() / np.abs(x).max()
R.check("S1 Schur step equals the full solve", max(s1_syn, s1_real) <= 1e-9,
        f"synthetic {s1_syn:.1e}, KITTI window {s1_real:.1e}")
R["s1_syn"], R["s1_real"] = f"{s1_syn:.0e}", f"{s1_real:.0e}"
Hs = ba.full_hessian(U, V, W, pw.ci, pw.pj).tocsc()
fr = np.r_[free, np.ones(3 * len(pts), bool)]
R["snap_ms_schur"] = f"{1000 * best_time(lambda: ba.schur_solve(U, V, W, pw.ci, pw.pj, gc, gp, free), 3):.0f}"
R["snap_ms_sparse"] = f"{1000 * best_time(lambda: opt._solve(Hs[fr][:, fr], -np.r_[gc.ravel(), gp.ravel()][fr]), 3):.0f}"
R["snap_dim"] = int(fr.sum())

# K5: the window's own observations, the oldest keyframe held or nothing held
pf, sf, camsf, ptsf, _, _ = ba.local_problem(kfT, Xs, ob, K, B_M, window=WIN, fix_gauge=False)
sH, hH = ba.solve(pf, sf, hub, fixed=[0], max_iter=100)
sN, hN = ba.solve(pf, sf, hub, max_iter=100)
_, hG = ba.solve(pf, sf, hub, method="gn", max_iter=5)
_, Rk, tk = ev.umeyama(sN.X, sH.X)
k5fit = np.sqrt(((sN.X @ Rk.T + tk - sH.X) ** 2).sum(1).mean())
k5c = abs(hN["cost"][-1] / hH["cost"][-1] - 1)
cN = np.array([pose.inv_T(T)[:3, 3] for T in sN.T]); cH = np.array([pose.inv_T(T)[:3, 3] for T in sH.T])
k5d = np.linalg.norm(cN - cH, axis=1)
R.check("K5 a KITTI window with nothing held", k5c <= 1e-6 and k5fit <= 1e-3 and hG["singular"],
        f"cost {k5c:.0e}, map after SE(3) fit {1000 * k5fit:.2f} mm RMS, camera centres moved {1000 * k5d.mean():.1f} mm "
        f"(max {1000 * k5d.max():.1f}); Gauss-Newton singular: {hG['singular']}")
R["k5_drift_mm"], R["k5_fit_mm"], R["k5_cost"] = f"{1000 * k5d.mean():.1f}", f"{1000 * k5fit:.2f}", f"{k5c:.0e}"
# after K5 failed in the smoke run: a point with one monocular observation in the window (2 rows) has a free depth
rows_pt = np.bincount(pf.pj, weights=np.where(np.isnan(pf.z[:, 2]), 2, 3), minlength=len(sN.X))
weak = rows_pt < 3
_, Rk, tk = ev.umeyama(sN.X[~weak], sH.X[~weak])
k5bfit = np.sqrt(((sN.X[~weak] @ Rk.T + tk - sH.X[~weak]) ** 2).sum(1).mean())
R.check("K5b (post hoc) the same, without the points seen in fewer than 3 rows", k5bfit <= 1e-3,
        f"{weak.sum()} of {len(weak)} points have fewer than 3 rows; without them {1000 * k5bfit:.1e} mm RMS")
R["k5_weak"], R["k5_pts"], R["k5b_fit_mm"] = int(weak.sum()), len(weak), f"{1000 * k5bfit:.0e}"
R["k5_iters_free"], R["k5_iters_held"] = len(hN["cost"]) - 1, len(hH["cost"]) - 1

# K5r (registered after the decision of 2026-12-20): K5 on the held-out window, points of 3 rows or more and
# camera centres, against a tenth of the smallest standard deviation any of those points can have (docstring)
kfT, Xs, ob = RES["kitti_k5r"]["st"]["snap"]
pf, sf, _, _, _, _ = ba.local_problem(kfT, Xs, ob, K, B_M, window=WIN, fix_gauge=False)
sH, hH = ba.solve(pf, sf, hub, fixed=[0], max_iter=100)
sN, hN = ba.solve(pf, sf, hub, max_iter=100)
_, hG = ba.solve(pf, sf, hub, method="gn", max_iter=5)
rows_pt = np.bincount(pf.pj, weights=np.where(np.isnan(pf.z[:, 2]), 2, 3), minlength=len(sH.X))
ok = rows_pt >= 3
zc = np.einsum("nij,nj->ni", sH.T[pf.ci, :3, :3], sH.X[pf.pj])[:, 2] + sH.T[pf.ci, 2, 3]
zmin = np.full(len(sH.X), np.inf); np.minimum.at(zmin, pf.pj, zc * pf.s)
nobs = np.bincount(pf.pj, minlength=len(sH.X))
k5r_bound = 0.1 * (zmin[ok] / (F_PX * np.sqrt(nobs[ok]))).min()
_, Rk, tk = ev.umeyama(sN.X[ok], sH.X[ok])
k5r_pts = np.sqrt(((sN.X[ok] @ Rk.T + tk - sH.X[ok]) ** 2).sum(1).mean())
cN = np.array([pose.inv_T(T)[:3, 3] for T in sN.T]) @ Rk.T + tk
cH = np.array([pose.inv_T(T)[:3, 3] for T in sH.T])
k5r_cam = np.linalg.norm(cN - cH, axis=1).max()
k5r_c = abs(hN["cost"][-1] / hH["cost"][-1] - 1)
R.check("K5r (registered after the decision of 2026-12-20) a held-out KITTI window with nothing held",
        k5r_c <= 1e-6 and max(k5r_pts, k5r_cam) <= k5r_bound,
        f"frames {K5R_FRAMES[0]} to {K5R_FRAMES[1] - 1}, keyframe {K5R_SNAP}: cost {k5r_c:.0e}; {ok.sum()} of {len(ok)} "
        f"points with 3 rows or more, RMS {1000 * k5r_pts:.1e} mm, camera centres {1000 * k5r_cam:.1e} mm, bound "
        f"{1000 * k5r_bound:.2f} mm; Gauss-Newton failed to factorise: {hG['singular']} (reported)")
R["k5r_pts_mm"], R["k5r_cam_mm"], R["k5r_bound_mm"] = f"{1000 * k5r_pts:.0e}", f"{1000 * k5r_cam:.0e}", f"{1000 * k5r_bound:.2f}"
R["k5r_cost"], R["k5r_weak"], R["k5r_n"], R["k5r_gn"] = f"{k5r_c:.0e}", int((~ok).sum()), len(ok), hG["singular"]

# W1
warn = sorted({w_ for r_ in RES.values() for w_ in r_["warnings"]} |
              {f"{x.category.__name__}: {x.message}" for x in WARN})
R.check("W1 no warnings", not warn, f"{len(warn)} distinct: {warn[:3]}")

# ================================================================ figures
# arrow pattern of H and the reduced camera matrix on the real window; the points are ordered by the first keyframe
# that sees them, and every 10th point is drawn so that the camera rows stay visible
Hp = ba.full_hessian(*ba.normal_blocks(pw, sw)[:3], pw.ci, pw.pj).tocsr()
nc6 = 6 * len(cams)
first = np.full(len(pts), len(cams)); np.minimum.at(first, pw.pj, pw.ci)
keep_p = np.argsort(first, kind="stable")[::10]
order = np.r_[np.arange(nc6), nc6 + (3 * keep_p[:, None] + np.arange(3)).ravel()]
f = plt.figure(figsize=(9, 4.4))
a0 = f.add_axes([0.05, 0.1, 0.42, 0.8]); a1 = f.add_axes([0.58, 0.1, 0.33, 0.8]); cb = f.add_axes([0.93, 0.2, 0.015, 0.6])
a0.spy(Hp[order][:, order], markersize=0.3, color=C[0], rasterized=True)
a0.axhline(nc6 - 0.5, color=REF, lw=0.6); a0.axvline(nc6 - 0.5, color=REF, lw=0.6)
a0.text(1000, 190, "camera-point blocks W", color=REF, ha="center"); a0.text(860, 800, "point blocks V", color=REF)
a0.annotate("camera\nblocks U", (nc6 / 2, nc6 / 2), xytext=(370, 300), color=REF, arrowprops=dict(arrowstyle="-", color=REF, lw=0.9))
a0.xaxis.tick_bottom(); a0.set(xlabel="unknown"); a0.set_title(f"H: {len(cams)} keyframes, every 10th of {len(pts)} points", loc="left")
a0.grid(False)
Sw, *_ = ba.reduced_camera_matrix(*ba.normal_blocks(pw, sw)[:3], pw.ci, pw.pj)
blk = np.abs(Sw).reshape(len(cams), 6, len(cams), 6).max((1, 3))
im = a1.imshow(np.log10(np.where(blk > 0, blk, np.nan)), cmap="Blues")
a1.axhline(len(held) - 0.5, color=REF, lw=0.9); a1.axvline(len(held) - 0.5, color=REF, lw=0.9)
a1.set_xticks(range(0, len(cams), 3)); a1.set_yticks(range(0, len(cams), 3))
a1.set_title(f"S: {nc6} rows, one cell per pair of keyframes", loc="left")
a1.set(xlabel=f"keyframe (the first {len(held)} are held)", ylabel="keyframe"); a1.grid(False)
f.colorbar(im, cax=cb, label="largest entry, log10", ticks=range(5, 11))
R.fig(f, "arrow")

f, ax = plt.subplots(figsize=(5.2, 3.6))
for j, (lab, ls) in enumerate((("Schur complement", "-"), ("sparse full (SuperLU)", "--"), ("dense full (Cholesky)", ":"))):
    ax.loglog(tim[:, 0], 1000 * tim[:, j + 1], ls=ls, marker="o", ms=3, color=C[j], label=f"{lab}, slope {slope[j]:.2f}")
ax.set(xlabel="points (10 stereo cameras)", ylabel="one solve (ms)")
ax.legend(fontsize=8)
R.fig(f, "schur-timing")

f, ax = plt.subplots(figsize=(5.6, 3.7))
for j, (k_, ls, mk, dy) in enumerate(zip(kernels, ("-", "--", ":"), "os^", (1.18, 1.3, 0.72))):
    ax.semilogy(100 * np.array(fracs), 1000 * np.array(rob[k_]), ls=ls, marker=mk, ms=5, color=C[j])
    ax.text(29, 1000 * rob[k_][4] * dy, "least squares" if k_ == "L2" else k_, color=REF, ha="right" if j < 2 else "left", va="center")
ax.set(xlabel="outliers (%)", ylabel="point RMS error (mm)")
ax.set_yticks([25, 50, 100, 200, 400, 800], ["25", "50", "100", "200", "400", "800"]); ax.minorticks_off(); ax.set_ylim(22, 1000)
R.fig(f, "robust")

f, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"wspace": 0.42})
for j, (k_, ls, mk, lab) in enumerate((("mono", "-", "o", "monocular"), ("stereo", "--", "s", "stereo"),
                                       ("BAL", ":", "^", "BAL"))):
    ax[0].semilogy(np.arange(1, 15), np.maximum(np.abs(eigs[k_]), 1e-20), ls=ls, marker=mk, ms=4.5, color=C[j], label=f"{lab}: {k1[j][1]}")
ax[0].axhline(1e-10, color=REF, lw=0.9)
ax[0].text(0.7, 2e-10, "threshold", color=REF, va="bottom")
ax[0].set(xlabel="eigenvalue, smallest first", ylabel="eigenvalue / largest")
ax[0].set_xticks(range(1, 15, 2)); ax[0].set_yticks([1e-19, 1e-16, 1e-13, 1e-10, 1e-7, 1e-4]); ax[0].minorticks_off()
ax[0].legend(title="below the line", loc="lower right", alignment="left")
for j, (k_, mk, ls) in enumerate((("marquardt", "o", "-"), ("levenberg", "s", "--"))):
    gi = k3[k_]["gid"]
    ax[1].loglog(gi[:, 1], gi[:, 0], marker=mk, ls=ls, ms=4.5, color=C[j], label=k_.capitalize())
ax[1].axhline(1e-8, color=REF, lw=0.9)
ax[1].text(3, 2e-8, "limit of K2", color=REF, ha="left", va="bottom")
ax[1].invert_xaxis()
ax[1].set(xlabel=r"step length $|\delta|$", ylabel=r"$|G^\top D\,\delta|\;/\;(|G|\,|D\,\delta|)$")
ax[1].legend(loc="lower right")
R.fig(f, "gauge")

f, ax = plt.subplots(1, 2, figsize=(9.5, 4))
A0, Ab = ev.align(TG, T0_, "se3")[0], ev.align(TG, Tb_, "se3")[0]
ax[0].plot(TG[:, 0, 3], TG[:, 2, 3], color=REF, lw=2, label="ground truth")
ax[0].plot(A0[:, 0, 3], A0[:, 2, 3], color=C[0], ls="--", label=f"no BA ({R.values['kb_w0_terr']} %)")
ax[0].plot(Ab[:, 0, 3], Ab[:, 2, 3], color=C[1], label=f"local BA ({R.values['kb_ba_terr']} %)")
ax[0].set(aspect="equal", adjustable="datalim", xlabel="x (m)", ylabel="z (m)")
ax[0].legend(fontsize=8)
Ls = np.unique(rw0[:, 1])
for j, (lab, rows, ls) in enumerate((("no BA", hw0, "--"), ("local BA", hba, "-"))):
    ax[1].plot(Ls, [100 * rows[rows[:, 1] == L, 2].mean() if (rows[:, 1] == L).any() else np.nan for L in Ls],
               ls=ls, marker="o", ms=3, color=C[j], label=lab)
ax[1].axhline(orb_held, color=C[2], ls=":", label=f"ORB-SLAM3, no loops (chapter 10, mean {orb_held:.2f} %)")
ax[1].set(xlabel="segment length (m)", ylabel=f"t_err (%), segments from frame {HELD}")
ax[1].set_ylim(bottom=0.5 * min(orb_held, np.nanmin(100 * hba[:, 2])) if len(hba) else None)
ax[1].legend(fontsize=8, loc="lower right")
R.fig(f, "kitti")

f, ax = plt.subplots(figsize=(5.2, 3.6))
Fstar = min(fm, fg, Gf["hist"]["cost"][-1])
for j, (h_, lab, ls) in enumerate(((Gm, "slamfoundry.ba, gauge held", "-"), (Gg, "GTSAM LM, diagonal damping", "--"),
                                   (Gf, "slamfoundry.ba, nothing held", ":"))):
    ax.semilogy(np.maximum(np.array(h_["hist"]["cost"]) / Fstar - 1, 1e-16), color=C[j], ls=ls, label=lab)
ax.set(xlabel="iteration", ylabel="cost above the minimum, relative")
ax.set_title(f"{R.values['bal_cams']} cameras, {R.values['bal_pts']} points", loc="left")
ax.legend(loc="upper right", bbox_to_anchor=(1.03, 1.0))
R.fig(f, "bal")

# OJS: the local problem's block pattern for windows 1 to 30 keyframes, from the same snapshot
win_data = []
for w_ in range(1, 31):
    pw_, _, cams_, pts_, held_, idx_ = ba.local_problem(kfT, Xs, ob, K, B_M, window=w_)
    nbin = 40
    first = np.full(len(pts_), len(cams_))
    np.minimum.at(first, pw_.pj, pw_.ci)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(pts_), int); rank[order] = np.arange(len(pts_))
    bins = rank * nbin // max(len(pts_), 1)
    inc = np.zeros((len(cams_), nbin), int)
    np.add.at(inc, (pw_.ci, bins[pw_.pj]), 1)
    A = sp.csr_matrix((np.ones(len(pw_.ci)), (pw_.ci, pw_.pj)), shape=(len(cams_), len(pts_)))
    A.data[:] = 1
    co = (A @ A.T).toarray().astype(int)
    win_data.append({"window": w_, "cams": len(cams_), "held": [int(h) for h in held_], "points": len(pts_),
                     "obs": len(idx_), "dim_full": 6 * len(cams_) + 3 * len(pts_), "dim_S": 6 * len(cams_),
                     "inc": inc.tolist(), "co": co.tolist()})
R.data("window", win_data)
R["ojs_max_cams"] = max(d["cams"] for d in win_data)

R.write()
