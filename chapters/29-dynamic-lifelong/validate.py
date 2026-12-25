"""Chapter 29 lab: moving people in the TUM RGB-D fr3 sequences, the static-scene method's failure, rejection by
motion consistency and by person masks, and change detection between two sessions.

Pre-registration, written 2026-12-19 before the first run of this script.
Seen before this was written (development probes in a scratch folder, no scoring against ground truth):
  - the reader on the four sequences (frame counts, ground-truth spans); 60 frames of walking_xyz through the static
    rgbd_vo (28 ms a frame, no lost frames); DeepLabV3 person masks on 8 frames of walking_xyz (0 to 29 % of the image)
  - tests/test_dynamic.py, all on synthetic data; the ORB-SLAM3 smoke run (300 frames, exit 0, 300 rows, not scored)

Data: fr3 sitting_static (the control: two people sit and talk, the camera is almost still), walking_static,
walking_xyz, walking_halfsphere (two people walk through the view). Every associated frame is used (smoke: the first
200 of each). Methods: 'static' (no rejection), 'mc' (motion consistency, alpha = 0.01, a map point leaves after 2
flags), 'mask' (DeepLab person mask dilated by 5 px). Each (sequence, method) runs with RANSAC seeds 0, 1, 2. ATE is
the RMSE after SE(3) alignment (slamfoundry.eval, frames paired to the ground truth within 0.02 s); RPE over 30 frames.
Label for precision and recall: a tested keypoint is 'person' inside the DeepLab mask eroded by 5 px, 'background'
outside the mask dilated by 5 px; keypoints in the 10 px band are not scored.

Answerability (computed after all runs, before any two medians are compared): per sequence the floor is
max(5 mm, 2 x the larger seed range (max - min ATE over the 3 seeds) of the two methods compared). 5 mm stands for the
motion capture: Sturm et al. measure 1.96 mm standard deviation of a rod length (pdf p. 5). A difference of medians
counts as resolved when it exceeds the floor; otherwise it is reported as unresolved, whatever its sign.

Checks:
  D1  the reader's rgb/depth pairs equal TUM's associate.py (Python 3 port) pairs, every sequence, max_dt 0.02 s
  D2  depth, intrinsics and ground-truth convention together: for 10 frame pairs 1 s apart per sequence, background
      pixels (every 4th, outside the dilated person masks of both frames, depth below 3 m) back-projected and placed
      with the ground-truth poses; the median distance from the later frame's points to the earlier frame's nearest
      point is at most 0.02 m
  D2b (post hoc, after D2 failed in the first smoke run; ledger.md) the same pairs scored only where both frames saw
      background, as the depth difference at the pixel a point lands on: worst median at most 0.05 m; the identity
      placement is reported as the control
  E1  slamfoundry.eval against TUM's evaluate_ate.py and evaluate_rpe.py (Python 3 ports) on the static seed-0 trajectory
      of every sequence: ATE RMSE within 0.5 mm; RPE translation RMSE over 30 frames (--fixed_delta --delta 30
      --delta_unit f) within 2 %
  O1  ORB-SLAM3 RGB-D (authors' TUM3.yaml), median of 3 runs: ATE above 0.05 m on each walking sequence (ORB-SLAM2
      RGB-D: medians 0.090 to 0.459 m, Bescos et al. 2018 Table II, pdf p. 6) and below 0.03 m on sitting_static; every
      run exits 0 and tracks at least 90 % of the frames
  F1  the static method fails: its median ATE on walking_xyz is at least 0.05 m and at least 3 times its median ATE on
      sitting_static
  F2  the failure follows the people: on walking_static (camera almost still), seed 0, the median 30-frame RPE over
      windows where the person mask covers at least 20 % of the image (mean over the window) is at least twice that
      over windows where it covers less than 5 %; fails as untestable if either group has fewer than 30 windows
  A1  answerable: on walking_xyz the floor is below half the static method's median ATE
  R1  motion consistency helps: its median ATE is lower than the static method's by a resolved difference on at
      least 2 of the 3 walking sequences
  R2  motion consistency costs nothing on the control: on sitting_static its median ATE is not higher than the static
      method's by a resolved difference
  M1  masks help: as R1 for 'mask'
  M2  masks cost nothing on the control: as R2 for 'mask'
  P1  the test is informative: pooled over the three walking sequences (mc, seed 0), the precision of the flags
      against the person label is at least twice the base rate (the share of scored keypoints labelled person), and
      the recall is at least 0.2
  C1  the threshold is calibrated: on sitting_static (mc, seed 0) the share of background-labelled keypoints flagged
      lies between 0.2 alpha and 5 alpha (the chi-square tail is alpha if the noise model holds)
  X1  two sessions share a frame: sitting_static and walking_static, background points placed by ground truth (every
      10th frame); Open3D point-to-plane ICP of the second onto the first from the identity corrects by less than
      0.02 m and 1 deg
  X2  differencing does not invent change: sitting_static's first half against its second half (person pixels left
      out), changed voxels in clusters of at least 10 voxels number at most 1 % of the persistent voxels
  N1  no NaN in any trajectory
  W1  no warnings in any run
Registered after the decision of 2026-12-20 (D2 and F2 retired; written here before their first run):
  D2r replaces D2 with D2b's statistic on held-out pairs. Data: per sequence 10 pairs (k, k + 30) drawn with seed
      20261220 from frames 200 onwards, at least 16 frames from any D2/D2b pair (smoke: from frame 0 without the
      exclusion, which leaves no room in 200 frames; the smoke is not evidence), so none of the
      pairs the D2 and D2b diagnostics looked at. Statistic: median |depth difference| where the earlier frame saw
      background at the pixel a later-frame point lands on, the later frame placed by the ground truth. Bound, per
      pair, derived and computed in code: median over the scored points of (|n| + m) + 5 mm, where n is a draw of the
      difference of two depth readings, N(0, sqrt(2) c z^2) with c = dy.DEPTH_C (Sturm et al. pdf p. 5); m is how far
      each of the two cameras moves while its depth image is away from its ground-truth pose, (|v| + |w| r) dt with
      dt = |depth stamp - colour stamp| + 20 ms (depth after colour, Sturm et al. pdf p. 6) + |ground-truth stamp -
      colour stamp|, v and w the ground truth's speed and angular rate, r the point's range; 5 mm the motion capture
      (as FLOOR_GT). The time offset is in the bound because it is an error of the reference (D2b, ledger.md). Pass:
      every pair within its bound with at least 500 scored points, and both controls behave: the ground-truth pose
      moved 3 bounds along the earlier camera's axis gives a median above the bound (must fail), the earlier frame
      against itself gives a median within it (must pass). Unmodelled: rounding to the landing pixel, surfaces moved
      between the frames (chairs)
  F2r replaces F2's median with the 90th percentile (the error is an episode of about a tenth of the windows; a
      percentile sees it when the episode's share of the high-coverage group exceeds 10 %). Data: walking_static,
      static method, the runs started 1 and 2 frames late, never scored by window. Groups and the factor 2 as F2.
      Pass: in both runs the 90th-percentile ratio is at least 2, with at least 30 windows per group, and the
      known-fail control (coverage shifted by half the run against the error) gives a ratio below 2. The seed-0 run
      F2 diagnosed is reported as the known-pass control, not as evidence. Caveat: the held-out runs are the same
      recording, so they test the statistic and the run's sensitivity, not another episode
Registered 2026-12-23, before its first run:
  R3  removing people improves the motion between two frames. Every pair (k, k + 5) with ground truth of the four sequences: ORB
      matches, depth of frame k, PnP in RANSAC (OpenCV's generator seeded 0 for every call), translation error against
      the motion capture. Arm A keeps all matches, B drops those inside the person mask of frame k grown by 5 px, N drops as
      many at random (seed k). A pair counts when all three arms give a pose. Statistic: mean of B - N, 95 % percentile interval from
      10,000 resamples (seed 29) of blocks of 60 frames. Pass: on walking_static the upper end is below 0, and on
      sitting_static the upper end is below 1 mm. Undecided, whatever the interval: the detectable effect, 2.8 x the measured standard
      error of B - N on walking_static, exceeds 4.6 mm (the headroom: mean error 12.3 mm, 7.7 mm on pairs with under 5 % of
      the matches on people). Otherwise fail. walking_xyz and walking_halfsphere are reported, not tested. Arms A and N had
      been run on these pairs, B never. The smoke run takes all pairs with a second random draw as arm B: A and N must
      give their stored numbers (r3.KNOWN), and the rule must not pass
Added after the full run, labelled post hoc in the output and in ledger.md: A1b, R1b, M1b (the seeds gave identical
runs, so the spread is taken from starting each run 1 and 2 frames later), the F2 upper tail and the share of tracking
inliers on the person label during the error episode, the P1 recall over frame gaps of 1, 3 and 10 with the
ground-truth ego-motion, and the X1 control (ICP between the two halves of sitting_static). They are values, not checks,
except A1b, R1b and M1b.
Smoke run: the same code, data and seeds on the first 200 frames of each sequence, and ORB-SLAM3's single 300-frame
smoke run. Its pass criterion, also written before running: D1, D2, E1, C1, N1 and W1 pass (they do not depend on the
stretch length; E1 compares with TUM's own scripts, D2 with the motion capture), every other check runs to a number.
Run: python chapters/29-dynamic-lifelong/validate.py [--smoke]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import multiprocessing as mp
import subprocess
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
import r3
from slamfoundry import dynamic as dy, maps, vo
from slamfoundry import eval as ev
from slamfoundry.pose import inv_T, rotation_angle

t_start = time.time()
R = Results(__file__)
HERE = Path(__file__).resolve().parent
log = lambda s: print(f"[{time.time() - t_start:6.0f} s] {s}", flush=True)
EXTRA = Path(os.environ["SLAM_EXTRA"])
TOOLS = EXTRA / "tum" / "tools" / "py3"
ORB = EXTRA / "orbslam3_runs" / ("ch29_smoke" if SMOKE else "ch29")
MASKS = EXTRA / "tum" / "masks_ch29"
SCRATCH = EXTRA / "ch29_cache" / ("smoke" if SMOKE else "full")
SCRATCH.mkdir(parents=True, exist_ok=True)
SEQS = ["sitting_static", "walking_static", "walking_xyz", "walking_halfsphere"]
WALK = SEQS[1:]
NAME = {"sitting_static": "sitting static", "walking_static": "walking static", "walking_xyz": "walking xyz",
        "walking_halfsphere": "walking halfsphere"}
METHODS = ["static", "mc", "mask"]
SEEDS = [0, 1, 2]
NF = 200 if SMOKE else None
ALPHA, BAND, FLOOR_GT = 0.01, 5, 0.005
K = dy.K_FR3
EX_STRETCH = (0, 240)                           # exercise.py: walking_xyz frames 0 to 239, mc, seed 0

SEQ = {s: dy.tum_sequence(s) for s in SEQS}
NFR = {s: len(SEQ[s]["t"]) if NF is None else NF for s in SEQS}


def masks(s):
    return dy.person_masks(SEQ[s], MASKS / f"{s}.npz")[:NFR[s]]


# ================================================================ person masks (cached once, outside the pool)
MK = {s: masks(s) for s in SEQS}
COVER = {s: MK[s].reshape(len(MK[s]), -1).mean(1) for s in SEQS}
log("masks ready: " + ", ".join(f"{s} {100 * COVER[s].mean():.1f} %" for s in SEQS))
for s in SEQS:
    R[f"{s}_frames"] = NFR[s]
    R[f"{s}_dur_s"] = f"{SEQ[s]['t'][NFR[s] - 1] - SEQ[s]['t'][0]:.1f}"
    R[f"{s}_cover_pct"] = f"{100 * COVER[s].mean():.0f}"
    R[f"{s}_cover_max_pct"] = f"{100 * COVER[s].max():.0f}"


# ================================================================ D1: the reader against TUM's associate.py
def tum_assoc_pairs(s):
    d = SEQ[s]["dir"]
    out = subprocess.run([sys.executable, "-I", str(TOOLS / "associate.py"), str(d / "rgb.txt"), str(d / "depth.txt")],
                         capture_output=True, text=True, check=True).stdout
    return [(l.split()[1], l.split()[3]) for l in out.splitlines() if l.strip()]


d1 = []
for s in SEQS:
    ours = [(str(a.relative_to(SEQ[s]["dir"])), str(b.relative_to(SEQ[s]["dir"]))) for a, b in zip(SEQ[s]["rgb"], SEQ[s]["depth"])]
    theirs = tum_assoc_pairs(s)
    d1.append((s, len(ours), len(theirs), ours == theirs))
    R[f"{s}_n_rgb"], R[f"{s}_n_depth"], R[f"{s}_n_pairs"] = SEQ[s]["n_rgb"], SEQ[s]["n_depth"], len(ours)
R.check("D1 reader pairs equal TUM associate.py", all(x[3] for x in d1), "; ".join(f"{s}: {a} vs {b}" for s, a, b, _ in d1))


# ================================================================ ground truth per frame
def gt_at(s, idx):
    """Ground-truth T_WC nearest in time to each frame index (within 0.02 s), with the mask of frames that have one."""
    S = SEQ[s]
    i_ref, i_est = ev.associate(S["t_gt"], S["t"][idx], 0.02)
    T = np.full((len(idx), 4, 4), np.nan)
    T[i_est] = S["T_gt"][i_ref]
    return T, np.isfinite(T[:, 0, 0])


# ================================================================ D2: depth + K + ground truth agree with each other
def background_cloud(s, k, step=4, z_max=3.0):
    _, _, dep = dy.tum_frame(SEQ[s], k)
    return dy.depth_cloud(dep, K, step, z_max, keep=~dy.grow(MK[s][k], BAND))


d2r = []
for s in SEQS:
    Tg, ok = gt_at(s, np.arange(NFR[s]))
    meds = []
    for k in np.linspace(0, NFR[s] - 31, 10).astype(int):
        if not (ok[k] and ok[k + 30]):
            continue
        A = background_cloud(s, k) @ Tg[k][:3, :3].T + Tg[k][:3, 3]
        B = background_cloud(s, k + 30) @ Tg[k + 30][:3, :3].T + Tg[k + 30][:3, 3]
        meds.append(np.median(cKDTree(A).query(B)[0]))
    d2r.append((s, max(meds), len(meds)))
    R[f"d2_{s}_mm"] = f"{1000 * max(meds):.1f}"
R.check("D2 depth, K and ground truth agree (1 s apart)", all(m <= 0.02 and n >= 8 for _, m, n in d2r),
        "; ".join(f"{s}: worst median {1000 * m:.1f} mm over {n} pairs" for s, m, n in d2r))


# D2b (post hoc, added after D2 failed in the first smoke run; ledger.md): the same pairs, scored only where both
# frames saw background. Each point of the later frame is moved by the ground-truth relative pose into the earlier
# frame and compared with that frame's depth reading at the pixel it lands on (DynaSLAM's depth difference, without
# its threshold). Placing the clouds with the identity instead of the ground truth is the control.
d2b = []
for s in SEQS:
    Tg, ok = gt_at(s, np.arange(NFR[s]))
    rows = []
    for k in np.linspace(0, NFR[s] - 31, 10).astype(int):
        j = k + 30
        if not (ok[k] and ok[j]):
            continue
        dk = dy.tum_frame(SEQ[s], k)[2]
        okk = (dk > 0.1) & (dk < 3.0) & ~dy.grow(MK[s][k], BAND)
        cb = background_cloud(s, j)
        med = []
        for rel in (inv_T(Tg[k]) @ Tg[j], np.eye(4)):
            X = cb @ rel[:3, :3].T + rel[:3, 3]
            u = np.rint(X[:, :2] / X[:, 2:] * np.diag(K)[:2] + K[:2, 2]).astype(int)
            ins = (X[:, 2] > 0.1) & (u[:, 0] >= 0) & (u[:, 0] < 640) & (u[:, 1] >= 0) & (u[:, 1] < 480)
            u, X = u[ins], X[ins]
            both = okk[u[:, 1], u[:, 0]]
            med.append(np.median(np.abs(X[both, 2] - dk[u[both, 1], u[both, 0]])))
        rows.append(med)
    r = np.array(rows)
    d2b.append((s, r[:, 0].max(), np.median(r[:, 0]), r[:, 1].max()))
    R[f"d2b_{s}_mm"], R[f"d2b_{s}_id_mm"] = f"{1000 * r[:, 0].max():.0f}", f"{1000 * r[:, 1].max():.0f}"
R["d2b_worst_mm"] = f"{1000 * max(x[1] for x in d2b):.0f}"
R.check("D2b (post hoc) depth difference where both frames saw background", all(x[1] <= 0.05 for x in d2b),
        "; ".join(f"{s}: worst median {1000 * a:.0f} mm (identity {1000 * c:.0f} mm)" for s, a, b, c in d2b))


# D2r (registered after the decision of 2026-12-20; docstring): D2b's z-buffer depth difference on held-out
# pairs, each judged against a bound derived for that pair from the depth noise, the depth-colour time offset and the
# motion capture
def gt_rate(s, t):
    """Speed (m/s) and angular rate (rad/s) of the ground truth at time t, central difference over +-5 samples."""
    S = SEQ[s]
    i = int(np.clip(np.searchsorted(S["t_gt"], t), 5, len(S["t_gt"]) - 6))
    A, B = S["T_gt"][i - 5], S["T_gt"][i + 5]
    dt = S["t_gt"][i + 5] - S["t_gt"][i - 5]
    return np.linalg.norm(B[:3, 3] - A[:3, 3]) / dt, rotation_angle(A[:3, :3].T @ B[:3, :3]) / dt


def zbuf(s, k, j, rel, okk, dk, cb):
    """Points of frame j moved by rel into frame k; |depth difference| where frame k saw background, and their range."""
    X = cb @ rel[:3, :3].T + rel[:3, 3]
    u = np.rint(X[:, :2] / X[:, 2:] * np.diag(K)[:2] + K[:2, 2]).astype(int)
    ins = (X[:, 2] > 0.1) & (u[:, 0] >= 0) & (u[:, 0] < 640) & (u[:, 1] >= 0) & (u[:, 1] < 480)
    u, X = u[ins], X[ins]
    both = okk[u[:, 1], u[:, 0]]
    return np.abs(X[both, 2] - dk[u[both, 1], u[both, 0]]), np.linalg.norm(X[both], axis=1), X[both, 2]


D2R_DELAY = 0.020                               # depth after colour, Sturm et al. pdf p. 6
rng_d2r = np.random.default_rng(20261220)
d2r_rows = []
for s in SEQS:
    Tg, ok = gt_at(s, np.arange(NFR[s]))
    S = SEQ[s]
    old = np.linspace(0, NFR[s] - 31, 10).astype(int)                     # D2 and D2b's pairs, excluded
    lo_k = 0 if SMOKE else 200                                            # frames 0 to 199: the smoke diagnostics
    cand = np.array([k for k in range(lo_k, NFR[s] - 30) if (SMOKE or np.abs(old - k).min() > 15) and ok[k] and ok[k + 30]])
    for k in np.sort(rng_d2r.choice(cand, 10, replace=False)):
        j = k + 30
        dk = dy.tum_frame(S, k)[2]
        okk = (dk > 0.1) & (dk < 3.0) & ~dy.grow(MK[s][k], BAND)
        cb = background_cloud(s, j)
        rel = inv_T(Tg[k]) @ Tg[j]
        dz, rng_pts, z = zbuf(s, k, j, rel, okk, dk, cb)
        # bound: noise of two readings (sigma = c z^2 each, sampled), plus the motion of each frame's camera over the
        # time its depth image is away from its ground-truth pose (depth stamp offset + 20 ms + ground-truth match),
        # at each point's range, plus the motion capture's 5 mm
        mo = 0.0
        for f in (k, j):
            v, w = gt_rate(s, S["t"][f])
            i_gt = np.argmin(np.abs(S["t_gt"] - S["t"][f]))
            dt = abs(S["t_depth"][f] - S["t"][f]) + D2R_DELAY + abs(S["t_gt"][i_gt] - S["t"][f])
            mo = mo + v * dt + w * dt * rng_pts
        noise = np.abs(rng_d2r.normal(0, np.sqrt(2) * dy.DEPTH_C * z ** 2))
        bound = np.median(noise + mo) + FLOOR_GT
        med = np.median(dz)
        # known-fail control: the ground-truth pose moved 3 bounds along the earlier camera's optical axis
        relf = rel.copy(); relf[2, 3] += 3 * bound
        medf = np.median(zbuf(s, k, j, relf, okk, dk, cb)[0])
        # known-pass control: the earlier frame against its own background with the identity (median 0)
        med0 = np.median(zbuf(s, k, k, np.eye(4), okk, dk, background_cloud(s, k))[0])
        d2r_rows.append((s, int(k), med, bound, len(dz), medf, med0))
d2r_bad = [(s, k) for s, k, m, b, n, _, _ in d2r_rows if not (m <= b and n >= 500)]
d2r_ctl = all(mf > b for _, _, _, b, _, mf, _ in d2r_rows) and all(m0 <= b for _, _, _, b, _, _, m0 in d2r_rows)
V = {"d2r_n_pairs": len(d2r_rows), "d2r_worst_ratio": f"{max(m / b for _, _, m, b, *_ in d2r_rows):.2f}",
     "d2r_med_max_mm": f"{1000 * max(r[2] for r in d2r_rows):.0f}", "d2r_bound_min_mm": f"{1000 * min(r[3] for r in d2r_rows):.0f}",
     "d2r_bound_max_mm": f"{1000 * max(r[3] for r in d2r_rows):.0f}", "d2r_n_bad": len(d2r_bad),
     "d2r_controls": "behave" if d2r_ctl else "misbehave"}
for k_, v_ in V.items():
    R[k_] = v_
R.check("D2r (registered after the decision of 2026-12-20) z-buffer depth difference on held-out pairs within "
        "the derived bound", not d2r_bad and d2r_ctl,
        f"{len(d2r_rows)} pairs; median |dz| up to {V['d2r_med_max_mm']} mm against per-pair bounds "
        f"{V['d2r_bound_min_mm']} to {V['d2r_bound_max_mm']} mm, worst ratio {V['d2r_worst_ratio']}; failing "
        f"{d2r_bad}; controls {V['d2r_controls']} (shifted pose above, self-pair below every bound)")


# ================================================================ the runs
def frames(s, method, n0=0, n1=None):
    n1 = NFR[s] if n1 is None else n1
    for k in range(n0, n1):
        g, _, d = dy.tum_frame(SEQ[s], k)
        yield g, d, (dy.grow(MK[s][k], BAND) if method == "mask" else None)


def run(job):
    s, method, seed, n0, n1 = job
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t0 = time.time()
        T, st = dy.rgbd_vo(frames(s, method, n0, n1), K, reject=None if method == "static" else method, alpha=ALPHA,
                           seed=seed)
    st["wall_s"] = time.time() - t0
    st["warnings"] = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    return job, T, st


STARTS = [1, 2]                                 # A1b (post hoc): the same run started one and two frames later
JOBS = [(s, m, k, 0, None) for s in SEQS for m in METHODS for k in SEEDS] + [("walking_xyz", "mc", 0, *EX_STRETCH)] \
    + [(s, m, 0, n0, None) for s in SEQS for m in METHODS for n0 in STARTS]


def key(j):
    return j[:3] if j[3:] == (0, None) else ("ex",) if j[4] is not None else (j[0], j[1], "start", j[3])


with mp.get_context("fork").Pool(6) as pool:
    OUT = {key(j): (T, st) for j, T, st in pool.imap_unordered(run, JOBS)}
log(f"{len(JOBS)} runs done")


def score(s, T, n0=0):
    S = SEQ[s]
    t = S["t"][n0:n0 + len(T)]
    i_ref, i_est = ev.associate(S["t_gt"], t, 0.02)
    G, E = S["T_gt"][i_ref], T[i_est]
    Ea, _ = ev.align(G, E, "se3")
    e, rmse = ev.ate(G, Ea)
    rt, _ = ev.rpe(G, E, 30)
    return {"ate": rmse, "e": e, "i_est": i_est, "rpe30": float(np.sqrt((rt ** 2).mean())), "rpe_t": rt,
            "aligned": Ea, "G": G}


SC = {k: score(k[0], T, k[3] if len(k) == 4 else 0) for k, (T, st) in OUT.items() if k != ("ex",)}
ATE = {(s, m): np.array([SC[s, m, k]["ate"] for k in SEEDS]) for s in SEQS for m in METHODS}
for s in SEQS:
    for m in METHODS:
        a = ATE[s, m]
        R[f"ate_{m}_{s}_cm"] = f"{100 * np.median(a):.1f}"
        R[f"ate_{m}_{s}_range_cm"] = f"{100 * (a.max() - a.min()):.1f}"
        R[f"rpe_{m}_{s}_cm"] = f"{100 * np.median([SC[s, m, k]['rpe30'] for k in SEEDS]):.1f}"
        R[f"lost_{m}_{s}"] = int(OUT[s, m, 0][1]["lost"].sum())
    log(f"{s}: " + ", ".join(f"{m} {100 * np.median(ATE[s, m]):.1f} cm" for m in METHODS))
R["runtime_per_frame_ms"] = f"{1000 * np.median([OUT[k][1]['wall_s'] / NFR[k[0]] for k in OUT if len(k) == 3 and k[1] == 'static']):.0f}"


# ================================================================ E1: slamfoundry.eval against TUM's scripts
def write_tum(path, t, T):
    from slamfoundry.pose import R_to_quat
    rows = []
    for ti, Ti in zip(t, T):
        w, x, y, z = R_to_quat(Ti[:3, :3])
        rows.append(f"{ti:.6f} {Ti[0, 3]:.9f} {Ti[1, 3]:.9f} {Ti[2, 3]:.9f} {x:.9f} {y:.9f} {z:.9f} {w:.9f}")
    Path(path).write_text("\n".join(rows) + "\n")


def tum_tool(script, *args):
    out = subprocess.run([sys.executable, "-E", "-s", str(TOOLS / script), *map(str, args)], capture_output=True, text=True,
                         check=True, cwd=TOOLS).stdout
    return {l.split()[0]: float(l.split()[1]) for l in out.splitlines() if len(l.split()) >= 2 and "." in l.split()[0]}


e1 = []
for s in SEQS:
    T = OUT[s, "static", 0][0]
    f = SCRATCH / f"static_{s}.txt"
    write_tum(f, SEQ[s]["t"][:len(T)], T)
    gt = SEQ[s]["dir"] / "groundtruth.txt"
    a = tum_tool("evaluate_ate.py", gt, f, "--verbose")["absolute_translational_error.rmse"]
    r = tum_tool("evaluate_rpe.py", gt, f, "--fixed_delta", "--delta", 30, "--delta_unit", "f", "--verbose")["translational_error.rmse"]
    e1.append((s, SC[s, "static", 0]["ate"], a, SC[s, "static", 0]["rpe30"], r))
R["e1_ate_diff_max_mm"] = f"{1000 * max(abs(x[1] - x[2]) for x in e1):.3f}"
R["e1_rpe_diff_max_pct"] = f"{100 * max(abs(x[3] - x[4]) / x[4] for x in e1):.2f}"
R.check("E1 slamfoundry.eval equals TUM evaluate_ate/evaluate_rpe",
        all(abs(x[1] - x[2]) <= 5e-4 and abs(x[3] - x[4]) <= 0.02 * x[4] for x in e1),
        "; ".join(f"{s}: ATE {1000 * a:.2f}/{1000 * b:.2f} mm, RPE {1000 * c:.2f}/{1000 * d:.2f} mm" for s, a, b, c, d in e1))


# ================================================================ O1: ORB-SLAM3 RGB-D, the reference static-scene system
def read_tum_traj(path):
    t, rows = dy.tum_list(path)
    return t, dy.tum_poses(rows)


o1, ORB_ATE = [], {}
for s in (["walking_xyz"] if SMOKE else SEQS):
    vals = []
    for d in sorted((ORB / s).glob("run_*")):
        meta = json.loads((d / "meta.json").read_text())
        t, T = read_tum_traj(d / "CameraTrajectory.txt")
        S = SEQ[s]
        i_ref, i_est = ev.associate(S["t_gt"], t, 0.02)
        Ea, _ = ev.align(S["T_gt"][i_ref], T[i_est], "se3")
        n_expect = SMOKE and 300 or len(S["t"])
        vals.append((meta["exit"], len(t) / n_expect, ev.ate(S["T_gt"][i_ref], Ea)[1]))
    ORB_ATE[s] = np.array([v[2] for v in vals])
    R[f"orb_ate_{s}_cm"] = f"{100 * np.median(ORB_ATE[s]):.1f}"
    R[f"orb_ate_{s}_range_cm"] = f"{100 * np.ptp(ORB_ATE[s]):.1f}"
    o1.append((s, vals))
ok_runs = all(v[0] == 0 and v[1] >= 0.9 for _, vals in o1 for v in vals) and all(len(v) == (1 if SMOKE else 3) for _, v in o1)
ok_o1 = ok_runs and all(np.median(ORB_ATE[s]) > 0.05 for s in WALK if s in ORB_ATE) and \
    ("sitting_static" not in ORB_ATE or np.median(ORB_ATE["sitting_static"]) < 0.03)
R.check("O1 ORB-SLAM3 RGB-D fails on walking, not on sitting", ok_o1,
        "; ".join(f"{s}: " + ", ".join(f"{100 * v[2]:.1f} cm ({100 * v[1]:.0f} % tracked, exit {v[0]})" for v in vals) for s, vals in o1))


# ================================================================ F1, F2: the static method's failure
st_x, st_s = np.median(ATE["walking_xyz", "static"]), np.median(ATE["sitting_static", "static"])
R["f1_ratio"] = f"{st_x / st_s:.0f}"
R.check("F1 static method fails on walking_xyz", st_x >= 0.05 and st_x >= 3 * st_s,
        f"walking_xyz {100 * st_x:.1f} cm, sitting_static {100 * st_s:.1f} cm, ratio {st_x / st_s:.1f}")


def windows(s, m="static", k=0):
    """30-frame RPE windows of one run with the person coverage averaged over each window."""
    c = SC[s, m, k]
    fr = c["i_est"]
    cov = np.array([COVER[s][fr[i]:fr[i + 30] + 1].mean() for i in range(len(fr) - 30)])
    return c["rpe_t"], cov


rt, cov = windows("walking_static")
hi, lo = rt[cov >= 0.20], rt[cov < 0.05]
R["f2_n_hi"], R["f2_n_lo"] = len(hi), len(lo)
if len(hi) >= 30 and len(lo) >= 30:
    R["f2_hi_cm"], R["f2_lo_cm"] = f"{100 * np.median(hi):.2f}", f"{100 * np.median(lo):.2f}"
    R["f2_ratio"] = f"{np.median(hi) / np.median(lo):.1f}"
    R.check("F2 error follows the people (walking_static)", np.median(hi) >= 2 * np.median(lo),
            f"median 30-frame RPE {100 * np.median(hi):.2f} cm over {len(hi)} windows with >= 20 % person, "
            f"{100 * np.median(lo):.2f} cm over {len(lo)} with < 5 %")
else:
    R.check("F2 error follows the people (walking_static)", False, f"untestable: {len(hi)} and {len(lo)} windows")
# F2r (registered after the decision of 2026-12-20; docstring): F2's groups judged by their 90th percentile, on
# the two walking_static static runs started 1 and 2 frames late, which no one had scored by window before
def tail_ratio(rt_, cov_, q=90):
    hi_, lo_ = rt_[cov_ >= 0.20], rt_[cov_ < 0.05]
    if len(hi_) < 30 or len(lo_) < 30:
        return np.nan, len(hi_), len(lo_)
    return np.percentile(hi_, q) / np.percentile(lo_, q), len(hi_), len(lo_)


f2r = []
for n0 in STARTS:
    c = SC["walking_static", "static", "start", n0]
    fr = c["i_est"] + n0
    cov_ = np.array([COVER["walking_static"][fr[i]:fr[i + 30] + 1].mean() for i in range(len(fr) - 30)])
    rq, nh, nl = tail_ratio(c["rpe_t"], cov_)
    rs = tail_ratio(c["rpe_t"], np.roll(cov_, len(cov_) // 2))[0]           # known-fail control: coverage shifted
    f2r.append((n0, rq, nh, nl, rs))
    R[f"f2r_ratio_s{n0}"], R[f"f2r_shift_s{n0}"] = f"{rq:.1f}", f"{rs:.1f}"
f2r_s0 = f"{tail_ratio(rt, cov)[0]:.1f}"                                   # known-pass control: the run F2 diagnosed
R["f2r_ratio_s0"] = f2r_s0
R.check("F2r (registered after the decision of 2026-12-20) upper tail of the error follows the people "
        "(walking_static, start-frame runs)",
        all(np.isfinite(x[1]) and x[1] >= 2 and not x[4] >= 2 for x in f2r),
        "; ".join(f"start {n0}: 90th percentile ratio {rq:.1f} ({nh} and {nl} windows), coverage shifted {rs:.1f}"
                  for n0, rq, nh, nl, rs in f2r) + f"; seed-0 run (seen) {f2r_s0}")
rtx, covx = windows("walking_xyz")
R["f2x_hi_cm"] = f"{100 * np.median(rtx[covx >= 0.20]):.2f}" if (covx >= 0.2).sum() else "n/a"
R["f2x_lo_cm"] = f"{100 * np.median(rtx[covx < 0.05]):.2f}" if (covx < 0.05).sum() else "n/a"
R["f2x_n_lo"] = int((covx < 0.05).sum())
# after F2 failed (ledger.md): the error is an episode, not a level; the upper tail of the same two groups
for q in (50, 90):
    R[f"f2_p{q}_hi_cm"], R[f"f2_p{q}_lo_cm"] = (f"{100 * np.percentile(x, q):.1f}" if len(x) else "n/a" for x in (hi, lo))
t_ws = SEQ["walking_static"]["t"] - SEQ["walking_static"]["t"][0]
R["f2_peak_cm"] = f"{100 * rt.max():.0f}"
R["f2_peak_s"] = f"{t_ws[SC['walking_static', 'static', 0]['i_est'][np.argmax(rt)]]:.1f}"
# share of the tracking inliers on the person label (eroded mask), in the episode (frames whose position error exceeds
# three times the sequence median) and outside it
c_ = SC["walking_static", "static", 0]
st_ = OUT["walking_static", "static", 0][1]
share = np.array([dy.at(dy.grow(MK["walking_static"][k], -BAND), p).mean() if len(p) else np.nan
                  for k, p in enumerate(st_["inl_px"])])
ep = np.zeros(len(share), bool)
ep[c_["i_est"]] = c_["e"] > 3 * np.median(c_["e"])
R["f2_ep_frames"] = int(ep.sum())
R["f2_inl_ep_max_pct"] = f"{100 * np.nanmax(share[ep]):.0f}" if ep.any() else "n/a"
R["f2_inl_rest_p95_pct"] = f"{100 * np.nanpercentile(share[~ep], 95):.0f}"


# ================================================================ A1 and the comparisons
def floor(s, m):
    return max(FLOOR_GT, 2 * max(np.ptp(ATE[s, "static"]), np.ptp(ATE[s, m])))


FL = {(s, m): floor(s, m) for s in SEQS for m in ("mc", "mask")}
for (s, m), f in FL.items():
    R[f"floor_{m}_{s}_cm"] = f"{100 * f:.1f}"
fa = max(FL["walking_xyz", "mc"], FL["walking_xyz", "mask"])
R.check("A1 answerable on walking_xyz", fa < 0.5 * st_x, f"floor {100 * fa:.1f} cm, half the static ATE {50 * st_x:.1f} cm")


def verdict(s, m):
    d = np.median(ATE[s, m]) - np.median(ATE[s, "static"])
    return d, ("lower" if d < -FL[s, m] else "higher" if d > FL[s, m] else "unresolved")


for s in SEQS:
    for m in ("mc", "mask"):
        d, v = verdict(s, m)
        R[f"diff_{m}_{s}_cm"], R[f"verdict_{m}_{s}"] = f"{100 * d:+.1f}", v
for m, a, b in (("mc", "R1", "R2"), ("mask", "M1", "M2")):
    vs = [verdict(s, m) for s in WALK]
    R.check(f"{a} {m} rejection lowers ATE on walking", sum(v == "lower" for _, v in vs) >= 2,
            "; ".join(f"{s}: {100 * d:+.1f} cm ({v}, floor {100 * FL[s, m]:.1f})" for s, (d, v) in zip(WALK, vs)))
    d, v = verdict("sitting_static", m)
    R.check(f"{b} {m} rejection costs nothing on sitting_static", v != "higher",
            f"{100 * d:+.1f} cm ({v}, floor {100 * FL['sitting_static', m]:.1f})")


# A1b, R1b, M1b (post hoc, ledger.md): the seeds above give identical runs (OpenCV's RANSAC finds the same inlier set
# whatever its sample order), so their range is zero and the floor above is the motion capture alone. The spread here
# is that of the same run started 0, 1 or 2 frames later, and the medians compared are over those start-frame runs
ATS = {(s, m): np.array([SC[s, m, 0]["ate"]] + [SC[s, m, "start", n0]["ate"] for n0 in STARTS]) for s in SEQS for m in METHODS}
FLb = {(s, m): max(FLOOR_GT, 2 * max(np.ptp(ATS[s, "static"]), np.ptp(ATS[s, m]))) for s in SEQS for m in ("mc", "mask")}
for s in SEQS:
    for m in METHODS:
        R[f"ats_{m}_{s}_range_cm"] = f"{100 * np.ptp(ATS[s, m]):.1f}"
        R[f"ats_{m}_{s}_max_cm"] = f"{100 * ATS[s, m].max():.1f}"
    for m in ("mc", "mask"):
        R[f"floorb_{m}_{s}_cm"] = f"{100 * FLb[s, m]:.1f}"
fb = max(FLb["walking_xyz", "mc"], FLb["walking_xyz", "mask"])
R.check("A1b (post hoc) answerable on walking_xyz, start-frame spread", fb < 0.5 * st_x,
        f"floor {100 * fb:.1f} cm, half the static ATE {50 * st_x:.1f} cm; ranges " +
        ", ".join(f"{m} {100 * np.ptp(ATS['walking_xyz', m]):.1f}" for m in METHODS))


def verdict_b(s, m):
    d = np.median(ATS[s, m]) - np.median(ATS[s, "static"])
    return d, ("lower" if d < -FLb[s, m] else "higher" if d > FLb[s, m] else "unresolved")


for m, a in (("mc", "R1b"), ("mask", "M1b")):
    vs = [verdict_b(s, m) for s in SEQS]
    for s, (d, v) in zip(SEQS, vs):
        R[f"verdictb_{m}_{s}"] = v
    R.check(f"{a} (post hoc) {m}: lower on 2 of 3 walking, not higher on sitting, start-frame floor",
            sum(v == "lower" for _, v in vs[1:]) >= 2 and vs[0][1] != "higher",
            "; ".join(f"{s}: {100 * d:+.1f} cm ({v}, floor {100 * FLb[s, m]:.1f})" for s, (d, v) in zip(SEQS, vs)))


# ================================================================ P1, C1: precision, recall and calibration of the test
def labelled_tests(s, k=0, oracle=False, epi=False):
    """Pooled tested pairs of the mc run: flagged, person label, background label (band excluded)."""
    T, st = OUT[s, "mc", k]
    Tg, okg = gt_at(s, np.arange(len(T)))
    fl, per, bg = [], [], []
    for i, t in enumerate(st["tests"]):
        if t is None or len(t[0]) == 0:
            continue
        u0, z0, s0, u1, s1, d2, ok = t
        if oracle or epi:
            if not (okg[i] and okg[i - 1]):
                continue
            T10 = inv_T(Tg[i]) @ Tg[i - 1]
            ok = (dy.epipolar_test(u0, s0, u1, s1, T10, K, ALPHA) if epi else dy.mc_test(u0, z0, s0, u1, s1, T10, K, ALPHA))[1]
        fl.append(~ok)
        per.append(dy.at(dy.grow(MK[s][i], -BAND), u1))
        bg.append(~dy.at(dy.grow(MK[s][i], BAND), u1))
    return np.concatenate(fl), np.concatenate(per), np.concatenate(bg)


def pr(seqs, **kw):
    f, p, b = (np.concatenate(x) for x in zip(*[labelled_tests(s, **kw) for s in seqs]))
    sc = p | b
    return {"precision": (f & p).sum() / max((f & sc).sum(), 1), "recall": (f & p).sum() / max(p.sum(), 1),
            "base": p.sum() / sc.sum(), "false_bg": (f & b).sum() / max(b.sum(), 1), "n": int(sc.sum()),
            "n_person": int(p.sum())}


def gap_recall(s, g):
    """After P1 failed (ledger.md): ground-truth ego-motion, ORB matches between frames k and k+g (every 10th k with
    at least 5 % person), recall on the person label, false flags on the background label, and the median
    ego-motion-compensated image motion of the person matches."""
    S, Tg = SEQ[s], gt_at(s, np.arange(NFR[s]))
    fp = fb = n_p = n_b = 0
    rp = []
    for k in range(0, NFR[s] - g, 10):
        if not (Tg[1][k] and Tg[1][k + g]) or COVER[s][k] < 0.05:
            continue
        (g0, _, d0), (g1, _, _) = dy.tum_frame(S, k), dy.tum_frame(S, k + g)
        (p0, D0, o0), (p1, D1, o1) = vo.orb_features(g0, 1000), vo.orb_features(g1, 1000)
        a, b = dy.match_frames(p0, D0, p1, D1, radius=60.0 * g)
        z0 = dy.depth_at(d0, p0[a])
        a, b, z0 = a[np.isfinite(z0)], b[np.isfinite(z0)], z0[np.isfinite(z0)]
        T10 = inv_T(Tg[0][k + g]) @ Tg[0][k]
        _, ok = dy.mc_test(p0[a], z0, 1.2 ** o0[a], p1[b], 1.2 ** o1[b], T10, K, ALPHA)
        r, _ = dy.mc_residual(p0[a], z0, p1[b], T10, K)
        per = dy.at(dy.grow(MK[s][k], -BAND), p0[a]) & dy.at(dy.grow(MK[s][k + g], -BAND), p1[b])
        bg = ~dy.at(dy.grow(MK[s][k], BAND), p0[a]) & ~dy.at(dy.grow(MK[s][k + g], BAND), p1[b])
        fp, n_p, fb, n_b = fp + (~ok & per).sum(), n_p + per.sum(), fb + (~ok & bg).sum(), n_b + bg.sum()
        rp.append(np.linalg.norm(r[per], axis=1))
    rp = np.concatenate(rp) if rp else np.zeros(0)
    return fp / max(n_p, 1), 100 * fb / max(n_b, 1), np.median(rp) if len(rp) else np.nan, int(n_p)


for g in (1, 3, 10):
    rc, fbg, rmed, n_p = gap_recall("walking_xyz", g)
    R[f"gap{g}_recall"], R[f"gap{g}_false_pct"], R[f"gap{g}_r_px"], R[f"gap{g}_n"] = \
        f"{rc:.2f}", f"{fbg:.1f}", f"{rmed:.1f}", n_p
    rc, fbg, rmed, n_p = gap_recall("walking_static", g)
    R[f"gapws{g}_recall"], R[f"gapws{g}_r_px"] = f"{rc:.2f}", f"{rmed:.1f}"


P = pr(WALK)
PO = pr(WALK, oracle=True)
PE = pr(WALK, epi=True)
for tag, x in (("p1", P), ("p1o", PO), ("p1e", PE)):
    for k_ in ("precision", "recall", "base", "false_bg"):
        R[f"{tag}_{k_}"] = f"{x[k_]:.2f}" if k_ != "false_bg" else f"{100 * x[k_]:.1f}"
R["p1_n"], R["p1_n_person"] = P["n"], P["n_person"]
R.check("P1 the motion-consistency flags are informative", P["precision"] >= 2 * P["base"] and P["recall"] >= 0.2,
        f"precision {P['precision']:.2f} (base rate {P['base']:.2f}), recall {P['recall']:.2f}, {P['n']} scored keypoints")
CS = pr(["sitting_static"])
CSO = pr(["sitting_static"], oracle=True)
R["c1_false_pct"], R["c1o_false_pct"] = f"{100 * CS['false_bg']:.1f}", f"{100 * CSO['false_bg']:.1f}"
R["c1_n"] = CS["n"]
R.check("C1 the threshold is calibrated on sitting_static", 0.2 * ALPHA <= CS["false_bg"] <= 5 * ALPHA,
        f"{100 * CS['false_bg']:.2f} % of background keypoints flagged (alpha {100 * ALPHA:.0f} %); with the ground-truth "
        f"ego-motion {100 * CSO['false_bg']:.2f} %")
R["chi2_99"], R["chi2_95"] = f"{dy.chi2_threshold(0.01):.2f}", f"{dy.chi2_threshold(0.05):.2f}"
for s in SEQS:
    st = OUT[s, "mc", 0][1]
    n_t = sum(len(t[0]) for t in st["tests"] if t is not None)
    n_f = sum((~t[6]).sum() for t in st["tests"] if t is not None)
    R[f"rej_{s}_pct"] = f"{100 * n_f / max(n_t, 1):.1f}"
    R[f"removed_{s}"] = int(st["removed"])


# ================================================================ mapping: map points born on people
for s in SEQS:
    for m in METHODS:
        st = OUT[s, m, 0][1]
        on = np.array([dy.at(dy.grow(MK[s][f], -BAND), p[None])[0] for f, p in zip(st["map_frame"], st["map_px"])])
        R[f"map_person_{m}_{s}_pct"] = f"{100 * on.mean():.1f}"
        R[f"map_n_{m}_{s}"] = len(on)


# ================================================================ loop closure: what a revisit's matches land on
def lc_pairs(s, gap=300, step=50):
    rows = []
    for a in range(0, NFR[s] - gap, step):
        b = a + gap
        ga, _, da = dy.tum_frame(SEQ[s], a)
        gb, _, _ = dy.tum_frame(SEQ[s], b)
        pa, Da, _ = vo.orb_features(ga, 1000)
        pb, Db, _ = vo.orb_features(gb, 1000)
        ia, ib = vo.match(Da, Db, None, max_dist=50, ratio=0.8)
        za = dy.depth_at(da, pa[ia])
        ok = np.isfinite(za)
        ia, ib, za = ia[ok], ib[ok], za[ok]
        on = dy.at(dy.grow(MK[s][a], BAND), pa[ia]) | dy.at(dy.grow(MK[s][b], BAND), pb[ib])
        cv2.setRNGSeed(0)
        T, inl = vo.pnp_ransac(vo.backproject(pa[ia], za, K), pb[ib], K, 2.0)
        if T is None:
            continue
        rows.append((len(ia), on.sum(), (inl & on).sum(), (inl & ~on).sum()))
    return np.array(rows)


LC = lc_pairs("walking_static", 300 if not SMOKE else 100, 50 if not SMOKE else 25)
R["lc_pairs"] = len(LC)
R["lc_person_match_pct"] = f"{100 * LC[:, 1].sum() / LC[:, 0].sum():.0f}"
R["lc_person_inl_pct"] = f"{100 * LC[:, 2].sum() / max(LC[:, 1].sum(), 1):.0f}"
R["lc_bg_inl_pct"] = f"{100 * LC[:, 3].sum() / (LC[:, 0].sum() - LC[:, 1].sum()):.0f}"


# ================================================================ X1, X2: two sessions, change detection
VOX, ZMAX = 0.05, 3.0
STEP_F = 30 if SMOKE else 10


def session(s, idx, person=False):
    Tg, ok = gt_at(s, idx)
    clouds, poses = [], []
    for j, k in enumerate(idx):
        if not ok[j]:
            continue
        _, _, dep = dy.tum_frame(SEQ[s], k)
        clouds.append(dy.depth_cloud(dep, K, 6, ZMAX, keep=None if person else ~dy.grow(MK[s][k], BAND)))
        poses.append(Tg[j])
    return clouds, poses


def world(clouds, poses):
    return np.concatenate([c @ T[:3, :3].T + T[:3, 3] for c, T in zip(clouds, poses)])


import open3d as o3d


def icp(A, B):
    pa, pb = (o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x)).voxel_down_sample(0.02) for x in (A, B))
    for p in (pa, pb):
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
    r = o3d.pipelines.registration.registration_icp(pb, pa, 0.05, np.eye(4),
                                                    o3d.pipelines.registration.TransformationEstimationPointToPlane())
    return r.transformation, r.fitness


IA = np.arange(0, NFR["sitting_static"], STEP_F)
IB = np.arange(0, NFR["walking_static"], STEP_F)
CA, PA_ = session("sitting_static", IA)
CB, PB_ = session("walking_static", IB)
Tx, fit = icp(world(CA, PA_), world(CB, PB_))
R["x1_dt_cm"], R["x1_drot_deg"] = f"{100 * np.linalg.norm(Tx[:3, 3]):.1f}", f"{np.degrees(rotation_angle(Tx[:3, :3])):.2f}"
R.check("X1 the two sessions share the motion-capture frame",
        np.linalg.norm(Tx[:3, 3]) < 0.02 and np.degrees(rotation_angle(Tx[:3, :3])) < 1.0,
        f"ICP correction {100 * np.linalg.norm(Tx[:3, 3]):.2f} cm, {np.degrees(rotation_angle(Tx[:3, :3])):.3f} deg, fitness {fit:.2f}")


hA = len(CA) // 2
Th, fit_h = icp(world(CA[:hA], PA_[:hA]), world(CA[hA:], PA_[hA:]))
R["x1h_dt_cm"], R["x1h_drot_deg"] = f"{100 * np.linalg.norm(Th[:3, 3]):.1f}", f"{np.degrees(rotation_angle(Th[:3, :3])):.2f}"


def clusters(keys, min_size=10):
    """Changed voxels in connected clusters (26-neighbourhood) of at least min_size voxels: (kept keys, sizes)."""
    if len(keys) == 0:
        return keys, np.zeros(0, int)
    ijk = maps.unpack(keys)
    lo = ijk.min(0)
    g = np.zeros(ijk.max(0) - lo + 1, bool)
    g[tuple((ijk - lo).T)] = True
    lab, n = ndimage.label(g, np.ones((3, 3, 3)))
    l = lab[tuple((ijk - lo).T)]
    size = np.bincount(l)
    keep = size[l] >= min_size
    return keys[keep], np.sort(size[1:][size[1:] >= min_size])[::-1]


def diff_sessions(ca, pa, cb, pb, l_free=0.0):
    A, B = dy.session_map(ca, pa, VOX), dy.session_map(cb, pb, VOX)
    D = dy.difference(A, B, l_free)
    ch = np.concatenate([D["appeared"], D["disappeared"]])
    kept, sizes = clusters(ch)
    return D, kept, sizes


h = len(CA) // 2
DX, keptX, _ = diff_sessions(CA[:h], PA_[:h], CA[h:], PA_[h:])
R["x2_changed"], R["x2_persistent"] = len(keptX), len(DX["persistent"])
x2_raw = len(DX["appeared"]) + len(DX["disappeared"])
R["x2_raw_changed"] = x2_raw
R["x2_pct"] = f"{100 * len(keptX) / max(len(DX['persistent']), 1):.2f}"
near = cKDTree(maps.centres(DX["persistent"], VOX)).query(maps.centres(keptX, VOX))[0] if len(keptX) else np.zeros(1)
R["x2_near_pct"] = f"{100 * np.mean(near <= 2.01 * VOX):.0f}"        # within two voxels of a persistent surface
R.check("X2 differencing an unchanged scene finds no change", len(keptX) <= 0.01 * len(DX["persistent"]),
        f"{len(keptX)} clustered changed voxels ({x2_raw} before clustering) against "
        f"{len(DX['persistent'])} persistent")
# the second session is moved by the X1 correction before differencing: between the sessions ICP finds an offset that
# halves of one session do not show (ledger.md, X1), and at 2 m a degree moves a surface by most of a 5 cm voxel
PBx = [Tx @ T for T in PB_]
# the demonstration asks for three crossing beams as evidence of absence (X2 failed with one; ledger.md)
L3 = 3 * maps.L_FREE
DX3, keptX3, _ = diff_sessions(CA[:h], PA_[:h], CA[h:], PA_[h:], L3)
R["x2s_changed"], R["x2s_persistent"] = len(keptX3), len(DX3["persistent"])
R["x2s_pct"] = f"{100 * len(keptX3) / max(len(DX3['persistent']), 1):.2f}"
DS, keptS, sizesS = diff_sessions(CA, PA_, CB, PBx, L3)
for k_, v_ in DS.items():
    R[f"chg_{k_}"] = len(v_)
R["chg_clusters"], R["chg_clustered"] = len(sizesS), len(keptS)
R["chg_largest"] = int(sizesS[0]) if len(sizesS) else 0
CAp, PAp = session("sitting_static", IA, person=True)
CBp, PBp = session("walking_static", IB, person=True)
DSp, keptSp, sizesSp = diff_sessions(CAp, PAp, CBp, [Tx @ T for T in PBp], L3)
R["chgp_clusters"], R["chgp_clustered"] = len(sizesSp), len(keptSp)
for k_ in ("appeared", "disappeared"):
    R[f"chgp_{k_}"] = len(DSp[k_])
# map maintenance: the first session's occupied voxels after the second visit
oa = len(DS["persistent"]) + len(DS["disappeared"]) + len(DS["unconfirmed_A"])
R["maint_keep_pct"] = f"{100 * len(DS['persistent']) / oa:.0f}"
R["maint_absent_pct"] = f"{100 * len(DS['disappeared']) / oa:.1f}"
R["maint_unobserved_pct"] = f"{100 * len(DS['unconfirmed_A']) / oa:.0f}"
log("change detection done")


# ================================================================ N1, W1
nan = [k for k, (T, _) in OUT.items() if not np.isfinite(T).all()]
R.check("N1 no NaN in any trajectory", not nan, f"{len(OUT)} runs, NaN in {nan}")
warn = sorted({w_ for _, st in OUT.values() for w_ in st["warnings"]})
R.check("W1 no warnings in any run", not warn, "; ".join(warn) or "none")

# ================================================================ the exercise's stretch
Tex, stx = OUT["ex",]
sx = score("walking_xyz", Tex, EX_STRETCH[0])
n_t = sum(len(t[0]) for t in stx["tests"] if t is not None)
n_f = sum((~t[6]).sum() for t in stx["tests"] if t is not None)
R["ex_frames"], R["ex_rate_pct"], R["ex_ate_cm"] = EX_STRETCH[1] - EX_STRETCH[0], f"{100 * n_f / n_t:.2f}", f"{100 * sx['ate']:.2f}"
R["ex_tested"] = int(n_t)


# ================================================================ the hand example (also in the text)
u0, z0, u1 = np.array([[400.0, 300.0]]), np.array([2.0]), np.array([[393.0, 300.0]])
T10 = np.eye(4); T10[0, 3] = -0.05                                  # the camera moves 5 cm to the right
r, j = dy.mc_residual(u0, z0, u1, T10, K)
d2h, okh = dy.mc_test(u0, z0, np.ones(1), u1, np.ones(1), T10, K)
R["hand_pred_u"], R["hand_r_px"], R["hand_d2"] = f"{u1[0, 0] - r[0, 0]:.2f}", f"{r[0, 0]:.2f}", f"{d2h[0]:.1f}"


# ================================================================ figures
def secs(s, n=None):
    t = SEQ[s]["t"]
    return t[:n if n else NFR[s]] - t[0]


# 1. the failure: error over time against person coverage
f = plt.figure(figsize=(8, 8.2), layout="constrained")
for sub, s in zip(f.subfigures(3, 1), WALK):                  # per sequence: the error, and under it who is in view
    a, a2 = sub.subplots(2, 1, sharex=True, height_ratios=(2.4, 1))
    for m, col, ls, lab in (("static", C[1], "-", "static method"), ("mc", C[0], "--", "motion consistency")):
        c = SC[s, m, 0]
        a.plot(secs(s)[c["i_est"]], 100 * c["e"], color=col, ls=ls, lw=1.3, label=lab)
    a.set_ylabel("position\nerror (cm)"); a.set_ylim(bottom=0); a.set_title(NAME[s], loc="left")
    a2.fill_between(secs(s), 100 * COVER[s], color=C[2], alpha=0.5, lw=0)
    a2.set_ylim(0, 60); a2.set_yticks([0, 30, 60]); a2.set_ylabel("person\n(% of image)")
    if s == WALK[0]:
        a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
a2.set_xlabel("time (s)")
R.fig(f, "dyn-pull")

# 2. ATE per sequence and method, with seeds, the floor and ORB-SLAM3
f, a = plt.subplots(figsize=(8, 3.6))
xs = np.arange(len(SEQS))
mk = {"static": ("o", C[1]), "mc": ("s", C[0]), "mask": ("^", C[2])}
for d_, m in zip((-0.2, 0, 0.2), METHODS):
    for x, s in zip(xs, SEQS):
        a.scatter(np.full(3, x + d_), 100 * ATE[s, m], marker=mk[m][0], color=mk[m][1], s=18,
                  label={"static": "static", "mc": "motion consistency", "mask": "person mask"}[m] if x == 0 else None)
for x, s in zip(xs, SEQS):
    if s in ORB_ATE:
        a.scatter(np.full(len(ORB_ATE[s]), x + 0.38), 100 * ORB_ATE[s], marker="x", color=REF, s=22,
                  label="ORB-SLAM3 RGB-D" if x == (1 if not SMOKE else 2) or (SMOKE and x == 2) else None)
a.set_yscale("log"); a.set_xticks(xs, [NAME[s] for s in SEQS]); a.set_ylabel("ATE RMSE (cm)")
a.legend(fontsize=8, ncol=2)
R.fig(f, "dyn-ate")

# 3. the test statistic for person and background keypoints
fl, pe, bg = (np.concatenate(x) for x in zip(*[labelled_tests(s) for s in WALK]))
d2all = np.concatenate([t[5] for s in WALK for t in OUT[s, "mc", 0][1]["tests"] if t is not None])
f, a = plt.subplots(figsize=(7, 3.4))
bins = np.logspace(-3, 4, 60)
a.hist(d2all[bg], bins, histtype="step", color=C[0], density=True, label="background (label)")
a.hist(d2all[pe], bins, histtype="step", color=C[1], ls="--", density=True, label="person (label)")
xx = np.logspace(-3, 4, 200)
a.plot(xx, 0.5 * np.exp(-xx / 2), color=REF, lw=1, ls=":", label="chi-square, 2 dof")
a.axvline(dy.chi2_threshold(ALPHA), color=REF, lw=1)
a.text(dy.chi2_threshold(ALPHA) * 1.15, 0.3, f"threshold {dy.chi2_threshold(ALPHA):.2f}", fontsize=8)
a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-6, 2)
a.set_xlabel("$d^2$ (squared Mahalanobis residual)"); a.set_ylabel("density")
a.legend(fontsize=8, loc="lower left")
R.fig(f, "dyn-d2")

# 4. trajectories, top view
f, ax = plt.subplots(3, 3, figsize=(9, 8.6), sharex="row", sharey="row", layout="constrained")
for row, s in zip(ax, WALK):
    G = SC[s, "static", 0]["G"]
    for a, m in zip(row, ("static", "mc", "mask")):
        E = SC[s, m, 0]["aligned"]
        a.plot(G[:, 0, 3], G[:, 1, 3], color=REF, lw=1.8, zorder=3, label="ground truth")
        a.plot(E[:, 0, 3], E[:, 1, 3], color=mk[m][1], lw=0.8, label="estimate")
        a.set_aspect("equal")
    row[0].set_ylabel(f"{NAME[s]}\ny (m)")
for a, name in zip(ax[0], ("static method", "motion consistency", "person mask")):
    a.set_title(name)
for a in ax[-1]:
    a.set_xlabel("x (m)")
R.fig(f, "dyn-traj")

# 5. frames for the PDF and the sprite for the interactive figure (walking_xyz, mc seed 0)
s = "walking_xyz"
stw = OUT[s, "mc", 0][1]
show = [int(np.argmax(COVER[s][:NFR[s] // 2])), int(NFR[s] // 2 + np.argmax(COVER[s][NFR[s] // 2:]))]
f, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for a, k in zip(ax, show):
    _, rgb, _ = dy.tum_frame(SEQ[s], k)
    a.imshow(rgb); a.axis("off")
    t = stw["tests"][k]
    if t is not None:
        a.scatter(t[3][t[6], 0], t[3][t[6], 1], s=7, marker="o", facecolors="none", edgecolors="#2a9df4", lw=0.8)
        a.scatter(t[3][~t[6], 0], t[3][~t[6], 1], s=16, marker="x", color="#ff5a1f", lw=1.1)
    a.set_title(f"frame {k}, {100 * COVER[s][k]:.0f} % person: x flagged, o consistent", fontsize=8, loc="left")
R.fig(f, "dyn-frames")

STEP_O, TW, TH, COLS = 4, 160, 120, 16
idx = np.arange(0, NFR[s], STEP_O)
rows_ = int(np.ceil(len(idx) / COLS))
sprite = np.full((rows_ * TH, COLS * TW, 3), 255, np.uint8)
cs, cm_ = SC[s, "static", 0], SC[s, "mc", 0]
es = np.full(NFR[s], np.nan); es[cs["i_est"]] = cs["e"]
em = np.full(NFR[s], np.nan); em[cm_["i_est"]] = cm_["e"]
fr_ = []
rng = np.random.default_rng(0)
for n_, k in enumerate(idx):
    _, rgb, _ = dy.tum_frame(SEQ[s], k)
    r_, c_ = divmod(n_, COLS)
    sprite[r_ * TH:(r_ + 1) * TH, c_ * TW:(c_ + 1) * TW] = cv2.resize(rgb, (TW, TH), interpolation=cv2.INTER_AREA)
    t = stw["tests"][k]
    pts_ = []
    if t is not None and len(t[0]):
        sel = rng.permutation(len(t[0]))[:140]
        pts_ = [[int(t[3][i, 0] / 4), int(t[3][i, 1] / 4), int(not t[6][i])] for i in sel]
    fr_.append({"k": int(k), "t": round(float(secs(s)[k]), 2), "cover": round(float(COVER[s][k]), 3),
                "e_static": None if np.isnan(es[k]) else round(float(100 * es[k]), 2),
                "e_mc": None if np.isnan(em[k]) else round(float(100 * em[k]), 2), "pts": pts_})
cv2.imwrite(str(R.out("data") / "dyn-sprite.jpg"), sprite[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])
trace = [{"t": round(float(secs(s)[k]), 2), "e": round(float(100 * v[k]), 2), "method": m}
         for m, v in (("static", es), ("motion consistency", em)) for k in range(NFR[s]) if not np.isnan(v[k])]
R.data("dyn-frames", {"cols": COLS, "w": TW, "h": TH, "frames": fr_, "trace": trace})

# 6. change detection between the two sessions: front view (x, z) of the voxel states
f, ax = plt.subplots(2, 2, figsize=(9, 5.2), sharex=True, sharey=True, layout="constrained")
for col_, (D, kept, title) in zip(ax.T, ((DSp, keptSp, "person pixels kept"), (DS, keptS, "person pixels left out"))):
    for a, key, col, mk_ in zip(col_, ("appeared", "disappeared"), (C[1], C[0]), ("^", "v")):
        for old, grey, lab in (("unconfirmed_A", "#e2e2e2", "unconfirmed"), ("persistent", "#9a9a9a", "persistent")):
            P_ = maps.centres(D[old], VOX)
            a.scatter(P_[:, 0], P_[:, 2], s=9, marker="s", lw=0, color=grey, label=lab, rasterized=True)
        k_ = np.intersect1d(D[key], kept)
        P_ = maps.centres(k_, VOX)
        a.scatter(P_[:, 0], P_[:, 2], s=9, lw=0, color=col, marker=mk_, label=key, rasterized=True)
        a.set_aspect("equal"); a.set_title(f"{title}: {len(k_)} {key}", loc="left", fontsize=9)
for a in ax[1]:
    a.set_xlabel("x (m)")
for a in ax[:, 0]:
    a.set_ylabel("z (m)")
h_ = {l_: h for a in ax[:, 0] for h, l_ in zip(*a.get_legend_handles_labels())}
f.legend(h_.values(), h_.keys(), loc="outside lower center", ncol=4, markerscale=2)
R.fig(f, "dyn-change")

# ================================================================ R3: people removed or not, on single relative poses
r3_ = r3.run(MASKS, SMOKE)
for s, x in r3_.items():
    print(f"R3 {s}: {x}")
    R[f"r3_{s}_pairs"], R[f"r3_{s}_blocks"], R[f"r3_{s}_on_pct"] = x["pairs"], x["blocks"], f"{x['on']:.0f}"
    for a in "ANB":
        R[f"r3_{s}_{a}_mm"], R[f"r3_{s}_lost_{a}"] = f"{x[a]:.1f}", x["lost"][a]
    for a in ("BN", "BA"):
        R[f"r3_{s}_{a}_mm"], R[f"r3_{s}_{a}_lo"], R[f"r3_{s}_{a}_hi"] = (f"{y:+.2f}" for y in x[a][:3])
    R[f"r3_{s}_BN_se"], R[f"r3_{s}_BN_det"] = f"{x['BN'][3]:.2f}", f"{2.8 * x['BN'][3]:.1f}"
R["r3_verdict"] = v3 = r3.verdict(r3_)
if SMOKE:
    same = all(x["known"][0] == n and round(x["known"][1], 1) == e and round(x["known"][2], 2) == d
               for x, (n, e, d) in ((r3_[s], r3.KNOWN[s]) for s in r3.SEQS))
    R.check("R3-smoke arms A and N give their stored numbers and a second random arm does not pass", same and v3 != "pass",
            f"{ {s: tuple(round(y, 2) for y in x['known']) for s, x in r3_.items()} }; rule says {v3}")
else:
    R.check("R3 (registered 2026-12-23) removing people lowers the two-frame error", v3 == "pass", f"{v3}; " + "; ".join(
        f"{s}: B - N {x['BN'][0]:+.2f} mm [{x['BN'][1]:+.2f}, {x['BN'][2]:+.2f}], detectable {2.8 * x['BN'][3]:.1f} mm, "
        f"{x['pairs']} pairs" for s, x in r3_.items()))

R["runtime_s"] = f"{time.time() - t_start:.0f}"
R.write()
