"""Chapter 16 lab: the keyframe SLAM system (slamfoundry.system) on KITTI 00 and EuRoC V2_01, its ablations, a tracking
loss on a fast turn, and milestone M2 against ORB-SLAM3 with loop closure on.

Pre-registration, written 2026-12-18 before the first run of this script.
Seen before this was written (development probes in a scratch folder):
  - unit tests of slamfoundry.system (tests/test_system.py), all on hand examples and synthetic graphs;
  - the tracker (loops, culling and relocalisation off) on KITTI 00 frames 3500 to 3584 with frames dropped after 3544,
    to find a gap that loses tracking: 10 dropped frames are not a loss (32 inliers by the whole-map fallback), 15 and
    20 are. The failure below therefore drops frames 3545 to 3559 (15 frames, 1.5 s, in the turn at frame 3542). No
    relocalisation and no loop closing had run on any frame of KITTI 00 or EuRoC;
  - ORB-SLAM3 runs (run_orbslam3.py): only their exit codes and row counts had been read.

Answerability (computed below, before any check reads the system's output):
  - KITTI 00 has 4 stretches of revisits (4 m, 100-frame gap; chapter 15), so at most 4 distinct loops; ORB-SLAM3 logs
    its loop detections. The ground truth is up to 2.25 m inconsistent at revisits (chapter 25), so ATE differences
    below about 1 m between two loop-closed runs are not evidence; segment error differences below 0.2 points are not
    either (chapter 12's floor).
  - Each configuration runs once. The system is deterministic, but a small change of input changes every later
    decision. The run `jitter` (the full system started at frame 1 instead of 0) measures that spread. Rule: a
    difference between two configurations counts as resolved when it exceeds max(1.0 m, 2 |full - jitter|) in ATE and
    max(0.2 points, 2 |full - jitter|) in t_err; otherwise it is reported as unresolved, whatever its sign.

Checks:
  B0  the base configuration (loop closing, culling and relocalisation off) reproduces chapter 12: smoke, the same
      trajectory as ba.stereo_vo_ba on frames 0 to 299 to 1e-9 m; full, 1217 keyframes and t_err 1.12 % on KITTI 00,
      ATE 0.049 m on EuRoC V2_01 (chapter 12's results.json)
  B0r (re-baselined 2026-12-21; the old B0 asserted equality with chapter 12's descriptor
      policy, which commit a9a7953 changed by design: tracking no longer overwrites a map point's descriptor, a
      representative is chosen at keyframes). Written before its first run. The base configuration with
      descriptor_policy="newest" (the pre-a9a7953 overwrite) gives the same trajectory as ba.stereo_vo_ba (window 10,
      5 iterations) run in the same script, to 1e-9 m in every position, with the same keyframe count, on KITTI 00 and
      EuRoC V2_01 (n = 1200); full run also: that stereo_vo_ba run has chapter 12's 1217 keyframes on KITTI 00 and its
      EuRoC ATE 0.049 m (chapter 12's results.json; the link to the committed chapter). Smoke form: frames 0 to 299 of
      each. B0 stays in this script as measured.
  H1  the four-keyframe loop correction of the text: corrections 0.5, 1.0, 1.5 m and the point at 31 m moved to
      29.5 m, to 1e-9; the covisibility example: weights 3, 1, 4
  C1  covisibility weights from A A^T equal those from Python sets on 200 random keyframe pairs of the full run
  O1  ORB-SLAM3 stereo with loops, KITTI 00, median of 3 runs: t_err within 0.15 points of ORB-SLAM2's published
      0.70 % and ATE within a factor 1.5 of its 1.3 m (Mur-Artal and Tardos 2017, Table I, pdf p. 6); every run exits
      0 and covers at least 95 % of the frames
  L1  every loop the system closes on KITTI 00 and EuRoC is real: its measured relative pose is within 2 m and 2 deg
      of the ground truth's (KITTI; the reference's own inconsistency) or 0.1 m and 2 deg (EuRoC)
  L2  the system closes at least one loop in at least 3 of KITTI 00's 4 revisit stretches
  M2a KITTI 00 stereo: ATE (SE(3)) at most 3 times ORB-SLAM3's (loops on, median of 3)
  M2b KITTI 00 stereo: mean segment error at most 2 times ORB-SLAM3's
  M2c EuRoC V2_01 stereo: ATE (SE(3)) at most 3 times ORB-SLAM3's (loops on, median of 3)
  Ablations on KITTI 00, each against the full system, with the expected sign and size:
  A1  no local BA: t_err rises by at least 0.2 points (chapter 12 measured 0.45 without loops)
  A2  no loop closing: ATE rises by at least 3 m (chapter 12's local BA alone: 8.74 m)
  A3  no culling: at least 10 % more keyframes; the ATE and t_err differences unresolved by the rule above
  A4  essential graph (theta 100) against the spanning tree alone and against theta 200, 50, 15, all solved from the
      same state at every loop of the full run: keyframe ATE right after the loop within 1 m of theta 100's for every
      variant (ORB-SLAM's Table VI: theta has no significant effect, pdf p. 15)
  F1  the failure: frames 3545 to 3559 dropped. With relocalisation, frame 3560 is relocalised and its pose relative to
      frame 3544 is within 0.5 m and 1 deg of the ground truth's; without it (chapter 12's behaviour) the same error
      exceeds 2 m
  F1r (registered after the decision of 2026-12-20; F1 retired: its 1 deg bound was 1.7 times the tracker's own
      0.58 deg error over the same frames without a gap, and it rested on one gap). Written before its first run.
      Held-out gaps: in KITTI 00 frames 300 to 4540, the 5 windows of 15 dropped frames a..a+14 whose ground-truth
      rotation between frames a-1 and a+15 is largest, chosen greedily at least 300 frames from each other and from F1's
      gap (3545); the selection reads only the ground truth (pick_gaps below). Runs: k_gaps (the full system without
      the 5 windows, frames 0 to 4540) and k_gaps_noreloc (the same without relocalisation). For each gap the error
      across it is that of the pose of a+15 relative to a-1 against the ground truth's, in m and deg (as F1).
      Derived bound, per gap and per unit: e_nogap + M, where e_nogap is the same error of k_full (every frame present;
      its sweep is solved, never applied, so it is the system with default settings) over the same pair, and M is the
      chapter's run-to-run spread rule applied to that error: twice the largest |e(k_full) - e(k_jitter)| over the 5
      pairs. A gap whose frame a+15 is not lost-and-relocalised in k_gaps (tracking bridged it, or relocalisation came
      later) is reported. Premise: at least 3 of the 5 gaps lose tracking in k_gaps_noreloc (lost at a+15); otherwise
      the check fails as unanswerable. Pass: every gap lost in k_gaps_noreloc is relocalised at a+15 in k_gaps and is
      within e_nogap + M in m and deg. Controls, in the same run: known-fail, k_gaps_noreloc on the same gaps must
      exceed e_nogap + M on each lost gap (else the check cannot see a failure and fails); known-pass, k_jitter scored
      as if it were the gapped run must pass (|e_j| <= e_f + |e_j - e_f| by construction: tests the scorer's
      arithmetic). Smoke form (frames 0 to 599, one gap from frames 200 to 599, k_nogap600 and k_jit600 for e_nogap and
      M): the same code, reported as F1r (smoke) and not a pass criterion of the smoke.
  S1  monocular loop correction (synthetic circle, 1 % scale drift per keyframe): the Sim(3) graph leaves a keyframe ATE
      (Sim(3)-aligned) below a third of the SE(3) graph's
  W1  no warnings in any run, but for one that ends with its map in several pieces: it has to say so
Smoke run: KITTI 00 frames 0 to 199 followed by 4400 to 4540 (the jump between them is a tracking loss; frames 4440 on
revisit frames 0 to 81), EuRoC V2_01 frames 0 to 299, ORB-SLAM3's 300-frame smoke runs. Its pass criteria, also
written before running: B0 (smoke form; B0r (smoke form) from 2026-12-21), H1, a loop closed on the jump run and real by L1, the jump run's ATE below 3 m
over the frames that were placed, and the same run without loop closing still in two pieces of map (until 2026-12-28, when the
system still gave two unjoined pieces as one trajectory: over all frames, and an ATE above 20 m without loop closing), the ORB-SLAM3 smoke files have 300 rows, W1.
Run: python chapters/16-keyframe-slam/validate.py [--smoke]
"""
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import ba, datasets, graph, lie, opt, place, pose, repro, system, vo
from slamfoundry import camera as cam
from slamfoundry import eval as ev
from slamfoundry import features as ft
from slamfoundry.pose import inv_T, make_T, rotation_angle

t_start = time.time()
R = Results(__file__)
HERE = Path(__file__).resolve().parent
log = lambda s: print(f"[{time.time() - t_start:6.0f} s] {s}", flush=True)
EXTRA = Path(os.environ["SLAM_EXTRA"])
ORB = EXTRA / "orbslam3_runs" / ("ch16_smoke" if SMOKE else "ch16")
CACHE = EXTRA / "ch16_cache"
CACHE.mkdir(exist_ok=True)
CH12 = json.loads((HERE.parent / "12-bundle-adjustment" / "results.json").read_text())["values"]
CH10 = json.loads((HERE.parent / "10-visual-odometry" / "results.json").read_text())["values"]
CH25 = json.loads((HERE.parent / "25-lidar-2d" / "results.json").read_text())["values"]

KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
F_PX, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TG = datasets.kitti_poses("00")
TT = datasets.kitti_times("00")
GAP = list(range(3545, 3560))                                   # the frames dropped for the failure (docstring)


def pick_gaps(lo, hi, n, avoid):
    """F1r's held-out gaps from the ground truth alone: start frames a in [lo, hi - 16) of 15-frame windows a..a+14,
    the n with the largest rotation between a-1 and a+15, greedily at least 300 frames from each other and from avoid."""
    a_ = np.arange(lo, hi - 16)
    ang_ = np.array([rotation_angle((inv_T(TG[a - 1]) @ TG[a + 15])[:3, :3]) for a in a_])
    out = []
    for k in np.argsort(-ang_):
        if all(abs(a_[k] - g) >= 300 for g in out + list(avoid)):
            out.append(int(a_[k]))
        if len(out) == n:
            break
    return sorted(out)


F1R_A = pick_gaps(200, 600, 1, []) if SMOKE else pick_gaps(300, len(TG), 5, [3545])
F1R_DROP = {a + d for a in F1R_A for d in range(15)}
NE = 300 if SMOKE else None
INF = float("inf")


def kitti_frames(ix):
    for i in ix:
        yield (cv2.imread(str(KD / "image_0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE),
               cv2.imread(str(KD / "image_1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE))


def euroc_setup():
    """Chapter 10's: rectification, image files, ground-truth poses of the rectified and raw left camera."""
    maps, Ke, be, T_Br = vo.euroc_rectify()
    t, files, T_RC0, ok = ft.euroc_camera_poses()
    T_C0r = inv_T(datasets.yaml_T(datasets.euroc_dir() / "cam0" / "sensor.yaml")) @ T_Br
    n = len(files) if NE is None else NE
    return maps, Ke, be, t[:n], files[:n], T_RC0[:n] @ T_C0r, ok[:n]


def euroc_frames(maps, files):
    for f in files:
        L, Rr = cv2.imread(str(f), 0), cv2.imread(str(f).replace("cam0", "cam1"), 0)
        yield cv2.remap(L, *maps[0], cv2.INTER_LINEAR), cv2.remap(Rr, *maps[1], cv2.INTER_LINEAR)


# ================================================================ vocabularies (chapter 15's recipe), cached
def _orb_files(files):
    cv2.setNumThreads(1)
    o = cv2.ORB_create(1000)
    return [o.detectAndCompute(cv2.imread(str(f), 0), None)[1] for f in files]


def vocabulary(name):
    """Chapter 15's two vocabularies (k = 10, L = 4, seed 0): 'euroc' from every 10th image of V2_01 to V2_03 (used on
    KITTI), 'kitti' from every 10th frame of KITTI 00 (used on EuRoC), so that no run uses a vocabulary trained on its
    own sequence. Built once and kept in $SLAM_EXTRA/ch16_cache."""
    f = CACHE / f"voc_{name}.npz"
    if not f.exists():
        if name == "euroc":
            files = []
            for seq in ("V2_01_easy", "V2_02_medium", "V2_03_difficult"):
                files += sorted((datasets.euroc_dir(seq) / "cam0" / "data").glob("*.png"))[::10]
        else:
            files = [KD / "image_0" / f"{i:06d}.png" for i in range(0, len(TG), 10)]
        with mp.get_context("fork").Pool(16) as pool:
            D = np.vstack([d for part in pool.map(_orb_files, [files[k::16] for k in range(16)]) for d in part])
        v = place.Vocabulary(D, 10, 4, np.random.default_rng(0))
        np.savez(f, centres=v.centres, word=v.word, idf=v.idf, n_desc=len(D), n_img=len(files),
                 children=np.array([np.r_[len(c), c] for c in v.children], dtype=object), allow_pickle=True)
    z = np.load(f, allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children = [np.array(c[1:], int) for c in z["children"]]
    v.W = len(v.idf)
    v.n_desc, v.n_img = int(z["n_desc"]), int(z["n_img"])
    return v


# ================================================================ the jobs
S = system.Settings
FULL = S(sweep=(INF, 200, 50, 15))
JUMP = list(range(0, 200)) + list(range(4400, len(TG)))        # the jump run of the text's call site (and the smoke)
if SMOKE:
    JOBS = {"k_full": ("kitti", JUMP, FULL), "k_noloop": ("kitti", JUMP, S(loops=False)),
            "k_base300": ("kitti", list(range(300)), S(loops=False, cull=False, reloc=False)),
            "k_ch12_300": ("ch12", list(range(300)), None),
            "k_base300_newest": ("kitti", list(range(300)), S(loops=False, cull=False, reloc=False, descriptor_policy="newest")),
            "e_ch12": ("ch12e", None, None),
            "e_base_newest": ("euroc", None, S(n=1200, loops=False, cull=False, reloc=False, descriptor_policy="newest")),
            "e_full": ("euroc", None, S(n=1200)), "e_base": ("euroc", None, S(n=1200, loops=False, cull=False, reloc=False))}
    F1R_IX = [i for i in range(600) if i not in F1R_DROP]
    JOBS.update({"k_gaps": ("kitti", F1R_IX, S()), "k_gaps_noreloc": ("kitti", F1R_IX, S(reloc=False)),
                 "k_nogap600": ("kitti", list(range(600)), S()), "k_jit600": ("kitti", list(range(1, 600)), S())})
    F1R_REF = ("k_nogap600", "k_jit600")
else:
    ALL = list(range(len(TG)))
    GAPPED = [i for i in range(3700) if i not in GAP]
    JOBS = {"k_full": ("kitti", ALL, FULL), "k_nolba": ("kitti", ALL, S(window=0)), "k_noloop": ("kitti", ALL, S(loops=False)),
            "k_nocull": ("kitti", ALL, S(cull=False)), "k_base": ("kitti", ALL, S(loops=False, cull=False, reloc=False)),
            "k_jitter": ("kitti", ALL[1:], S()), "k_gap": ("kitti", GAPPED, S()), "k_gap_noreloc": ("kitti", GAPPED, S(reloc=False)),
            "e_full": ("euroc", None, S(n=1200)), "e_noloop": ("euroc", None, S(n=1200, loops=False)),
            "e_nolba": ("euroc", None, S(n=1200, window=0)), "e_nocull": ("euroc", None, S(n=1200, cull=False)),
            "e_base": ("euroc", None, S(n=1200, loops=False, cull=False, reloc=False))}
    F1R_IX = [i for i in ALL if i not in F1R_DROP]
    JOBS.update({"k_gaps": ("kitti", F1R_IX, S()), "k_gaps_noreloc": ("kitti", F1R_IX, S(reloc=False))})
    JOBS.update({"k_jump": ("kitti", JUMP, S()), "k_jump_noloop": ("kitti", JUMP, S(loops=False))})   # values only
    JOBS.update({"k_ch12": ("ch12", ALL, None), "e_ch12": ("ch12e", None, None),                     # B0r
                 "k_base_newest": ("kitti", ALL, S(loops=False, cull=False, reloc=False, descriptor_policy="newest")),
                 "e_base_newest": ("euroc", None, S(n=1200, loops=False, cull=False, reloc=False, descriptor_policy="newest"))})
    F1R_REF = ("k_full", "k_jitter")


def run_job(item):
    name, (kind, ix, cfg) = item
    t0 = time.time()
    out = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lg = lambda s: print(f"  {name}: {s}", flush=True)
        if kind == "kitti":
            out["T"], out["st"] = system.run(kitti_frames(ix), K, B_M, vocabulary("euroc"), cfg, lg,
                                             snap_every=20 if name == "k_full" else 0)
        elif kind == "ch12":
            out["T"], out["st"] = ba.stereo_vo_ba(kitti_frames(ix), K, B_M, window=10, iters=5)
        elif kind == "ch12e":                                   # chapter 12's eu_ba job
            maps, Ke, be, _, files, _, _ = euroc_setup()
            out["T"], out["st"] = ba.stereo_vo_ba(euroc_frames(maps, files), Ke, be, window=10, iters=5, n=1200)
        else:
            maps, Ke, be, _, files, _, _ = euroc_setup()
            out["T"], out["st"] = system.run(euroc_frames(maps, files), Ke, be, vocabulary("kitti"), cfg, lg)
    out["warnings"] = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    out["sec"] = time.time() - t0
    out["ix"] = ix
    return name, out


for nm in ("euroc", "kitti"):                                  # build the caches before the workers fork
    v_ = vocabulary(nm)
    R[f"voc_{nm}_W"], R[f"voc_{nm}_img"], R[f"voc_{nm}_desc"] = v_.W, v_.n_img, v_.n_desc
log(f"vocabularies ready; running {len(JOBS)} jobs")
R["n_jobs"], R["n_jobs_kitti"] = len(JOBS), sum(k_ in ("kitti", "ch12") for k_, _, _ in JOBS.values())
R["n_jobs_euroc"] = len(JOBS) - R.values["n_jobs_kitti"]
POOL = mp.get_context("fork").Pool(min(len(JOBS), int(os.environ.get("SLAM_PROCS", len(JOBS)))))
ASYNC = POOL.map_async(run_job, JOBS.items())
_wcat = warnings.catch_warnings(record=True)
WARN = _wcat.__enter__()
warnings.simplefilter("always")

# ================================================================ answerability (no system output read here)
has, dmin = place.revisit_labels(TG[:, :3, 3], 4.0, 100)
idx = np.flatnonzero(has)
STRETCH = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
R["n_stretch"] = len(STRETCH)
R["stretches"] = ", ".join(f"{s[0]} to {s[-1]}" for s in STRETCH)
R["gt_err_max_m"] = f"{float(CH25['loop_err_max_cm']) / 100:.2f}"
R["gt_err_med_m"] = f"{float(CH25['loop_err_med_cm']) / 100:.2f}"

# ================================================================ H1: the hand examples
Twc4 = np.array([make_T(np.eye(3), [x, 0, 0]) for x in (0.0, 10.0, 20.0, 30.0)])
T3 = make_T(np.eye(3), [28.0, 0, 0])
X4, h4 = system.correct_loop(Twc4, Twc4, [(0, 1), (1, 2), (2, 3)], [(0, 3, T3)], 0, [2], T3, 3)
p31 = (X4[3] @ inv_T(Twc4[3]) @ [31.0, 0, 0, 1])[0]
sees = {0: range(1, 7), 1: range(4, 10), 2: range(6, 11)}
Wh = system.covisibility(np.concatenate([[k] * len(v) for k, v in sees.items()]),
                         np.concatenate([list(v) for v in sees.values()]), 3, 11).toarray()
h1 = np.abs(X4[:, 0, 3] - [0, 9.5, 19.0, 28.5]).max()
R.check("H1 hand examples", h1 < 1e-9 and abs(p31 - 29.5) < 1e-9 and (Wh[0, 1], Wh[0, 2], Wh[1, 2]) == (3, 1, 4),
        f"keyframes at {np.round(X4[:, 0, 3], 9).tolist()} m, point at {p31:.9f} m, weights {Wh[0, 1]:.0f}, "
        f"{Wh[0, 2]:.0f}, {Wh[1, 2]:.0f}; LM iterations {len(h4['cost']) - 1}")
R["h1_iters"] = len(h4["cost"]) - 1

# ================================================================ S1: Sim(3) against SE(3) on a synthetic monocular loop
NS, RAD_S, DRIFT = 40, 30.0, 0.99
ang = 2 * np.pi * np.arange(NS) / NS
G = np.array([make_T(pose.rotvec_to_R([0, -a, 0]), [RAD_S * np.sin(a), 0, RAD_S * (1 - np.cos(a))]) for a in ang])
sig = DRIFT ** np.arange(NS)                                    # map scale of keyframe k (estimate units per metre)
E = [G[0].copy()]
for k in range(NS - 1):
    d = inv_T(G[k]) @ G[k + 1]
    d[:3, 3] *= sig[k + 1]
    E.append(E[-1] @ d)
E = np.array(E)
Rl = G[0, :3, :3].T @ G[-1, :3, :3]
tl = G[0, :3, :3].T @ (G[-1, :3, 3] - G[0, :3, 3])
Z_sim = np.eye(4); Z_sim[:3, :3], Z_sim[:3, 3] = Rl / sig[-1], tl            # the loop's Sim(3), scale sigma_0 / sigma_k
fac_sim = [(k, k + 1, inv_T(E[k]) @ E[k + 1], np.eye(7)) for k in range(NS - 1)] + [(0, NS - 1, Z_sim, np.eye(7))]
Xsim, _ = opt.solve(system.Sim3Graph(NS, fac_sim, fixed=[0]), E.copy(), max_iter=100)
Z_se3 = make_T(Rl, tl)
fac_se3 = [(i, j, Z, np.eye(6)) for i, j, Z, _ in fac_sim[:-1]] + [(0, NS - 1, Z_se3, np.eye(6))]
Xse3, _ = opt.solve(graph.PoseGraph(lie.SE3, NS, fac_se3, fixed=[0]), E.copy(), max_iter=100)
ate_s = lambda X: ev.ate(G, ev.align(G, X, "sim3")[0])[1]
R["s1_before"], R["s1_se3"], R["s1_sim3"] = f"{ate_s(E):.2f}", f"{ate_s(Xse3):.2f}", f"{ate_s(Xsim):.2f}"
R["s1_scale_end"] = f"{sig[-1]:.2f}"
R.check("S1 Sim(3) loop correction beats SE(3) on scale drift", ate_s(Xsim) < ate_s(Xse3) / 3,
        f"keyframe ATE (Sim(3) aligned): before {ate_s(E):.2f} m, SE(3) graph {ate_s(Xse3):.2f} m, Sim(3) graph {ate_s(Xsim):.3f} m")

# ================================================================ ORB-SLAM3 with loops
def read_orb(path):
    t, T = repro.read_orbslam3_euroc(path)
    _, first = np.unique(t, return_index=True)
    return t[first], T[first]


def orb_runs(config):
    out = []
    for d in sorted((ORB / config).glob("run_*")):
        meta = json.loads((d / "meta.json").read_text())
        t, T = read_orb(d / "f_traj.txt")
        txt = (d / "log.txt").read_text()
        out.append({"t": t, "T": T, "exit": meta["exit"], "loops": txt.count("*Loop detected"), "dir": d.name})
    return out


def kitti_fill(t, T, n):
    i_ref, i_est = ev.associate(TT[:n], t, 0.01)
    out = np.full((n, 4, 4), np.nan)
    out[i_ref] = T[i_est]
    for i in range(n):
        if np.isnan(out[i]).any():
            out[i] = out[i - 1] if i else np.eye(4)
    return out, len(i_ref) / n


def kscore(ix, T):
    """ATE after SE(3) alignment and the KITTI segment error (%) of a run over frames ix."""
    Tg = TG[ix]
    rows = ev.kitti_segment_errors(Tg, T)
    return ev.ate(Tg, ev.align(Tg, T, "se3")[0])[1], 100 * rows[:, 2].mean() if len(rows) else np.nan, rows


NKO = 300 if SMOKE else len(TG)
o_k = orb_runs("kitti_stereo_lc")
ok_ate, ok_terr, ok_cov = [], [], []
for r in o_k:
    Tf, cov = kitti_fill(r["t"], r["T"], NKO)
    a_, t_, _ = kscore(list(range(NKO)), Tf)
    ok_ate.append(a_); ok_terr.append(t_); ok_cov.append(cov); r["Tf"] = Tf
k_med = int(np.argsort(ok_ate)[len(ok_ate) // 2])
R["orb_k_ate"], R["orb_k_terr"] = f"{np.median(ok_ate):.2f}", f"{np.median(ok_terr):.2f}"
R["orb_k_ate_runs"], R["orb_k_terr_runs"] = ", ".join(f"{x:.2f}" for x in ok_ate), ", ".join(f"{x:.2f}" for x in ok_terr)
R["orb_k_loops"] = ", ".join(str(r["loops"]) for r in o_k)
R["orb_k_cov"] = f"{100 * min(ok_cov):.1f}"
maps, Ke, be, te, files_e, TgE, okE = euroc_setup()
o_e = orb_runs("euroc_stereo_lc")
oe_ate, oe_cov = [], []
for r in o_e:
    s_ = repro.score(te[okE], TgE[okE], r["t"], r["T"], "se3", max_dt=0.005)
    oe_ate.append(s_["ate"]); oe_cov.append(s_["pairs"] / okE.sum())
R["orb_e_ate"], R["orb_e_ate_runs"] = f"{np.median(oe_ate):.3f}", ", ".join(f"{x:.3f}" for x in oe_ate)
R["orb_e_loops"] = ", ".join(str(r["loops"]) for r in o_e)
R["orb_e_cov"] = f"{100 * min(oe_cov):.1f}"
if SMOKE:
    rows_ok = all(len(r["t"]) == 300 and r["exit"] == 0 for r in o_k + o_e)
    R.check("O1 (smoke) ORB-SLAM3 smoke files", rows_ok, f"rows {[len(r['t']) for r in o_k + o_e]}")
else:
    o1 = (abs(np.median(ok_terr) - 0.70) <= 0.15 and 1.3 / 1.5 <= np.median(ok_ate) <= 1.3 * 1.5
          and all(r["exit"] == 0 for r in o_k + o_e) and min(ok_cov + oe_cov) >= 0.95)
    R.check("O1 ORB-SLAM3 reproduces ORB-SLAM2's KITTI 00 numbers", o1,
            f"t_err {R.values['orb_k_terr_runs']} % (paper 0.70), ATE {R.values['orb_k_ate_runs']} m (paper 1.3); "
            f"coverage KITTI {R.values['orb_k_cov']} %, EuRoC {R.values['orb_e_cov']} %; loops logged "
            f"{R.values['orb_k_loops']}")
log(f"ORB-SLAM3: KITTI ATE {R.values['orb_k_ate_runs']} m, t_err {R.values['orb_k_terr_runs']} %, loops "
    f"{R.values['orb_k_loops']}; EuRoC ATE {R.values['orb_e_ate_runs']} m, loops {R.values['orb_e_loops']}")

# ================================================================ the runs
RES = dict(ASYNC.get())
POOL.close()
log("all runs finished: " + ", ".join(f"{k} {v['sec'] / 60:.1f} min" for k, v in RES.items()))
R["run_max_min"] = f"{max(v['sec'] for v in RES.values()) / 60:.0f}"


def loop_truth(st, Gfun):
    """Each closure's measured relative pose against the ground truth's: translation (m) and rotation (deg) errors."""
    out = []
    for c in st["closures"]:
        Zg = inv_T(Gfun(c["frame_l"])) @ Gfun(c["frame"])
        E_ = inv_T(Zg) @ c["Z"]
        out.append((float(np.linalg.norm(E_[:3, 3])), float(np.degrees(rotation_angle(E_[:3, :3])))))
    return np.array(out).reshape(-1, 2)


# ---------------------------------------------------------------- B0
if SMOKE:
    d0 = np.abs(RES["k_base300"]["T"][:, :3, 3] - RES["k_ch12_300"]["T"][:, :3, 3]).max()
    nk_ = (int(RES["k_base300"]["st"]["keyframe"].sum()), int(RES["k_ch12_300"]["st"]["keyframe"].sum()))
    R.check("B0 (smoke) base equals chapter 12's stereo_vo_ba", d0 < 1e-9 and nk_[0] == nk_[1],
            f"largest position difference {d0:.1e} m, keyframes {nk_[0]} and {nk_[1]}")
else:
    a_b, t_b, _ = kscore(RES["k_base"]["ix"], RES["k_base"]["T"])
    nkb = int(RES["k_base"]["st"]["keyframe"].sum())
    Ae = ev.ate(TgE[okE], ev.align(TgE[okE], RES["e_base"]["T"][okE], "se3")[0])[1]
    R.check("B0 base reproduces chapter 12", nkb == int(CH12["kb_ba_kf"]) and abs(t_b - float(CH12["kb_ba_terr"])) <= 0.005
            and abs(Ae - float(CH12["eu_ba_ate"])) <= 0.0005,
            f"keyframes {nkb} ({CH12['kb_ba_kf']}), t_err {t_b:.3f} % ({CH12['kb_ba_terr']}), EuRoC ATE {Ae:.4f} m ({CH12['eu_ba_ate']})")
    R["base_terr"], R["base_ate"], R["base_kf"] = f"{t_b:.2f}", f"{a_b:.2f}", nkb
    R["base_kf_more_pct"] = f"{100 * (nkb / int(CH12['kb_ba_kf']) - 1):.0f}"     # descriptor policy: this base vs chapter 12

# ---------------------------------------------------------------- B0r: the base with the pre-a9a7953 descriptor policy
kb_new, kb_12 = ("k_base300_newest", "k_ch12_300") if SMOKE else ("k_base_newest", "k_ch12")
b0r = {}
for tag, a_, c_ in (("kitti", kb_new, kb_12), ("euroc", "e_base_newest", "e_ch12")):
    d_ = float(np.abs(RES[a_]["T"][:, :3, 3] - RES[c_]["T"][:, :3, 3]).max())
    b0r[tag] = (d_, int(RES[a_]["st"]["keyframe"].sum()), int(RES[c_]["st"]["keyframe"].sum()))
    R[f"b0r_{tag}_dmax"] = f"{d_:.1e}"
ok_b0r = all(d_ < 1e-9 and n1 == n2 for d_, n1, n2 in b0r.values())
msg = "; ".join(f"{t_}: largest position difference {d_:.1e} m, keyframes {n1} and {n2}" for t_, (d_, n1, n2) in b0r.items())
if not SMOKE:
    Ae12 = ev.ate(TgE[okE], ev.align(TgE[okE], RES["e_ch12"]["T"][okE], "se3")[0])[1]
    ok_b0r &= b0r["kitti"][2] == int(CH12["kb_ba_kf"]) and abs(Ae12 - float(CH12["eu_ba_ate"])) <= 0.0005
    msg += f"; chapter 12: keyframes {CH12['kb_ba_kf']}, EuRoC ATE {Ae12:.4f} m ({CH12['eu_ba_ate']})"
R.check(f"B0r{' (smoke)' if SMOKE else ''} base with the newest-descriptor policy equals chapter 12's stereo_vo_ba", ok_b0r, msg)

# ---------------------------------------------------------------- scores of every KITTI and EuRoC run
SC = {}
for nm, r in RES.items():
    if "ch12" in nm:
        continue
    if nm.startswith("k_"):
        st_ = r["st"]
        r["pieces"] = len(np.unique(st_["kf_piece"]))
        if r["ix"] == JUMP or r["pieces"] > 1:                               # the frames that hold a measured pose of the piece given out
            q_ = (st_["piece"] >= 0) & np.isfinite(r["T"]).all((1, 2))
            R[f"{nm}_placed"], R[f"{nm}_pieces"] = int(q_.sum()), r["pieces"]
            a_, t_ = kscore(np.array(r["ix"])[q_], r["T"][q_])[0], np.nan    # the path is not continuous: no segments
        else:
            a_, t_, rows_ = kscore(r["ix"], r["T"])
        SC[nm] = dict(ate=a_, terr=t_, kf=int(len(st_["kf_frame"])), kf_active=int((~st_["culled"]).sum()),
                      loops=len(st_["closures"]), lost=int(st_["lost"].sum()), reloc=int(st_["reloc"].sum()),
                      pts=int(st_["n_points"]), alive=int(st_["n_alive"]), ms=1000 * r["sec"] / len(r["ix"]),
                      timing={k: v / len(r["ix"]) * 1000 for k, v in st_["timing"].items()})
    elif nm.startswith("e_"):
        A_ = ev.align(TgE[okE], r["T"][okE], "se3")[0]
        st_ = r["st"]
        SC[nm] = dict(ate=ev.ate(TgE[okE], A_)[1], kf=int(len(st_["kf_frame"])), kf_active=int((~st_["culled"]).sum()),
                      loops=len(st_["closures"]), lost=int(st_["lost"].sum()), reloc=int(st_["reloc"].sum()),
                      ms=1000 * r["sec"] / len(files_e))
for nm, s_ in SC.items():
    log(f"{nm}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s_.items() if k != "timing"))
    for k in ("ate", "terr", "kf", "kf_active", "loops", "lost", "reloc", "ms"):
        if k in s_:
            R[f"{nm}_{k}"] = f"{s_[k]:.3f}" if k == "ate" and nm.startswith("e_") else (
                f"{s_[k]:.2f}" if isinstance(s_[k], float) else s_[k])

# ---------------------------------------------------------------- L1, L2
Gk = lambda f: TG[RES["k_full"]["ix"][f]]  # closure frames are row indices into the run
lt_k = loop_truth(RES["k_full"]["st"], Gk)
lt_e = loop_truth(RES["e_full"]["st"], lambda f: TgE[f]) if "e_full" in RES else np.zeros((0, 2))
R["k_loop_err_max_m"] = f"{lt_k[:, 0].max():.2f}" if len(lt_k) else "n/a"
R["k_loop_err_max_deg"] = f"{lt_k[:, 1].max():.2f}" if len(lt_k) else "n/a"
R["e_loop_err_max_m"] = f"{lt_e[:, 0].max():.3f}" if len(lt_e) else "n/a"
R["e_loop_err_max_deg"] = f"{lt_e[:, 1].max():.2f}" if len(lt_e) else "n/a"
okl = len(lt_k) > 0 and np.all(lt_k[:, 0] <= 2) and np.all(lt_k[:, 1] <= 2) and np.all(lt_e[:, 0] <= 0.1) and np.all(lt_e[:, 1] <= 2)
R.check("L1 every closed loop is real", okl,
        f"KITTI {len(lt_k)} loops, worst {R.values['k_loop_err_max_m']} m, {R.values['k_loop_err_max_deg']} deg; "
        f"EuRoC {len(lt_e)} loops, worst {R.values['e_loop_err_max_m']} m, {R.values['e_loop_err_max_deg']} deg")
fr_k = [c["frame"] for c in RES["k_full"]["st"]["closures"]]
ix_full = RES["k_full"]["ix"]
hit = [any(s[0] - 20 <= ix_full[f] <= s[-1] + 20 for f in fr_k) for s in STRETCH] if not SMOKE else []
R["k_loop_frames"] = ", ".join(str(ix_full[f]) for f in fr_k)
R["k_stretch_hit"] = sum(hit)
if SMOKE:
    a_j, n_j, n_n = SC["k_full"]["ate"], R.values["k_full_pieces"], R.values["k_noloop_pieces"]
    R.check("SM1 (smoke) the jump run closes its loop", len(fr_k) >= 1 and a_j < 3 and n_j == 1 and n_n == 2,
            f"{len(fr_k)} loops at frames {R.values['k_loop_frames']}; ATE {a_j:.2f} m in {n_j} piece, without loop closing {n_n} pieces")
else:
    R.check("L2 loops in at least 3 of the 4 revisit stretches", sum(hit) >= 3,
            f"stretches {R.values['stretches']}: hit {hit}; loops at frames {R.values['k_loop_frames']}")

# ---------------------------------------------------------------- M2 and the ablations
if not SMOKE:
    f_, j_ = SC["k_full"], SC["k_jitter"]
    R["m2a_ratio"] = f"{f_['ate'] / np.median(ok_ate):.1f}"
    R["m2b_ratio"] = f"{f_['terr'] / np.median(ok_terr):.1f}"
    R["m2c_ratio"] = f"{SC['e_full']['ate'] / np.median(oe_ate):.1f}"
    m2 = [f_["ate"] <= 3 * np.median(ok_ate), f_["terr"] <= 2 * np.median(ok_terr), SC["e_full"]["ate"] <= 3 * np.median(oe_ate)]
    R.check("M2a KITTI ATE within 3x ORB-SLAM3", m2[0], f"{f_['ate']:.2f} m against {np.median(ok_ate):.2f} m (ratio {R.values['m2a_ratio']})")
    R.check("M2b KITTI t_err within 2x ORB-SLAM3", m2[1], f"{f_['terr']:.2f} % against {np.median(ok_terr):.2f} % (ratio {R.values['m2b_ratio']})")
    R.check("M2c EuRoC ATE within 3x ORB-SLAM3", m2[2], f"{SC['e_full']['ate']:.3f} m against {np.median(oe_ate):.3f} m (ratio {R.values['m2c_ratio']})")
    R["m2"] = "reached" if all(m2) else "not reached"
    flo_a = max(1.0, 2 * abs(f_["ate"] - j_["ate"]))
    flo_t = max(0.2, 2 * abs(f_["terr"] - j_["terr"]))
    R["floor_ate"], R["floor_terr"] = f"{flo_a:.2f}", f"{flo_t:.2f}"
    R["jit_date"], R["jit_dterr"] = f"{abs(f_['ate'] - j_['ate']):.2f}", f"{abs(f_['terr'] - j_['terr']):.2f}"
    res = lambda d, flo: "resolved" if abs(d) > flo else "unresolved"
    for nm in ("k_nolba", "k_noloop", "k_nocull"):
        da, dt = SC[nm]["ate"] - f_["ate"], SC[nm]["terr"] - f_["terr"]
        R[f"{nm}_date"], R[f"{nm}_dterr"] = f"{da:+.2f}", f"{dt:+.2f}"
        R[f"{nm}_res_ate"], R[f"{nm}_res_terr"] = res(da, flo_a), res(dt, flo_t)
    R.check("A1 no local BA: t_err up by 0.2 points or more", SC["k_nolba"]["terr"] - f_["terr"] >= 0.2,
            f"{f_['terr']:.2f} % -> {SC['k_nolba']['terr']:.2f} %; ATE {f_['ate']:.2f} -> {SC['k_nolba']['ate']:.2f} m")
    R.check("A2 no loop closing: ATE up by 3 m or more", SC["k_noloop"]["ate"] - f_["ate"] >= 3,
            f"{f_['ate']:.2f} m -> {SC['k_noloop']['ate']:.2f} m; t_err {f_['terr']:.2f} -> {SC['k_noloop']['terr']:.2f} %")
    dka = SC["k_nocull"]["kf_active"] / f_["kf_active"] - 1
    R["nocull_kf_more_pct"] = f"{100 * dka:.0f}"
    R.check("A3 no culling: 10 % more keyframes, accuracy unresolved", dka >= 0.10
            and abs(SC["k_nocull"]["ate"] - f_["ate"]) <= flo_a and abs(SC["k_nocull"]["terr"] - f_["terr"]) <= flo_t,
            f"keyframes {f_['kf_active']} -> {SC['k_nocull']['kf_active']} ({100 * dka:+.0f} %); ATE {f_['ate']:.2f} -> "
            f"{SC['k_nocull']['ate']:.2f} m, t_err {f_['terr']:.2f} -> {SC['k_nocull']['terr']:.2f} % (floors {flo_a:.2f} m, {flo_t:.2f})")

# ---------------------------------------------------------------- A4: the essential graph, theta swept at every loop
stF = RES["k_full"]["st"]
kfr = np.array(ix_full)[stF["kf_frame"]]
sweep_rows = []
for c in stF["closures"]:
    act = c["active"]
    n = len(act)
    Gs = TG[kfr[:n]][act]

    def kate(P):
        Tm = np.tile(np.eye(4), (act.sum(), 1, 1)); Tm[:, :3, 3] = P[act]
        return ev.ate(Gs, ev.align(Gs, Tm, "se3")[0])[1]
    row = dict(frame=int(ix_full[c["frame"]]), n=int(act.sum()), before=kate(c["before"]), theta100=kate(c["after"]),
               edges100=c["n_edges"], sec100=c["sec"], jump=c["jump"])
    for th, (P, ne, sec) in c["sweep"].items():
        row[f"t{th}"], row[f"e{th}"], row[f"s{th}"] = kate(P), ne, sec
    sweep_rows.append(row)
if sweep_rows:
    dmax = max(abs(r[f"t{th}"] - r["theta100"]) for r in sweep_rows for th in FULL.sweep)
    R["a4_dmax"] = f"{dmax:.2f}"
    # the table: the closure whose measurement moves the current keyframe furthest. Until 2026-12-22 it was the last one,
    # where nothing was left to correct and every graph agrees whatever it is worth (ledger.md)
    big = int(np.argmax([r["jump"] for r in sweep_rows]))
    last = sweep_rows[big]
    R["a4_jump"], R["a4_n_jump1"] = f"{last['jump']:.1f}", sum(r["jump"] > 1 for r in sweep_rows)
    R["a4_no"] = big + 1
    R["a4_end_before_ate"], R["a4_end_100_ate"] = f"{sweep_rows[-1]['before']:.2f}", f"{sweep_rows[-1]['theta100']:.2f}"
    # the information of the edges, tested at the same closure: the rotation rows at other weights, or the loop edges at 100 times
    c = stF["closures"][big]

    def kate_w(w_rot, w_loop):
        """Keyframe ATE after closure c with rotation weighted w_rot and every loop edge w_loop times identity."""
        nl, plain = len(c["inputs"]["loops"]), system.pose_graph

        def weighted(X0, edges, fixed, iters=20, depth=1.0):
            L = np.diag(np.sqrt([1, 1, 1, w_rot, w_rot, w_rot]))          # tangent (rho, theta), translation first
            fac = [(i, j, Z, L * (np.sqrt(w_loop) if m >= len(edges) - nl else 1)) for m, (i, j, Z) in enumerate(edges)]
            return opt.solve(graph.PoseGraph(lie.SE3, len(X0), fac, fixed=fixed), X0, max_iter=iters, tau=1e-12)
        system.pose_graph = weighted
        try:
            q = c["inputs"]
            X, _ = system.correct_loop(q["Twc"], q["Twc"], q["edges"], q["loops"], c["l"], q["nb"], q["T_k_new"], c["k"],
                                       FULL.eg_iters)
        finally:
            system.pose_graph = plain
        return kate(X[:, :3, 3])                                          # reads act and Gs, set below for c
    act = c["active"]
    Gs = TG[kfr[:len(act)]][act]
    d2 = c["inputs"]["depth"] ** 2                                        # the system's own weight of the rotations
    same = abs(kate_w(d2, 1) - last["theta100"])
    assert same < 1e-9, f"the system's weights do not reproduce the closure: {same:.2e} m"
    R["a4_depth"] = f"{c['inputs']['depth']:.0f}"
    for k_, w_ in (("identity", (1, 1)), ("rot100", (100, 1)), ("rot001", (0.01, 1)), ("loop100", (d2, 100))):
        R[f"a4_{k_}_ate"] = f"{kate_w(*w_):.2f}"
    R.data("a4_closures", [{k_: round(float(v), 4) for k_, v in r.items()} for r in sweep_rows])
    for th in FULL.sweep:
        tag = "tree" if th == INF else f"{th:.0f}"
        R[f"a4_{tag}_ate"], R[f"a4_{tag}_edges"], R[f"a4_{tag}_ms"] = (f"{last[f't{th}']:.2f}", last[f"e{th}"],
                                                                     f"{1000 * last[f's{th}']:.0f}")
    R["a4_100_ate"], R["a4_100_edges"], R["a4_100_ms"] = f"{last['theta100']:.2f}", last["edges100"], f"{1000 * last['sec100']:.0f}"
    R["a4_before_ate"], R["a4_nodes"], R["a4_frame"] = f"{last['before']:.2f}", last["n"], last["frame"]
    if not SMOKE:
        R.check("A4 essential graph: theta and the tree alone within 1 m", dmax <= 1.0,
                f"largest |ATE(theta) - ATE(100)| over {len(sweep_rows)} loops and theta {FULL.sweep}: {dmax:.2f} m")

# ---------------------------------------------------------------- C1: covisibility against sets, on the full run's map
W = stF["W"]
rng = np.random.default_rng(16)
sets = {}
for k_, p_ in zip(stF["obs_kf"], stF["obs_pt"]):
    sets.setdefault(int(k_), set()).add(int(p_))
nkf = W.shape[0]
near = [(a, min(nkf - 1, a + int(d))) for a, d in zip(rng.integers(0, nkf, 200), rng.integers(1, 6, 200))]
c1 = max(abs(W[a, b] - len(sets.get(a, set()) & sets.get(b, set()))) for a, b in near if a != b)
R.check("C1 covisibility A A^T equals set intersections", c1 == 0, f"largest difference {c1} on {len(near)} pairs")
R["n_kf_full"], R["n_edges_15"] = W.shape[0], int((W.data >= 15).sum() // 2)
for th in (15, 30, 50, 100, 200):
    R[f"cov_edges_{th}"] = int((W.data >= th).sum() // 2)
R["tree_edges"] = int(np.sum(stF["parent"][~stF["culled"]] >= 0))

# ---------------------------------------------------------------- F1: the induced loss
if not SMOKE:
    out = {}
    for nm in ("k_gap", "k_gap_noreloc"):
        ixg, Tg_ = RES[nm]["ix"], RES[nm]["T"]
        a, b_ = ixg.index(3544), ixg.index(3560)
        E_ = inv_T(inv_T(TG[3544]) @ TG[3560]) @ (inv_T(Tg_[a]) @ Tg_[b_])
        out[nm] = (float(np.linalg.norm(E_[:3, 3])), float(np.degrees(rotation_angle(E_[:3, :3]))))
        R[f"{nm}_gap_m"], R[f"{nm}_gap_deg"] = f"{out[nm][0]:.2f}", f"{out[nm][1]:.2f}"
        R[f"{nm}_lost_at_gap"] = bool(RES[nm]["st"]["lost"][b_])
        R[f"{nm}_reloc_at_gap"] = bool(RES[nm]["st"]["reloc"][b_])
    rel_ok = RES["k_gap"]["st"]["reloc"][RES["k_gap"]["ix"].index(3560)]
    R.check("F1 relocalisation after a 1.5 s gap in a turn", rel_ok and out["k_gap"][0] <= 0.5 and out["k_gap"][1] <= 1.0
            and out["k_gap_noreloc"][0] > 2.0,
            f"relocalised {bool(rel_ok)}: error across the gap {out['k_gap'][0]:.2f} m, {out['k_gap'][1]:.2f} deg; "
            f"without relocalisation {out['k_gap_noreloc'][0]:.2f} m, {out['k_gap_noreloc'][1]:.2f} deg")

# ---------------------------------------------------------------- F1r: several held-out gaps, bound from the no-gap floor
def gap_err(nm, a):
    """Error (m, deg) of the pose of frame a+15 relative to a-1 in run nm, against the ground truth's. NaN, which passes no bound, if
    the two are in pieces of map that nothing has joined."""
    ixg = RES[nm]["ix"]
    i0, i1 = ixg.index(a - 1), ixg.index(a + 15)
    E_ = inv_T(inv_T(TG[a - 1]) @ TG[a + 15]) @ (inv_T(RES[nm]["T"][i0]) @ RES[nm]["T"][i1])
    return np.array([np.linalg.norm(E_[:3, 3]), np.degrees(rotation_angle(E_[:3, :3]))])


ef = np.array([gap_err(F1R_REF[0], a) for a in F1R_A])
ej = np.array([gap_err(F1R_REF[1], a) for a in F1R_A])
eg = np.array([gap_err("k_gaps", a) for a in F1R_A])
en = np.array([gap_err("k_gaps_noreloc", a) for a in F1R_A])
M1r = 2 * np.abs(ef - ej).max(axis=0)
bnd = ef + M1r
at = lambda nm, a, key: bool(RES[nm]["st"][key][RES[nm]["ix"].index(a + 15)])
lost_n = np.array([at("k_gaps_noreloc", a, "lost") for a in F1R_A])
rel_g = np.array([at("k_gaps", a, "reloc") for a in F1R_A])
ok_g = np.all(eg <= bnd, axis=1)
ctl_fail = bool(np.all(np.any(en[lost_n] > bnd[lost_n], axis=1)))
ctl_pass = bool(np.all(ej <= bnd))
f1r = (lost_n.sum() >= (1 if SMOKE else 3) and ctl_fail and ctl_pass and bool(np.all(rel_g[lost_n] & ok_g[lost_n])))
R["f1r_gaps"] = ", ".join(f"{a} to {a + 14}" for a in F1R_A)
R["f1r_margin_m"], R["f1r_margin_deg"] = f"{M1r[0]:.2f}", f"{M1r[1]:.2f}"
R["f1r_n_lost"], R["f1r_n_reloc"] = int(lost_n.sum()), int((rel_g & lost_n).sum())
R["f1r_n_ok"] = int((rel_g & ok_g & lost_n).sum())
R["f1r_worst_excess_deg"] = f"{(eg - bnd)[lost_n, 1].max():.2f}" if lost_n.any() else "n/a"
R["f1r_loadavg"] = ", ".join(f"{x:.0f}" for x in os.getloadavg())
rows_ = "; ".join(f"{a}: lost {bool(l)} reloc {bool(r_)} gap {e[0]:.2f} m {e[1]:.2f} deg, bound {b[0]:.2f} m {b[1]:.2f} deg, "
                  f"no-gap {f[0]:.2f} m {f[1]:.2f} deg, no reloc {n[0]:.2f} m {n[1]:.2f} deg"
                  for a, l, r_, e, b, f, n in zip(F1R_A, lost_n, rel_g, eg, bnd, ef, en))
R.check(f"F1r{' (smoke)' if SMOKE else ''} (registered after the decision of 2026-12-20) relocalisation across "
        "held-out gaps in turns, within the no-gap error plus the run-to-run spread", f1r,
        f"margin {M1r[0]:.2f} m, {M1r[1]:.2f} deg; {int(lost_n.sum())} of {len(F1R_A)} gaps lost without "
        f"relocalisation; controls: no-reloc exceeds {ctl_fail}, jitter within {ctl_pass}; {rows_}")

# ---------------------------------------------------------------- W1
apart = {nm for nm, r_ in RES.items() if r_.get("pieces", 1) > 1}         # a run that ends in several pieces has to say so
R["n_said_apart"] = sum(any("pieces that no loop has joined" in w_ for w_ in RES[nm]["warnings"]) for nm in apart)
warn = sorted({w_ for nm, r_ in RES.items() for w_ in r_["warnings"] if not (nm in apart and "pieces that no loop has joined" in w_)} | {f"{x.category.__name__}: {x.message}" for x in WARN})
R.check("W1 no warnings", not warn and R.values["n_said_apart"] == len(apart),
        f"{len(warn)} distinct: {warn[:3]}; runs that end in several pieces and say so: {R.values['n_said_apart']} of {len(apart)}")
R["warnings"] = len(warn)
for k_, v_ in SC["k_full"]["timing"].items():
    R[f"ms_{k_}"] = f"{v_:.0f}"
R["ms_frame_full"] = f"{SC['k_full']['ms']:.0f}"
R["n_closures_k"], R["n_closures_e"] = len(stF["closures"]), len(RES["e_full"]["st"]["closures"])
if stF["closures"]:
    R["eg_sec_max"] = f"{max(c['sec'] for c in stF['closures']):.1f}"
    R["eg_jump_max"] = f"{max(c['jump'] for c in stF['closures']):.1f}"
    R["eg_nodes_last"], R["eg_edges_last"] = stF["closures"][-1]["n_nodes"], stF["closures"][-1]["n_edges"]

# ================================================================ figures and interactive data
xz = lambda T: (T[:, 0, 3], T[:, 2, 3])
Tf_ = RES["k_full"]["T"]
A_full = ev.align(TG[ix_full], Tf_, "se3")[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
ax[0].plot(*xz(TG[ix_full]), color=REF, lw=2.4, label="ground truth")
if not SMOKE:
    A_nl = ev.align(TG, RES["k_noloop"]["T"], "se3")[0]
    ax[0].plot(*xz(A_nl), color=C[1], ls="--", lw=1.2, label=f"no loop closing ({SC['k_noloop']['ate']:.1f} m)")
    ax[0].plot(*xz(ev.align(TG, o_k[k_med]["Tf"], "se3")[0]), color=C[2], ls=":", lw=1.4,
               label=f"ORB-SLAM3, loops on ({ok_ate[k_med]:.1f} m)")
ax[0].plot(*xz(A_full), color=C[0], lw=1.2, label=f"this chapter's system ({SC['k_full']['ate']:.1f} m)")
for c in stF["closures"]:
    p_ = A_full[[ix_full.index(ix_full[c["frame"]])], :3, 3][0]
    ax[0].plot(p_[0], p_[2], "o", color=C[0], ms=5, mfc="white")
ax[0].set(xlabel="x (m)", ylabel="z (m)", title="KITTI 00, SE(3) aligned; circles: loop closures", aspect="equal")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=2)
Ae_full = ev.align(TgE[okE], RES["e_full"]["T"][okE], "se3")[0]
ax[1].plot(TgE[okE, 0, 3], TgE[okE, 1, 3], color=REF, lw=2.2, label="Vicon")
ax[1].plot(Ae_full[:, 0, 3], Ae_full[:, 1, 3], color=C[0], lw=1.0, label=f"this chapter's system ({SC['e_full']['ate']:.3f} m)")
ax[1].set(xlabel="x (m)", ylabel="y (m)", title="EuRoC V2_01, SE(3) aligned", aspect="equal")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
R.fig(fig, "trajectories")

# error along the route, with the loop closures
fig, ax = plt.subplots(figsize=(9, 3.0))
e_full = ev.ate(TG[ix_full], A_full)[0]
ax.plot(ix_full, e_full, color=C[0], lw=1.1, label="this chapter's system")
if not SMOKE:
    ax.plot(range(len(TG)), ev.ate(TG, A_nl)[0], color=C[1], lw=1.1, ls="--", label="no loop closing")
for c in stF["closures"]:
    ax.axvline(ix_full[c["frame"]], color=REF, lw=0.6, ls=":")
ax.set(xlabel="frame", ylabel="position error after\nSE(3) alignment (m)")
ax.plot([], [], color=REF, lw=0.6, ls=":", label="loop closures")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
R.fig(fig, "error-along")

# covisibility and essential graph on the real run
Twk = stF["kf_Twc"]
A_k = ev.align(TG[kfr], Twk, "se3")[0]
P = A_k[:, :3, 3]
act = ~stF["culled"]
Cu = sp.triu(W, 1).tocoo()
# on the route the edges are too short to see, so they are drawn as the two halves of a matrix, keyframe against keyframe
hi_, lo_ = Cu.row, Cu.col                                                # row < col: above the diagonal
strong = Cu.data >= 100
tree = np.array([(max(i, p_), min(i, p_)) for i, p_ in enumerate(stF["parent"]) if p_ >= 0 and act[i]]).T
loops_ = np.array([(max(c["k"], c["l"]), min(c["k"], c["l"])) for c in stF["closures"]]).T
fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.2), layout="constrained")
mid = nkf // 3
for a_, box, ms in ((ax[0], (0, nkf), 1.2), (ax[1], (mid, mid + 40), 5)):
    keep = (Cu.data >= 15) & act[Cu.row] & act[Cu.col]
    a_.plot(Cu.col[keep], Cu.row[keep], "s", color=C[0], ms=ms, mew=0, label="covisibility, weight 15 or more")
    a_.plot(Cu.row[keep & strong], Cu.col[keep & strong], "s", color=C[2], ms=ms, mew=0, label="essential graph: weight 100 or more")
    a_.plot(tree[1], tree[0], ".", color=REF, ms=ms, mew=0, label="essential graph: spanning tree")
    if loops_.size:
        a_.plot(loops_[1], loops_[0], "o", color=C[1], ms=6, mfc="none", label="essential graph: loop edges")
    a_.set(xlabel="keyframe", xlim=(box[0] - 0.5, box[1] + 0.5), ylim=(box[1] + 0.5, box[0] - 0.5), aspect="equal")
ax[0].set(ylabel="keyframe", title="the whole run"); ax[1].set_title("forty keyframes in a row")
lg = fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
for h_ in lg.legend_handles:
    h_.set_markersize(6)
R.fig(fig, "covisibility")
if not SMOKE:
    # zoom on the last loop: which keyframes the correction moved, and by how much
    c = stF["closures"][-1]
    n = len(c["active"])
    mv = np.linalg.norm(c["after"] - c["before"], axis=1)
    fig, ax = plt.subplots(figsize=(7, 3.0))
    ax.plot(np.array(ix_full)[stF["kf_frame"][:n]], mv, color=C[0], lw=1.0)
    ax.set(xlabel="frame of the keyframe", ylabel="moved by the\ncorrection (m)",
           title=f"loop closure at frame {ix_full[c['frame']]} to frame {ix_full[c['frame_l']]}")
    R.fig(fig, "loop-moves")

# the induced loss
if not SMOKE:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    lo_, hi_ = 3480, 3640
    ax.plot(TG[lo_:hi_, 0, 3], TG[lo_:hi_, 2, 3], color=REF, lw=2.4, label="ground truth")
    for nm, colr, ls, lab in (("k_gap", C[0], "-", "with relocalisation"), ("k_gap_noreloc", C[1], "--", "without (chapter 12)")):
        ixg = np.array(RES[nm]["ix"])
        sel = (ixg >= lo_) & (ixg < hi_)
        a = list(ixg).index(3544)
        Tl = TG[3544] @ inv_T(RES[nm]["T"][a]) @ RES[nm]["T"][sel]          # anchored at the last frame before the gap
        ax.plot(Tl[:, 0, 3], Tl[:, 2, 3], color=colr, ls=ls, lw=1.4, label=lab)
    ax.plot(TG[GAP, 0, 3], TG[GAP, 2, 3], "x", color=REF, ms=4, label="dropped frames")
    ax.set(xlabel="x (m)", ylabel="z (m)", aspect="equal", xlim=(-55, 60))
    ax.legend(loc="upper right", fontsize=9)
    R.fig(fig, "gap")

# Sim(3) against SE(3)
fig, ax = plt.subplots(figsize=(5.5, 4.6))
for X_, colr, ls, lab in ((G, REF, "-", "truth"), (E, C[1], ":", "drifted"), (Xse3, C[3], "--", "SE(3) graph"),
                          (Xsim, C[0], "-", "Sim(3) graph")):
    A_ = ev.align(G, X_, "sim3")[0] if lab != "truth" else X_
    ax.plot(A_[:, 0, 3], A_[:, 2, 3], ls=ls, color=colr, lw=1.6 if lab == "truth" else 1.2, marker="o", ms=2, label=lab)
ax.set(xlabel="x (m)", ylabel="z (m)", aspect="equal", title="one loop, 1 % scale drift per keyframe")
ax.legend(loc="center", fontsize=8)
R.fig(fig, "sim3")

# interactive: trajectories of every configuration with the loop events
step = 10
xp = {"gt": {"x": np.round(TG[::step, 0, 3], 1).tolist(), "z": np.round(TG[::step, 2, 3], 1).tolist()}, "runs": {}}
labels = {"k_full": "full system", "k_nolba": "no local BA", "k_noloop": "no loop closing", "k_nocull": "no culling",
          "k_base": "chapter 12 (no loops, no culling)", "k_jitter": "full system from frame 1",
          "k_gap": "1.5 s gap, relocalisation", "k_gap_noreloc": "1.5 s gap, no relocalisation"}
for nm in labels:
    if nm in RES:
        ixr, A_ = np.array(RES[nm]["ix"]), RES[nm]["T"].copy()
        q_ = np.isfinite(A_).all((1, 2))                                     # the smoke's runs in pieces have frames without a pose
        A_[q_] = ev.align(TG[ixr[q_]], A_[q_], "se3")[0]
        keep = np.flatnonzero((ixr % step == 0) & q_)
        st_ = RES[nm]["st"]
        xp["runs"][labels[nm]] = {"x": np.round(A_[keep, 0, 3], 1).tolist(), "z": np.round(A_[keep, 2, 3], 1).tolist(),
                                  "ate": round(SC[nm]["ate"], 2), "terr": round(SC[nm]["terr"], 2),
                                  "loops": [[round(float(A_[c["frame"], 0, 3]), 1), round(float(A_[c["frame"], 2, 3]), 1),
                                             int(ixr[c["frame"]]), int(ixr[c["frame_l"]])] for c in st_["closures"]]}
if not SMOKE:
    xp["runs"]["ORB-SLAM3, loops on"] = {"x": np.round(ev.align(TG, o_k[k_med]["Tf"], "se3")[0][::step, 0, 3], 1).tolist(),
                                         "z": np.round(ev.align(TG, o_k[k_med]["Tf"], "se3")[0][::step, 2, 3], 1).tolist(),
                                         "ate": round(ok_ate[k_med], 2), "terr": round(ok_terr[k_med], 2), "loops": []}
R.data("ablation", xp)
fig, axs = plt.subplots(3, 3, figsize=(10, 9.6), sharex=True, sharey=True, layout="constrained")
frames_of = {labels[nm]: np.intersect1d(np.arange(0, len(TG), step), np.array(RES[nm]["ix"])[np.isfinite(RES[nm]["T"]).all((1, 2))])
             for nm in labels if nm in RES}
gx, gz = np.array(xp["gt"]["x"]), np.array(xp["gt"]["z"])
for a_, (lab, rr) in zip(axs.ravel(), xp["runs"].items()):
    k_ = frames_of.get(lab, np.arange(0, len(TG), step)) // step
    a_.plot(gx, gz, color="#bbbbbb", lw=2.5)
    a_.plot(gx[k_] + 10 * (np.array(rr["x"]) - gx[k_]), gz[k_] + 10 * (np.array(rr["z"]) - gz[k_]), color=C[0], lw=1.2)
    at = [k_[np.argmin(np.abs(k_ * step - q[2]))] for q in rr["loops"]]
    a_.plot(gx[at], gz[at], "o", color=C[1], ms=4)
    a_.set_title(f"{lab}\nATE {rr['ate']:.2f} m" + (f", {len(at)} loops" if lab in frames_of else ""))
    a_.set_aspect("equal"); a_.set_xticks([-200, 0, 200])
for a_ in axs[:, 0]:
    a_.set_ylabel("z (m)")
for a_ in axs[2]:
    a_.set_xlabel("x (m)")
R.fig(fig, "ablation-static")

# video: the map growing and the loops correcting it
snaps = stF["snaps"]
if snaps and not SMOKE:
    from matplotlib.animation import FFMpegWriter
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    Rg, tg_ = ev.align(TG[kfr], Twk, "se3")[1][1:]                       # one fixed frame for every snapshot
    wr = FFMpegWriter(fps=15, bitrate=900)
    with wr.saving(fig, str(R.out("media") / "map-growing.mp4"), dpi=90):
        for fi, Pk, actk, ncl in snaps:
            ax.cla()
            ax.plot(TG[:, 0, 3], TG[:, 2, 3], color="#cccccc", lw=1.0)
            Q = Pk @ Rg.T + tg_
            ax.plot(Q[actk, 0], Q[actk, 2], ".", color=C[0], ms=2)
            ax.plot(Q[-1, 0], Q[-1, 2], "o", color=C[1], ms=5)
            ax.set(xlim=(-320, 320), ylim=(-120, 520), aspect="equal", xlabel="x (m)", ylabel="z (m)",
                   title=f"frame {ix_full[fi] if fi < len(ix_full) else fi}: {actk.sum()} keyframes, {ncl} loops closed")
            wr.grab_frame()
    plt.close(fig)

# data for exercise.py: one real loop (keyframe poses before, neighbours, edges, the measurement, the result) and the
# culling inputs of one keyframe
if stF["closures"]:
    c = stF["closures"][-1]
    inp = c["inputs"]
    R.data("ex_loop", dict(Twc=np.round(inp["Twc"], 9).tolist(), edges=[list(map(int, e)) for e in inp["edges"]],
                           loops=[[int(i), int(j), np.round(Z, 9).tolist()] for i, j, Z in inp["loops"]],
                           nb=[int(x) for x in inp["nb"]], k=int(c["k"]), l=int(c["l"]), depth=float(inp["depth"]),
                           T_k_new=np.round(inp["T_k_new"], 9).tolist(), active=c["active"].astype(int).tolist(),
                           kf_frames=[int(x) for x in kfr[:len(c["active"])]]))
    R["ex_loop_ate"] = f"{sweep_rows[-1]['theta100']:.3f}"
# the jump run of the call site (full run only; values, no check): its first two closures, as the log prints them
if not SMOKE:
    for i_, c in enumerate(RES["k_jump"]["st"]["closures"][:2], 1):
        R[f"jump_c{i_}_k"], R[f"jump_c{i_}_frame"], R[f"jump_c{i_}_l"], R[f"jump_c{i_}_frame_l"] = c["k"], c["frame"], c["l"], c["frame_l"]
        R[f"jump_c{i_}_inliers"], R[f"jump_c{i_}_m"], R[f"jump_c{i_}_edges"] = c["inliers"], f"{c['jump']:.2f}", c["n_edges"]
        R[f"jump_c{i_}_cm"], R[f"jump_c{i_}_sec"], R[f"jump_c{i_}_kitti"] = f"{100 * c['jump']:.0f}", f"{c['sec']:.1f}", JUMP[c["frame"]]
    R["jump_c12_frames"] = R.values["jump_c2_frame"] - R.values["jump_c1_frame"]
    R["jump_c1_m0"] = f"{float(R.values['jump_c1_m']):.0f}"
    R["jump_n_frames"] = len(JUMP)
    c_ = RES["k_jump"]["st"]["closures"][0]                     # L1's first-smoke bug: rows read as KITTI frames
    R["jump_c1_rows_m"] = f"{np.linalg.norm(TG[c_['frame'], :3, 3] - TG[c_['frame_l'], :3, 3]):.0f}"
    R["jump_c1_frames_m"] = f"{np.linalg.norm(TG[JUMP[c_['frame']], :3, 3] - TG[JUMP[c_['frame_l']], :3, 3]):.1f}"

# relocalisation at revisits (F1r2, F1r3) and the descriptor test: values only, read from the files written by the
# scripts that measured them (gapL.py, f1r2.py, f1r3.py, diag_reloc.py; ledger.md has their runs)
DATA = HERE / "data"
for tag, fn in (("gapL", "gapL.json"), ("gapL00", "gapL00.json")):
    d_ = json.loads((DATA / fn).read_text())
    res_ = json.loads(d_["res"]) if isinstance(d_["res"], str) else d_["res"]
    Ls = int(d_["L_star"])
    R[f"{tag}_L"], R[f"{tag}_n_places"] = Ls, len(res_)
    R[f"{tag}_n_held15"] = sum(not x["lost"] for r_ in res_ for x in r_["rows"] if x["L"] == 15)
    R[f"{tag}_max_matches"] = max(x["max_matches"] for r_ in res_ for x in r_["rows"] if x["L"] == Ls)
for tag in ("f1r2", "f1r3"):
    d_ = json.loads((DATA / f"{tag}.json").read_text())
    e_ = np.array([r_["e_c"] for r_ in d_["rows"] if r_["reloc"]])
    R[f"{tag}_L"], R[f"{tag}_n_gaps"], R[f"{tag}_n_lost"] = d_["L"], d_["n_revisit_gaps"], d_["n_lost"]
    R[f"{tag}_n_reloc"], R[f"{tag}_n_pass"], R[f"{tag}_n_fail"] = d_["n_reloc"], d_["n_pass"], d_["n_revisit_gaps"] - d_["n_pass"]
    R[f"{tag}_e_m_min"], R[f"{tag}_e_m_max"] = f"{e_[:, 0].min():.2f}", f"{e_[:, 0].max():.2f}"
    R[f"{tag}_e_deg_min"], R[f"{tag}_e_deg_max"] = f"{e_[:, 1].min():.2f}", f"{e_[:, 1].max():.2f}"
    R[f"{tag}_bound_m"], R[f"{tag}_bound_deg"] = f"{d_['bound'][0]:.2f}", f"{d_['bound'][1]:.2f}"
    for i_, r_ in enumerate([r_ for r_ in d_["rows"] if r_["lost_noreloc"] and not r_["reloc"]], 1):
        sh = d_["shadow"][f"{r_['seq']}/{r_['gap']}"]
        R[f"{tag}_fail{i_}_matches"], R[f"{tag}_fail{i_}_bow_rank"] = sh["matches"], sh["bow_rank"] + 1
for tag, fn in (("dg_old", "diag_reloc_overwrite.json"), ("dg_new", "diag_reloc.json")):
    for r_ in json.loads((DATA / fn).read_text()):
        key = f"{tag}_{r_['seq']}_{r_['t']}"
        R[f"{key}_now"], R[f"{key}_created"], R[f"{key}_raw"] = r_["matches_now"], r_["matches_created"], r_["raw"]

R["ex_hand_p1"], R["ex_hand_p3"], R["ex_hand_point"] = f"{X4[1, 0, 3]:.4f}", f"{X4[3, 0, 3]:.4f}", f"{p31:.4f}"
if not SMOKE:
    R.add_diagnostic("damping_effects")            # what that damping changed in this chapter's own results (not a check)
    R.add_diagnostic("loop_damping")               # how much damping a loop correction can start with (loop_damping.py, not a check here)
    R.add_diagnostic("ablation_starts")            # the ablation from eight start frames each (not a check)
    R.add_diagnostic("loop_weight")                # the one bent map among those runs (not a check)
    R.add_diagnostic("loop_units")                 # both weights of the rotations from eight starts, KITTI and EuRoC (not a check)
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
R.write()
