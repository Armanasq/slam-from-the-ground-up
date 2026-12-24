"""Chapter 17 lab: chapter 16's keyframe SLAM system (milestone M2) on a clock. The timer and its resolution, the
exclusive per-stage profile of the system on KITTI 00, a bounded frame queue replayed in real time by a camera thread,
local mapping as a second thread in virtual time with ORB-SLAM3's back-pressure, a budget met by changing one
parameter at a time, and dense against sparse solves of a pose graph against its size.

Pre-registration, written 2026-12-19 before the first run of this script.
Seen before this was written (scratch probes): the profiler on KITTI 00 frames 0 to 59 (61 ms per frame on average,
22 ms for a frame without a keyframe and 134 ms with one, 99th percentile 240 ms, the stages summing to the wall time
with a difference of 0.0 s); the unit tests of tests/test_profile.py. An earlier threaded version of the system (two
real Python threads sharing the map under one lock) ran once on 60 frames; it was cut, see the chapter text.

Changed after the first smoke run, which passed, and before any full run: the smoke's sweep ran its seven
configurations in parallel and the base configuration took 1.66 times as long per frame there as alone, so the budget
is now judged on times measured alone, one configuration at a time, on frames 0 to 599 (the replays' frames; no loop
closes there), and the parallel runs give only the accuracy over the full sequence. The virtual-time runs moved out
of the parallel batch for the same reason, and the replays went from 1000 to 600 frames to keep the run near 20 min.

Every process runs numpy, OpenBLAS and OpenCV on one thread (set below), so a time is the time of one core.

Answerability. Other jobs run on this machine (load average about 3 on 32 cores when this was written), so every
timing result is stored with os.getloadavg(). Times can vary from run to run by tens of percent under load and are
reported, not checked against tight bounds. The checks below rest on sums, counts and orderings whose truth does not
depend on load. Accuracy differences between configurations use chapter 16's resolution rule: a difference is resolved
when it exceeds max(1.0 m, 2 |base - jitter|) in ATE and max(0.2 points, 2 |base - jitter|) in segment error, where
`jitter` is the base configuration started at frame 1.

The stated budget (written before any sweep result): on one core, at KITTI's frame rate, the system (every stage in
one thread) takes at most 50 ms per frame on average and at most 100 ms (one frame period) at the 99th percentile,
over frames 0 to 599.

Checks:
  R1  the clock: time.get_clock_info("perf_counter").resolution <= the smallest step a busy loop sees <= 1 us
  R2  the calibrated busy loop: 50 frames of nested stages that spin 3 ms (outer, with 2 ms of it inside an inner
      stage): every measured stage time >= its spin, every frame's stages sum to its wall time within 2 declared
      resolutions, and the smallest overshoot over the 50 frames <= 50 us for both stages
  H1  KITTI 00 frame counts: image_0 files = image_1 files = times.txt rows = poses rows = 4541
  P1  the profile of the M2 system: in every frame, |sum of stages - wall| <= 2 declared resolutions, and the wall time
      measured by an independent outer clock read is >= the profiler's wall in every frame, by a median <= 20 us
  Q1  the queue model, unbounded, on the measured service times at KITTI's timestamps: equals Lindley's recursion
      to 1e-12 s
  Q2  the queue model with a bound, Poisson arrivals and exponential service (rho 0.9, room for 4): the share
      discarded is within 0.01 of the M/M/1/K blocking probability
  D1  the real-time replay (camera thread, keep-last queue of depth 1, speeds 1 and 3): tracked + dropped = sent,
      and the gaps in the tracked sequence numbers count exactly the frames the producer dropped
  D2  the same replays: the queue model, fed the replay's own send times and service times, gives the same dropped
      frames as the threads, to within 1 % of the frames
  D3  the failure: at speed 3 the tracker's output has one pose per tracked frame and nothing marks a gap; with at
      least 5 % of frames dropped, the ATE of the output read as one pose per frame is at least 5 times the ATE with
      the sequence numbers
  T1  local mapping in virtual time (mapping 1, 2, 4 times slower): the schedule equals Lindley's recursion on the
      accepted keyframes to 1e-12 s; offered = made + refused; every keyframe's latency <= (3 + 1) times the largest
      mapping time (the back-pressure bound, eq-rt-bound)
  S1  pose graph of KITTI 00 at 5 sizes: the information matrix has exactly 36 (n + 2 e) structural nonzeros (n free
      poses, e distinct pairs of free poses joined by a factor); log-log slope of the dense Cholesky solve >= 2, of
      the sparse solve <= 1.5, dense / sparse >= 10 at the largest size
  W1  no warnings in any run
Smoke run: the same code with KITTI 00 frames 0 to 199 for the profile and the sweep, 0 to 149 for the replays, the
timing and the virtual-time runs, and pose graphs of 3 sizes. Its pass criteria, also written before running: R1, R2, H1, P1,
Q1, Q2, D1, D2, T1, S1's count, W1 (D3 needs the full run's drops; the slopes need the full sizes).
Run: python chapters/17-real-time/validate.py [--smoke]
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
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
from slamkit import datasets, opt, place, profile, system
from slamkit import camera as cam
from slamkit import eval as ev

cv2.setNumThreads(1)
t_start = time.time()
R = Results(__file__)
log = lambda s: print(f"[{time.time() - t_start:6.0f} s] {s}", flush=True)
CACHE = Path(os.environ["SLAM_EXTRA"]) / "ch16_cache"
KD = datasets.kitti_dir("00")
CAL = datasets.kitti_calib("00")
K = CAL["P0"][:, :3]
F_PX, B_M = cam.stereo_from_P(CAL["P0"], CAL["P1"])
TG = datasets.kitti_poses("00")
TT = datasets.kitti_times("00")
RES = time.get_clock_info("perf_counter").resolution
N_P = 200 if SMOKE else len(TG)            # profile and sweep: frames 0 .. N_P - 1
N_R = 150 if SMOKE else 600                # replays, budget timing and virtual-time runs: frames 0 .. N_R - 1
LOADS = {}
WARN = []


def load_avg(tag):
    LOADS[tag] = [round(x, 2) for x in os.getloadavg()]
    return LOADS[tag]


def load(k):
    return (cv2.imread(str(KD / "image_0" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE),
            cv2.imread(str(KD / "image_1" / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE))


def vocabulary(name="euroc"):
    """Chapter 16's vocabulary from its cache (built by chapters/16-keyframe-slam/validate.py)."""
    z = np.load(CACHE / f"voc_{name}.npz", allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children = [np.array(c[1:], int) for c in z["children"]]
    v.W = len(v.idf)
    return v


VOC = vocabulary()


def score(ix, T):
    """ATE after SE(3) alignment (m) and KITTI segment error (%) of a run over frames ix."""
    Tg = TG[ix]
    rows = ev.kitti_segment_errors(Tg, T)
    return float(ev.ate(Tg, ev.align(Tg, T, "se3")[0])[1]), float(100 * rows[:, 2].mean()) if len(rows) else np.nan


def caught(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, sorted({f"{x.category.__name__}: {x.message}" for x in w})


# ================================================================ R1, R2: the clock
step = profile.clock_step()
R.check("R1 clock resolution", RES <= step <= 1e-6,
        f"declared {RES:.0e} s, smallest step seen by a busy loop {step * 1e9:.0f} ns")
R["res_declared_ns"], R["res_step_ns"] = f"{RES * 1e9:.0f}", f"{step * 1e9:.0f}"
R["clock_impl"] = time.get_clock_info("perf_counter").implementation
ovh = profile.timer_overhead()
R["stage_overhead_us"] = f"{ovh * 1e6:.2f}"

pb = profile.Profiler()
for _ in range(50):
    with pb.frame():
        with pb.stage("outer"):
            profile.busy(0.0005)
            with pb.stage("inner"):
                profile.busy(0.002)
            profile.busy(0.0005)
tb = pb.table()
sums = tb["outer"] + tb["inner"] + tb["other"]
ov_o, ov_i = tb["outer"] - 0.001, tb["inner"] - 0.002
r2 = (ov_o.min() >= 0 and ov_i.min() >= 0 and np.abs(sums - tb["wall"]).max() <= 2 * RES
      and ov_o.min() <= 50e-6 and ov_i.min() <= 50e-6)
R.check("R2 calibrated busy loop", r2,
        f"overshoot outer min {ov_o.min() * 1e6:.1f} us median {np.median(ov_o) * 1e6:.1f} us, inner min "
        f"{ov_i.min() * 1e6:.1f} us median {np.median(ov_i) * 1e6:.1f} us, |sum - wall| max "
        f"{np.abs(sums - tb['wall']).max():.1e} s, load {load_avg('r2')}")
R["r2_over_outer_us"], R["r2_over_inner_us"] = f"{np.median(ov_o) * 1e6:.1f}", f"{np.median(ov_i) * 1e6:.1f}"

# ================================================================ H1: the dataset's clock
counts = [len(list((KD / "image_0").glob("*.png"))), len(list((KD / "image_1").glob("*.png"))), len(TT), len(TG)]
R.check("H1 KITTI 00 frame counts", counts == [4541] * 4, f"image_0, image_1, times, poses: {counts}")
period = (TT[-1] - TT[0]) / (len(TT) - 1)
R["n_frames"], R["dur_s"], R["period_ms"] = len(TT), f"{TT[-1] - TT[0]:.2f}", f"{1000 * period:.2f}"
R["rate_hz"], R["dt_min_ms"], R["dt_max_ms"] = f"{1 / period:.2f}", f"{1000 * np.diff(TT).min():.1f}", f"{1000 * np.diff(TT).max():.1f}"

# ================================================================ P1: the profile of the M2 system, alone
log(f"profile: KITTI 00 frames 0 to {N_P - 1}, load {load_avg('profile_before')}")


def run_profile():
    prof = profile.instrument(profile.Profiler())
    slam = system.KeyframeSLAM(K, B_M, VOC)
    outer = []
    try:
        for k in range(N_P):
            imL, imR = load(k)
            t0 = time.perf_counter()
            with prof.frame(k=k):
                slam.step(imL, imR)
            outer.append(time.perf_counter() - t0)
    finally:
        prof.unwrap()
    return prof, slam, np.array(outer)


(prof, slam_p, outer), w = caught(run_profile)
WARN += w
tab = prof.table()
wall = tab.pop("wall")
tab.pop("k", None)
stages = list(profile.STAGES) + ["other"]
ssum = sum(tab.get(s, np.zeros_like(wall)) for s in stages)
extra = sorted(set(tab) - set(stages))
d_out = outer - wall
R.check("P1 stages sum to the wall time", np.abs(ssum - wall).max() <= 2 * RES and not extra and d_out.min() >= 0
        and np.median(d_out) <= 20e-6,
        f"{len(wall)} frames, |sum - wall| max {np.abs(ssum - wall).max():.1e} s; outer - wall min "
        f"{d_out.min() * 1e6:.1f} us, median {np.median(d_out) * 1e6:.1f} us, max {d_out.max() * 1e6:.0f} us"
        + (f"; unknown stages {extra}" if extra else ""))
R["p1_sum_err"], R["p1_outer_med_us"] = f"{np.abs(ssum - wall).max():.3g}", f"{np.median(d_out) * 1e6:.1f}"
R["p1_outer_max_us"] = f"{d_out.max() * 1e6:.0f}"
R["load_profile"] = ", ".join(map(str, load_avg("profile_after")))
st_p = slam_p.stats()
isk = st_p["keyframe"].astype(bool)
R["p_frames"], R["p_kf"], R["p_kf_share"] = N_P, int(isk.sum()), f"{100 * isk.mean():.0f}"
R["p_loops"] = len(st_p["closures"])
ms = lambda x: f"{1000 * x:.1f}"
R["p_mean_ms"], R["p_kf_ms"], R["p_nokf_ms"] = ms(wall.mean()), ms(wall[isk].mean()), ms(wall[~isk].mean())
for q in (50, 90, 99):
    R[f"p_p{q}_ms"] = ms(np.percentile(wall, q))
R["p_max_ms"] = ms(wall.max())
R["p_util"] = f"{wall.mean() / period:.2f}"
R["p_over_period"] = int((wall > period).sum())
R["p_over_2period"] = int((wall > 2 * period).sum())
shares = {s: tab.get(s, np.zeros_like(wall)).sum() / wall.sum() for s in stages}
for s in stages:
    v = tab.get(s, np.zeros_like(wall))
    R[f"st_{s}_ms"] = f"{1000 * v.mean():.2f}"
    R[f"st_{s}_kf_ms"] = f"{1000 * v[isk].mean():.2f}"
    R[f"st_{s}_pct"] = f"{100 * shares[s]:.1f}"
top = max(shares, key=shares.get)
R["top_stage"], R["top_stage_pct"] = top, f"{100 * shares[top]:.0f}"
top_kf = max(stages, key=lambda s: tab.get(s, np.zeros_like(wall))[isk].mean())
R["top_kf_stage"] = top_kf
R["p_track_thread_ms"] = ms((tab["features"] + tab["track"] + tab.get("relocalise", 0 * wall))[~isk].mean())
p_ate, p_terr = score(np.arange(N_P), slam_p.trajectory())
R["p_ate"], R["p_terr"] = f"{p_ate:.2f}", f"{p_terr:.2f}"
n_st = np.array([r.get("n_stages", 0) for r in prof.rows["main"]])
R["p_stages_per_frame"], R["p_overhead_pct"] = f"{n_st.mean():.0f}", f"{100 * ovh * n_st.mean() / wall.mean():.2f}"
log(f"profile done: {1000 * wall.mean():.1f} ms per frame, ATE {p_ate:.2f} m")

# ================================================================ Q1, Q2: the queue model against independent answers
svc = wall[:N_R]
arr = (TT[:N_R] - TT[0])
_, fin_m, drop_m = profile.simulate_queue(arr, svc)
lind, f_ = [], -np.inf
for a_, s_ in zip(arr, svc):
    f_ = max(a_, f_) + s_
    lind.append(f_)
q1 = np.abs(fin_m - lind).max()
R.check("Q1 unbounded queue equals Lindley's recursion", q1 <= 1e-12 and not drop_m.any(),
        f"{N_R} frames, largest difference {q1:.1e} s")
rng = np.random.default_rng(0)
nq, rho, dq = 200_000, 0.9, 3
_, _, dropq = profile.simulate_queue(np.cumsum(rng.exponential(1.0, nq)), rng.exponential(rho, nq), dq, "drop_newest")
Kq = dq + 1
pblock = (1 - rho) * rho ** Kq / (1 - rho ** (Kq + 1))
R.check("Q2 bounded queue matches M/M/1/K", abs(dropq.mean() - pblock) <= 0.01,
        f"discarded {dropq.mean():.4f}, formula {pblock:.4f}")
R["q2_sim"], R["q2_formula"] = f"{dropq.mean():.4f}", f"{pblock:.4f}"
# predictions for the replays, from the profile's service times
for sp_ in (1, 3):
    _, f1, d1 = profile.simulate_queue(arr / sp_, svc, 1)
    R[f"pred_drop_s{sp_}"] = int(d1.sum())
    R[f"pred_lat_s{sp_}_ms"] = ms(np.nanmax(f1 - arr / sp_))
_, f_u, _ = profile.simulate_queue(arr / 3, svc)
R["pred_unb_s3_lat_end_s"] = f"{f_u[-1] - arr[-1] / 3:.1f}"

# ================================================================ D1-D3: the replay with a real camera thread
replays = {}
for name, speed, depth in (("s1", 1.0, 1), ("s3", 3.0, 1), ("s3u", 3.0, None)):
    log(f"replay {name}: {N_R} frames at {speed}x, depth {depth}, load {load_avg('replay_' + name)}")
    slam = system.KeyframeSLAM(K, B_M, VOC)
    out, w = caught(lambda: profile.run_realtime(slam, load, N_R, TT[:N_R], depth=depth, speed=speed))
    WARN += w
    out["T"] = slam.trajectory()
    out["load"] = load_avg("replay_" + name + "_after")
    replays[name] = out
d1_ok, d2_ok, d2_txt = True, True, []
for name in ("s1", "s3"):
    o = replays[name]
    gaps, _ = profile.seq_gaps(np.r_[-1, o["seq"], N_R])
    ok = len(o["seq"]) + len(o["dropped"]) == N_R and gaps == len(o["dropped"]) and np.all(np.diff(o["seq"]) > 0)
    d1_ok &= bool(ok)
    service = np.zeros(N_R)
    service[o["seq"]] = o["finish"] - o["start"]
    _, _, dm = profile.simulate_queue(o["sent"], service, 1)
    real = np.zeros(N_R, bool)
    real[o["dropped"]] = True
    mism = int((dm != real).sum())
    d2_ok &= mism <= 0.01 * N_R
    d2_txt.append(f"{name}: {mism} frames differ")
    o["mism"] = mism
    ix = o["seq"]
    a_ok = score(ix, o["T"])[0]
    a_naive = float(ev.ate(TG[:len(ix)], ev.align(TG[:len(ix)], o["T"], "se3")[0])[1])
    o["ate"], o["ate_naive"] = a_ok, a_naive
    R[f"r_{name}_drop"], R[f"r_{name}_tracked"] = len(o["dropped"]), len(ix)
    R[f"r_{name}_drop_pct"] = f"{100 * len(o['dropped']) / N_R:.1f}"
    R[f"r_{name}_ate"], R[f"r_{name}_ate_naive"] = f"{a_ok:.2f}", f"{a_naive:.1f}"
    R[f"r_{name}_lat_med_ms"] = ms(np.median(o["finish"] - o["sent"][ix]))
    R[f"r_{name}_lat_max_ms"] = ms(np.max(o["finish"] - o["sent"][ix]))
    R[f"r_{name}_svc_ms"] = ms(np.mean(o["finish"] - o["start"]))
    R[f"r_{name}_maxgap"] = int(np.diff(np.r_[-1, ix]).max() - 1)
    R[f"r_{name}_load"] = ", ".join(map(str, o["load"]))
R.check("D1 replay counts", d1_ok, ", ".join(f"{n}: tracked {len(replays[n]['seq'])} + dropped "
                                                f"{len(replays[n]['dropped'])} of {N_R}" for n in ("s1", "s3")))
R.check("D2 queue model reproduces the threads' drops", d2_ok, "; ".join(d2_txt))
u = replays["s3u"]
R["r_s3u_lat_end_s"] = f"{u['finish'][-1] - u['sent'][-1]:.1f}"
R["r_s3u_wall_s"], R["r_s3u_ate"] = f"{u['wall']:.0f}", f"{score(u['seq'], u['T'])[0]:.2f}"
R["r_s3u_tracked"] = len(u["seq"])
s3 = replays["s3"]
if not SMOKE:
    frac = len(s3["dropped"]) / N_R
    R.check("D3 dropped frames are silent", len(s3["T"]) == len(s3["seq"]) and frac >= 0.05
            and s3["ate_naive"] >= 5 * s3["ate"],
            f"{100 * frac:.1f} % dropped; ATE read per frame {s3['ate_naive']:.1f} m, with sequence numbers "
            f"{s3['ate']:.2f} m")
# a full-rate reference for the replays: the profile's run over the same frames
R["r_ref_ate"] = f"{score(np.arange(N_R), slam_p.trajectory()[:N_R])[0]:.2f}" if N_P >= N_R else "n/a"

# ================================================================ the sweep and the virtual-time runs, in parallel
S = system.Settings
SWEEP = {"base": S(), "n1000": S(n=1000), "n500": S(n=500), "win5": S(window=5), "win3": S(window=3),
         "rule05": S(rule=("ratio", 0.5)), "jitter": S()}
SLOW = (1.0, 2.0, 4.0)


def job(item):
    name, kind, arg = item
    n_fr = N_R if kind == "time" else N_P
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    def go():
        if kind in ("sweep", "time"):
            ix = np.arange(1 if name == "jitter" else 0, n_fr)
            slam = system.KeyframeSLAM(K, B_M, VOC, arg)
            t = []
            for k in ix:
                imL, imR = load(k)
                t0 = time.perf_counter()
                slam.step(imL, imR)
                t.append(time.perf_counter() - t0)
            return dict(ix=ix, T=slam.trajectory(), t=np.array(t), kf=len(slam.kfT),
                        loops=len(getattr(slam, "closures", [])))
        slam = profile.TwoThreadModel(K, B_M, VOC, period=period, slow=arg)
        for k in range(N_R):
            slam.step(*load(k))
        q = slam.kq
        return dict(ix=np.arange(N_R), T=slam.trajectory(), arrive=np.array(q.arrive), start=np.array(q.start),
                    finish=np.array(q.finish), refused=list(q.refused), offered=slam.kf_offered,
                    made=len(slam.kf_made_frame), ft=slam.frame_times())

    l0 = os.getloadavg()
    out, w = caught(go)
    out["warnings"], out["load"] = w, [round(x, 2) for x in (*l0, *os.getloadavg())]
    return name, out


# timing: one configuration at a time in this process, alone on the frames of the replays
TIMED = {}
for n, c in SWEEP.items():
    if n == "jitter":
        continue
    log(f"timing {n} alone on frames 0 to {N_R - 1}, load {load_avg('time_' + n)}")
    TIMED[n] = job((n, "time", c))[1]
for s in SLOW:
    log(f"virtual-time two-thread model, mapping x{s:.0f}, load {load_avg(f'model_{s:.0f}')}")
    k_, o_ = job((f"slow{int(s)}", "model", s))
    TIMED[k_] = o_
# accuracy: every configuration over all of the profile's frames, in parallel (their times are not used)
items = [(n, "sweep", c) for n, c in SWEEP.items()]
log(f"sweep for accuracy: {len(items)} processes, load {load_avg('pool_before')}")
with mp.get_context("fork").Pool(min(len(items), int(os.environ.get("SLAM_PROCS", len(items))))) as pool:
    RUNS = dict(pool.map(job, items))
load_avg("pool_after")
log("pool done")
for n, o in list(RUNS.items()) + list(TIMED.items()):
    WARN += o["warnings"]
RUNS.update({k: v for k, v in TIMED.items() if k.startswith("slow")})

sw = {}
for n in SWEEP:
    o = RUNS[n]
    a_, t_ = score(o["ix"], o["T"])
    tt = TIMED.get(n, o)["t"]
    sw[n] = dict(ate=a_, terr=t_, mean=tt.mean(), p99=np.percentile(tt, 99), kf=o["kf"], loops=o["loops"],
                 pool_mean=o["t"].mean())
    sw[n]["meets"] = sw[n]["mean"] <= 0.050 and sw[n]["p99"] <= 0.100
    R[f"sw_{n}_ate"], R[f"sw_{n}_terr"] = f"{a_:.2f}", f"{t_:.2f}"
    R[f"sw_{n}_ms"], R[f"sw_{n}_p99"] = ms(sw[n]["mean"]), ms(sw[n]["p99"])
    R[f"sw_{n}_kf"], R[f"sw_{n}_loops"] = o["kf"], o["loops"]
    if n in TIMED:                       # reported, not part of the budget (2026-12-22): the drops a keep-last queue of
        R[f"sw_{n}_drop"] = int(profile.simulate_queue(arr, tt, 1)[2].sum())   # depth 1 makes with these service times
        R[f"sw_{n}_over2"] = int((tt > 2 * period).sum())
    R[f"sw_{n}_meets"] = "yes" if sw[n]["meets"] else "no"
    R[f"sw_{n}_load"] = ", ".join(map(str, TIMED.get(n, o)["load"][:3]))
fl_a = max(1.0, 2 * abs(sw["base"]["ate"] - sw["jitter"]["ate"]))
fl_t = max(0.2, 2 * abs(sw["base"]["terr"] - sw["jitter"]["terr"]))
R["floor_ate"], R["floor_terr"] = f"{fl_a:.2f}", f"{fl_t:.2f}"
for n in SWEEP:
    da, dt = sw[n]["ate"] - sw["base"]["ate"], sw[n]["terr"] - sw["base"]["terr"]
    R[f"sw_{n}_date"], R[f"sw_{n}_dterr"] = f"{da:+.2f}", f"{dt:+.2f}"
    R[f"sw_{n}_res"] = "resolved" if (abs(da) > fl_a or abs(dt) > fl_t) else "unresolved"
R["sw_pool_vs_alone"] = f"{sw['base']['pool_mean'] / wall.mean():.2f}"
R["sw_time_alone_vs_profile"] = f"{sw['base']['mean'] / wall[:N_R].mean():.2f}"

t1_ok, t1_txt = True, []
for s in SLOW:
    n = f"slow{int(s)}"
    o = RUNS[n]
    svc_k = o["finish"] - o["start"]
    lind, f_ = [], -np.inf
    for a_, s_ in zip(o["arrive"], svc_k):
        f_ = max(a_, f_) + s_
        lind.append(f_)
    lat = o["finish"] - o["arrive"]
    ok = (np.abs(np.array(lind) - o["finish"]).max() <= 1e-12 and o["offered"] == o["made"] + len(o["refused"])
          and lat.max() <= 4 * svc_k.max() + 1e-12)
    t1_ok &= bool(ok)
    t1_txt.append(f"x{s:.0f}: {o['made']} made, {len(o['refused'])} refused, latency max {lat.max():.2f} s "
                  f"(bound {4 * svc_k.max():.2f} s)")
    a_, _ = score(o["ix"], o["T"])
    R[f"m_{n}_made"], R[f"m_{n}_refused"], R[f"m_{n}_ate"] = o["made"], len(o["refused"]), f"{a_:.2f}"
    R[f"m_{n}_lat_med"], R[f"m_{n}_lat_max"] = f"{np.median(lat):.2f}", f"{lat.max():.2f}"
    R[f"m_{n}_svc_ms"] = ms(svc_k.mean())
    R[f"m_{n}_util"] = f"{svc_k.sum() / (N_R * period):.2f}"
    ft = o["ft"]
    R[f"m_{n}_track_lat_ms"] = ms(np.percentile(ft[:, 2] - ft[:, 0], 99))
R.check("T1 local mapping in virtual time", t1_ok, "; ".join(t1_txt))

# ================================================================ S1: dense against sparse, pose graph of KITTI 00
SIZES = [75, 150, 300] if SMOKE else [75, 150, 300, 600, 1200]


def best(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return min(t)


tim, s1_cnt = [], True
for n in SIZES:
    g = opt.kitti_pose_graph(TG[: 3 * n], stride=3)
    pgp = opt.PoseGraph(n, g["factors"], fixed=[0])
    J = pgp.jacobian(g["X0"])
    r = pgp.residual(g["X0"]).ravel()
    H, b = (J.T @ J).tocsc(), -(J.T @ r)
    Jp = J.copy()
    Jp.data[:] = 1.0
    nnz = (Jp.T @ Jp).nnz
    pairs = {(min(i, j), max(i, j)) for i, j, _, _ in g["factors"] if i != j and i != 0 and j != 0}
    s1_cnt &= nnz == 36 * ((n - 1) + 2 * len(pairs))
    Hd = H.toarray()
    rep = 3 if n <= 300 else 1
    ts = best(lambda: opt._solve(H, b), rep)
    td = best(lambda: cho_solve(cho_factor(Hd), b), rep)
    dx_s, dx_d = opt._solve(H, b), cho_solve(cho_factor(Hd), b)
    tim.append((n, ts, td, nnz, Hd.nbytes, H.data.nbytes + H.indices.nbytes + H.indptr.nbytes, len(g["loops"]),
                float(np.abs(dx_s - dx_d).max() / np.abs(dx_d).max())))
tim = np.array(tim)
sl_s, _ = profile.fit_power(tim[:, 0], tim[:, 1])
sl_d, _ = profile.fit_power(tim[:, 0], tim[:, 2])
ratio = tim[-1, 2] / tim[-1, 1]
s1 = s1_cnt and (SMOKE or (sl_d >= 2 and sl_s <= 1.5 and ratio >= 10))
R.check("S1 sparsity: structure count and slopes", s1,
        f"nonzeros equal 36 (n + 2e) at every size: {s1_cnt}; slopes sparse {sl_s:.2f}, dense {sl_d:.2f}; dense / "
        f"sparse at n = {int(tim[-1, 0])}: {ratio:.0f}; solutions agree to {tim[:, 7].max():.0e}; load {load_avg('s1')}")
R["s1_slope_sparse"], R["s1_slope_dense"], R["s1_ratio"] = f"{sl_s:.2f}", f"{sl_d:.2f}", f"{ratio:.0f}"
R["s1_n"], R["s1_ms_sparse"], R["s1_ms_dense"] = int(tim[-1, 0]), ms(tim[-1, 1]), ms(tim[-1, 2])
R["s1_mb_dense"], R["s1_mb_sparse"] = f"{tim[-1, 4] / 1e6:.0f}", f"{tim[-1, 5] / 1e6:.1f}"
R["s1_nnz"], R["s1_loops"] = int(tim[-1, 3]), int(tim[-1, 6])

R.check("W1 no warnings", not WARN, f"{len(WARN)} distinct: {WARN[:3]}")
R["loads"] = "; ".join(f"{k} {v[0]}" for k, v in LOADS.items())
R["run_min"] = f"{(time.time() - t_start) / 60:.0f}"

# ================================================================ figures and data
f, ax = plt.subplots(figsize=(7.5, 4.6))
order = sorted(stages, key=lambda s: -shares[s])
x = np.arange(len(order))
for dy, sel, col, h_, lab in ((-0.2, ~isk, C[0], None, "frames without a keyframe"), (0.2, isk, C[1], "//", "keyframe frames")):
    v_ = [1000 * tab.get(s, 0 * wall)[sel].mean() for s in order]
    ax.barh(x + dy, v_, 0.4, color=col, hatch=h_, edgecolor="white", lw=0, label=lab)
    for y_, val in zip(x + dy, v_):
        ax.text(val + 0.8, y_, "0" if val < 0.05 else f"{val:.1f}", va="center", fontsize=8, color=REF)
name_ = {"local_ba": "local BA", "features": "ORB features", "track": "tracking", "stereo": "stereo matching", "bow": "bag of words",
         "loop": "loop detection", "relocalise": "relocalisation"}
ax.set_yticks(x, [name_.get(s, s) for s in order]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("exclusive time per frame (ms)")
ax.legend(loc="lower right")
R.fig(f, "stages")

f, ax = plt.subplots(figsize=(7.5, 3.0))
kk = np.arange(min(N_P, 400))
ax.plot(kk, 1000 * wall[kk], color=REF, lw=0.8, label="time per frame")
ax.plot(kk[isk[kk]], 1000 * wall[kk][isk[kk]], "o", ms=3, color=C[1], label="keyframe")
ax.axhline(1000 * period, color=C[0], ls="--", lw=1.6, zorder=3, label="one frame period")
ax.set_xlabel("KITTI 00 frame")
ax.set_ylabel("time (ms)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
R.fig(f, "frames")

f, axs = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
for a, name, ttl in ((axs[0], "s1", "speed 1 (10 Hz)"), (axs[1], "s3", "speed 3 (30 Hz)")):
    o = replays[name]
    a.plot(o["seq"], 1000 * (o["finish"] - o["sent"][o["seq"]]), color=C[0], lw=0.8, label="latency of a tracked frame")
    a.plot(o["dropped"], np.zeros(len(o["dropped"])), "|", color=C[1], ms=8, label="dropped frame")
    a.set_title(f"{ttl}: {len(o['dropped'])} of {N_R} dropped")
    a.set_xlabel("frame")
axs[0].set_ylabel("ms")
axs[0].legend(loc="upper left")
R.fig(f, "replay")

f, ax = plt.subplots(figsize=(7, 3.8))
name_ = {"base": ("base", (-8, -13), "right"), "n1000": ("1000 features", (7, 3), "left"), "n500": ("500 features", (-1, -15), "center"),
         "win5": ("window 5", (-7, 5), "right"), "win3": ("window 3", (-7, -4), "right"), "rule05": ("keyframe ratio 0.5", (7, 3), "left")}
for n, (lab, at, ha) in name_.items():
    q = (1000 * sw[n]["p99"], sw[n]["ate"])
    ax.plot(*q, "o" if sw[n]["meets"] else "s", color=C[0] if sw[n]["meets"] else REF, ms=7)
    ax.annotate(lab, q, xytext=at, textcoords="offset points", ha=ha)
ax.axvspan(0, 100, color=C[0], alpha=0.08, lw=0)
ax.axvline(100, color=C[1], ls="--", lw=1.4)
ax.text(102, 5.15, "limit: 100 ms", va="center", color=REF)
ax.set(xlim=(40, 215), ylim=(1.3, 5.4))
ax.set_xlabel("99th percentile of time per frame (ms)")
ax.set_ylabel("ATE (m)")
R.fig(f, "budget")

f, ax = plt.subplots(figsize=(6.5, 3.2))
for i, s in enumerate(SLOW):
    o = RUNS[f"slow{int(s)}"]
    ax.plot(o["arrive"], o["finish"] - o["arrive"], ["-", "--", ":"][i], color=C[i], lw=1.8,
            label="mapping as measured" if s == 1 else f"mapping {s:.0f} times slower")
ax.set_xlabel("time a keyframe is offered (s, virtual)")
ax.set_ylabel("keyframe latency (s)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
R.fig(f, "twothread")

f, ax = plt.subplots(figsize=(5.5, 3.4))
ax.loglog(tim[:, 0], 1000 * tim[:, 1], "o-", color=C[0], label=f"sparse (SuperLU), slope {sl_s:.2f}")
ax.loglog(tim[:, 0], 1000 * tim[:, 2], "s--", color=REF, label=f"dense Cholesky, slope {sl_d:.2f}")
ax.set_xlabel("poses")
ax.set_ylabel("one linear solve (ms)")
ax.legend()
R.fig(f, "sparse")

# the queue simulator's data and its static fallback
sv_ms = [round(1000 * v, 3) for v in svc]
R.data("queue", {"service_ms": sv_ms, "stamps": [round(float(t), 4) for t in arr]})
f, axs = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
for a, (hz, dep) in zip(axs, ((10, 1), (30, 1), (30, None))):
    aa = np.arange(N_R) / hz
    st_, fi_, dr_ = profile.simulate_queue(aa, svc, dep)
    a.plot(np.flatnonzero(~dr_), 1000 * (fi_ - aa)[~dr_], color=C[0], lw=0.8)
    a.set_title(f"{hz} Hz, depth {dep if dep is not None else 'unbounded'}: {int(dr_.sum())} dropped")
    a.set_xlabel("frame")
    a.set_yscale("log")
    R[f"ojs_{hz}_{dep}_drop"] = int(dr_.sum())
axs[0].set_ylabel("latency (ms)")
R.fig(f, "queue-static")

# the exercise's book values: a seeded schedule of nested stages on a fake clock, and the drops of the queue above
rng = np.random.default_rng(17)
ticks = np.cumsum(rng.integers(1, 1000, 6 * 200)).astype(float) * 1e-6
pe = profile.Profiler(iter(ticks).__next__)
for _ in range(200):
    with pe.frame():
        with pe.stage("A"):
            with pe.stage("B"):
                pass
te = pe.table()
R["ex_A_s"], R["ex_B_s"], R["ex_other_s"] = (f"{te[s].sum():.6f}" for s in ("A", "B", "other"))
_, _, dre = profile.simulate_queue(arr / 3, svc, 1)
R["ex_drop_s3"] = int(dre.sum())
_, _, dre = profile.simulate_queue(arr / 3, svc, 2, "drop_newest")
R["ex_drop_s3_newest2"] = int(dre.sum())
log(f"done in {(time.time() - t_start) / 60:.1f} min")
if (R.dir / "diag_spread.json").exists():
    R.add_diagnostic("diag_spread")
R.write()
