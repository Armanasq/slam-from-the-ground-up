"""Chapter 34 lab: a failure atlas. Seven faults injected into chapter 20's stereo-inertial window on EuRoC, their
signatures in the run's own outputs, the answerability of each at its magnitude, and a blind rule-based diagnosis
scored on held-out runs. Degenerate motion is shown on simulations (it cannot be injected into a recorded flight).

Development before this script (declared): slamfoundry/diagnostics/faults.py was run on one clean 30 s segment of V2_01 (keyframes
100 to 400) to make the plumbing work. That run showed the IMU factor chi^2 of the window's output states, taken
after the fact, in the thousands (the states leave the window at different times), so the chi^2 is now taken inside
the window at marginalisation; and no loop came within 0.3 m, so the loop radius became 0.5 m. No fault was run.

Criteria, written before the first run of this script (2026-12-19). Independent answers in brackets. "Segments":
six 30 s segments (300 keyframes at 10 Hz) of V2_01 starting at keyframes 0, 160, 320, 480, 640, 800 (training)
and the same starts on V2_02 (held out). Smoke: 10 s segments (100 keyframes), the same number of runs.
  R1 the instrumented window (faults.LoggedWindow) on the whole of V2_01, clean: ATE equals chapter 20's
     v201_tight_mm within 0.1 mm [chapter 20 results.json; smoke: its first 300 keyframes, results.smoke.json]
  R2 the same with the camera stamps 10 ms early (faults.inject time_offset 0.010): ATE equals chapter 21's
     td10_mm within 0.1 mm [chapter 21 results.json; smoke: results.smoke.json]
  H1 worked example: one feature at the image centre, high-passed rate 0.5 rad/s about the camera y axis, residual
     -f w d px in u for d = 10 ms: offset_estimate returns 10 ms to 1e-9 s [hand calculation in the chapter]
  H2 worked example: a loop residual of 0.3 m in x with sigma 0.05 m per axis has chi^2 36 > 16.81, the 99 % bound
     for 6 dof [hand calculation; scipy chi2.ppf]
  Signatures predicted from theory, on the training segments (median over the six unless stated):
  P1 time offset d = 10 and 20 ms: offset_ms(fault) - offset_ms(clean, same segment) lies in [0.3 d, 1.2 d]
     [eq-atlas-offset; the window keeps the low-frequency part of the lag in the poses (the smoothing argument in
     the chapter), so the estimate is attenuated, never amplified much]
  P2 clean: offset_ms in [0.7, 2.9] ms [chapter 21 C1: 2.41 ms of effective offset from the zero-order hold of
     the gyro integration, with the same attenuation]
  P3 dropped camera stream of m s: the largest keyframe interval, in nominal intervals, lies in [m/0.1, m/0.1 + 1.5]
     on every segment [timestamp accounting: frames every 0.1 s]
  P4 texture, strip fraction q: tracks_min <= 2 q + 0.05 on every segment [tracks spread over the width; a factor
     2 for uneven spread]
  P5 false loop with error m >= 0.3 m: the false loop's chi^2 exceeds the 99 % bound on at least 5 of 6 segments,
     and over all clean training runs at most 5 % of true loops exceed it [chi^2 with 6 dof, when the odometry noise
     is the measured one (faults.odo_sigma on the clean training runs)]
  P6 bias step m = 0.4 m/s^2: ba_step(fault) >= 0.5 m on at least 5 of 6 segments [the window must move b_a by the
     step to explain the accelerometer; 3 s is 30 bias-walk factors]
  P7 dynamic object of 80 points: outlier_max(fault) - outlier_max(clean) >= 0.5 * 80 / (80 + median tracks)
     [the object's points disagree with the static map, and the Huber kernel leaves them as residuals]
  P8 focal length 4 % off (seeds 0, 2, 4): median IMU chi^2 at least 1.5 times the clean run's on the same segment,
     on all three [stereo depth scales with f, the accelerometer does not: a translation conflict]
  P9 k1 off by 0.02 (seeds 1, 3, 5): radial ratio at least twice the clean run's, on all three [a radial error
     grows as r^3: 8 px at the corner, under 0.5 px inside 150 px]
  A1 answerability: every fault's own feature crosses its threshold (from the clean training runs only,
     faults.fit_thresholds) at some ladder magnitude on at least 5 of 6 training segments. The smallest such
     magnitude m* is written to results before the held-out runs start; the held-out runs use m* (1 + u), u uniform
     in [0, 1]. A fault that never crosses is run held out at its largest ladder magnitude.
  B1 blind diagnosis (faults.diagnose, thresholds from the clean training runs only) on 48 held-out V2_02 runs
     (8 classes x 6 segments): accuracy at least 50 % [prediction; chance is 12.5 %]
  D1 degenerate motion, simulation with noise, 2 s initialisation: |s - 1| of the free-scale alignment at constant
     velocity at least 5 times that of the figure eight [SLAM Handbook Table 11.1, via chapter 20 I2]
  D2 monocular pure rotation of 5 deg (synthetic, 200 points, 0.5 px noise): ORB-SLAM's R_H > 0.45 (homography
     chosen); a 0.3 m sideways translation: R_H < 0.45 [chapter 09's score; for a pure rotation H is exact]
Registered 2026-12-20 after the decision of 2026-12-20 (P9, A1 and D1 retired, ledger.md), before any of their
held-out runs or simulations existed (registered after the decision of 2026-12-20):
  P9r k1 off by m: the radial residual ratio is predicted from the variation of the injected displacement along each
     track. The window's landmarks take up each track's mean displacement (ledger.md, P9), so per keyframe the
     residual grows in quadrature with what is left, res_f^2 = res_c^2 + (b v)^2, v the median over a region's
     observations of |displacement - its track's mean| (left image, outer r > 250 px and inner r < 150 px, the
     regions of the radial ratio), res_c the clean run's per-keyframe median in that region. The poses take up part
     of v as well, so b (one number, at most 1 in theory) is fitted on the nine training runs already made (V2_01,
     seeds 1, 3, 5, k1 0.005, 0.01, 0.02) by least squares on log(ratio). Bound: 3 x the RMS of the nine training
     log-residuals (8 degrees of freedom). Held out: V2_02, the six segments, k1 0.02 (seeds 201 to 211, odd), each
     against the clean V2_02 run of its own segment (already made for B1; its ratio was not used by any check).
     Passes when |log(measured / predicted)| <= the bound on all six. Recorded with it: whether "no change" (b = 0)
     would also pass, which would make the check unable to see the fault
  A1r the bias step answerable on its ladder, faulted minus clean on the same segment: d(t) = b_a(fault) - b_a(clean)
     (the clean run's b_a interpolated at the faulted run's keyframe times), feature max over 3 s windows (30
     keyframes, after the 20 of initialisation) of |d(t + 3 s) - d(t)|. Bound: 0.5 m, P6's derivation (the window
     must move b_a by the step to explain the accelerometer, and 3 s is 30 bias-walk factors); the subtraction
     removes the clean settling that defeated A1 (ledger.md). Held out: V2_02, the six segments, steps 0.1, 0.2,
     0.4 m/s^2 (seeds 200 to 205, which place onset and axis), against the clean V2_02 run of the same segment.
     Passes when at some ladder step the feature reaches 0.5 m on at least 5 of 6 segments. The other six faults
     passed A1 as written and are not part of A1r. Recorded with it, not checked: the same feature for the training
     runs of the five faults that leave the accelerometer alone, which says whether it also separates the faults
  D1r scale observability measured directly: the Fisher information of s in eq-align's linear system at the true
     camera positions (no noise in the regressor, so no errors-in-variables shrinkage), with the velocities and
     gravity (3 parameters) as nuisance: I = |P a_s|^2 / |a_s|^2, P the projection off the nuisance columns, a_s the
     scale column (unit weights on every row, the same for both trajectories). Bound: D1's effect, the constant-
     velocity sigma of s at least 5 times the figure eight's, is information at most 1 / 25 of it (median over
     seeds); and the figure eight's information is at least 1e-12, far above the projection's double-precision
     floor (about (1e-16 cond)^2 with cond < 1e4), so the ratio is not 0 / 0. Held out: seeds 10 to 19 (D1 used
     0 to 9), the same 2 s window (21 keyframes). Tested before the run on a known fail: a scale column replaced by
     a copy of a velocity column gives I below 1e-20
Recorded, not checked: ATE per run (from ground truth, never used by the signature or the diagnosis), per-keyframe
processing time, the training confusion matrix.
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
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import faults, vio, vo, pose

HERE = Path(__file__).resolve().parent
TRAIN, TEST = "V2_01_easy", "V2_02_medium"
STARTS = [0, 160, 320, 480, 640, 800]
SEG_N = 100 if SMOKE else 300
LADDER = {"time_offset": [0.005, 0.010, 0.020], "intrinsics": None, "bias_step": [0.1, 0.2, 0.4],
          "dynamic": [20, 40, 80], "texture": [0.3, 0.15, 0.05], "dropped": [0.3, 0.6, 1.2],
          "false_loop": [0.1, 0.3, 1.0]}
LAD_F, LAD_K1 = [0.01, 0.02, 0.04], [0.005, 0.01, 0.02]        # intrinsics: focal (even seeds), k1 (odd seeds)
OWN = {"time_offset": ["offset_dev"], "intrinsics": ["radial_dev", "imu_chi2"], "bias_step": ["ba_step"],
       "dynamic": ["outlier_max"], "texture": ["tracks_min"], "dropped": ["gap"], "false_loop": ["loop_max"]}
FAULTS7 = [f for f in faults.FAULTS if f != "clean"]
CH = {c: json.loads((HERE.parent / c / ("results.smoke.json" if SMOKE else "results.json")).read_text())["values"]
      for c in ("20-visual-inertial", "21-calibration-time")}
R = Results(__file__)
T0 = time.time()


def ladder(f, s):
    if f == "intrinsics":
        return LAD_F if s % 2 == 0 else LAD_K1
    return LADDER[f]


def job(cfg):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        o = faults.run(cfg, cache=True)
    o["warnings"] = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    return o


def pool_run(cfgs):
    todo = {i: c for i, c in enumerate(cfgs)}
    with mp.get_context("fork").Pool(min(30, len(cfgs), len(os.sched_getaffinity(0)))) as p:
        outs = p.map(job, list(todo.values()), chunksize=1)
    return outs


def crosses(sig, model, keys):
    f = faults.features(sig, model["ref"])
    return any((f[k] - model["th"][k]) * (1 if k != "tracks_min" else -1) > 0 for k in keys)


# ---------------------------------------------------------------- hand examples (H1, H2)
f_h = 458.0
J = f_h * np.array([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]])        # eq-atlas-rotflow at x = y = 0
w_h = np.array([0.0, 0.5, 0.0])
r_h = J[0] @ (w_h * 0.010)                                       # observed minus predicted for d = 10 ms
a_h, B_h = (J[0].T @ r_h)[None], (J[0].T @ J[0])[None]
d_h = float(w_h @ a_h[0] / (w_h @ B_h[0] @ w_h))
R.check("H1 worked example: offset from one centred feature", abs(d_h - 0.010) <= 1e-9,
        f"residual u {r_h[0]:.3f} px, d = {d_h * 1e3:.6f} ms")
R["h_res_px"] = f"{abs(r_h[0]):.2f}"
x2 = (0.3 / 0.05) ** 2
R.check("H2 worked example: loop chi^2 against the 99 % bound", abs(x2 - 36) < 1e-9 and faults.loop_test([x2])[0]
        and not faults.loop_test([16.0])[0], f"chi^2 {x2:.1f} against {chi2.ppf(0.99, 6):.2f}")
R["h_bound"] = f"{chi2.ppf(0.99, 6):.2f}"

# ---------------------------------------------------------------- R1, R2: reproduce chapters 20 and 21
full_n = 300 if SMOKE else None
base = faults.segment(TRAIN, 0, full_n)
rep = pool_run([base, faults.inject(base, "time_offset", 0.010, 0)])
for name, o, key, ch in (("R1", rep[0], "v201_tight_mm", "20-visual-inertial"),
                         ("R2", rep[1], "td10_mm", "21-calibration-time")):
    mm = o["truth"]["ate_m"] * 1e3
    R.check(f"{name} {'clean window' if name == 'R1' else '10 ms offset'} reproduces chapter {ch[:2]}",
            abs(mm - float(CH[ch][key])) <= 0.1, f"{mm:.2f} mm against {CH[ch][key]} mm")
    R[f"{name.lower()}_mm"] = f"{mm:.1f}"
    R[f"{name.lower()}_warnings"] = "; ".join(o["warnings"]) or "none"
R["full_offset_ms"] = f"{faults.signature(rep[0])['offset_ms']:.2f}"
R["full_offset10_ms"] = f"{faults.signature(rep[1])['offset_ms']:.2f}"
R["ms_median"] = f"{np.median(rep[0]['ms']):.0f}"
R["ms_p95"] = f"{np.percentile(rep[0]['ms'], 95):.0f}"
print(f"[{time.time() - T0:.0f} s] reproductions done", flush=True)

# ---------------------------------------------------------------- stage A: clean spread and the ladder (training)
cl_cfg = [faults.segment(TRAIN, k, SEG_N) for k in STARTS]
lad_cfg = [faults.inject(c, f, m, s) for f in FAULTS7 for s, c in enumerate(cl_cfg) for m in ladder(f, s)]
outs = pool_run(cl_cfg + lad_cfg)
clean_o, lad_o = outs[:len(cl_cfg)], outs[len(cl_cfg):]
sig_odo = faults.odo_sigma(clean_o)
R["odo_sig_mrad"] = f"{sig_odo[0] * 1e3:.2f}"
R["odo_sig_mm"] = f"{sig_odo[1] * 1e3:.2f}"
clean_o = [faults.run(o["cfg"], sig_odo) | {"warnings": o["warnings"]} for o in clean_o]
lad_o = [faults.run(o["cfg"], sig_odo) | {"warnings": o["warnings"]} for o in lad_o]
clean_sig = [faults.signature(o) for o in clean_o]
lad_sig = [faults.signature(o) for o in lad_o]
model = faults.fit_thresholds(clean_sig)
R["thresholds"] = {k: round(v, 4) for k, v in model["th"].items()}
R["clean_ref"] = {k: round(v, 4) for k, v in model["ref"].items()}
warn = sorted({w for o in clean_o + lad_o for w in o["warnings"]})
R["warnings_train"] = "; ".join(warn) or "none"
print(f"[{time.time() - T0:.0f} s] ladder done", flush=True)


def lad(f, m, seeds=range(6)):
    return [(s, o, g) for c, o, g in zip(lad_cfg, lad_o, lad_sig)
            if c["fault"] == f and c["mag"] == m and c["seed"] in seeds for s in [c["seed"]]]


# P1, P2: time offset
for d in (0.010, 0.020):
    dd = np.median([g["offset_ms"] - clean_sig[s]["offset_ms"] for s, _, g in lad("time_offset", d)])
    R.check(f"P1 a {d * 1e3:.0f} ms offset shows {0.3:.1f} to 1.2 of itself in the residual",
            0.3 * d * 1e3 <= dd <= 1.2 * d * 1e3, f"median change {dd:.2f} ms")
    R[f"p1_{d * 1e3:.0f}_ms"] = f"{dd:.2f}"
c_off = np.median([g["offset_ms"] for g in clean_sig])
R.check("P2 clean runs carry chapter 21's zero-order-hold lag", 0.7 <= c_off <= 2.9, f"median {c_off:.2f} ms")
R["p2_clean_ms"] = f"{c_off:.2f}"
R["p2_clean_range_ms"] = f"{min(g['offset_ms'] for g in clean_sig):.2f} to {max(g['offset_ms'] for g in clean_sig):.2f}"
# P3 dropped
okp3 = all(m / 0.1 - 1e-6 <= g["gap"] <= m / 0.1 + 1.5 for m in LADDER["dropped"] for _, _, g in lad("dropped", m))
R.check("P3 the dropped stream shows as the keyframe gap", okp3,
        ", ".join(f"{m} s: {np.median([g['gap'] for _, _, g in lad('dropped', m)]):.1f}" for m in LADDER["dropped"]))
# P4 texture
okp4 = all(g["tracks_min"] <= 2 * q + 0.05 for q in LADDER["texture"] for _, _, g in lad("texture", q))
R.check("P4 texture loss shows in the track count", okp4,
        ", ".join(f"q {q}: {max(g['tracks_min'] for _, _, g in lad('texture', q)):.2f}" for q in LADDER["texture"]))
# P5 false loop
true_x = [l["chi2"] for o in clean_o for l in o["loops"] if not l["false"]]
frac_true = float(np.mean(faults.loop_test(true_x))) if true_x else 0.0
fl = {m: [next(l["chi2"] for l in o["loops"] if l["false"]) for _, o, _ in lad("false_loop", m)] for m in LADDER["false_loop"]}
okp5 = all(np.sum(faults.loop_test(fl[m])) >= 5 for m in (0.3, 1.0)) and frac_true <= 0.05
R.check("P5 a false loop of 0.3 m or more exceeds the chi^2 bound, true loops do not", okp5,
        f"false loops above the bound: " + ", ".join(f"{m} m {np.sum(faults.loop_test(fl[m]))}/6" for m in fl)
        + f"; true loops above it {100 * frac_true:.1f} % of {len(true_x)}")
R["p5_true_n"] = len(true_x)
R["p5_true_pct"] = f"{100 * frac_true:.1f}"
R["p5_true_median"] = f"{np.median(true_x):.2f}" if true_x else "none"
post = [l["chi2_post"] for o in clean_o for l in o["loops"] if not l["false"]]       # the gate used until 2026-12-22
R["p5_post_true_pct"] = f"{100 * np.mean(faults.loop_test(post)):.1f}"
R["p5_post_true_median"] = f"{np.median(post):.2f}"
for m in LADDER["false_loop"]:
    v = [next(l["chi2_post"] for l in o["loops"] if l["false"]) for _, o, _ in lad("false_loop", m)]
    k_ = str(m).replace(".", "p")                           # a dot in a key would split it in _variables.yml
    R[f"p5_post_false_{k_}_n"], R[f"p5_false_{k_}_n"] = int(np.sum(faults.loop_test(v))), int(np.sum(faults.loop_test(fl[m])))
for m in fl:
    R[f"p5_false_{m}_median"] = f"{np.median(fl[m]):.1f}"
# P6 bias step
n6 = sum(g["ba_step"] >= 0.2 for _, _, g in lad("bias_step", 0.4))
R.check("P6 a 0.4 m/s^2 bias step moves the bias estimate by half of it in 3 s", n6 >= 5, f"{n6} of 6; "
        "ba_step " + ", ".join(f"{g['ba_step']:.2f}" for _, _, g in lad("bias_step", 0.4)) + " m/s^2")
# P7 dynamic
mt = np.median([np.median(o["n_tracks"]) for o in clean_o])
dyn = np.median([g["outlier_max"] - clean_sig[s]["outlier_max"] for s, _, g in lad("dynamic", 80)])
R.check("P7 a moving object raises the outlier share", dyn >= 0.5 * 80 / (80 + mt),
        f"median rise {dyn:.3f} against {0.5 * 80 / (80 + mt):.3f}")
R["p7_rise"] = f"{dyn:.3f}"
# P8 focal, P9 k1
r8 = [g["imu_chi2"] / clean_sig[s]["imu_chi2"] for s, _, g in lad("intrinsics", 0.04, (0, 2, 4))]
R.check("P8 a 4 % focal error raises the IMU chi^2", min(r8) >= 1.5, f"ratios {', '.join(f'{x:.2f}' for x in r8)}")
r9 = [g["radial"] / clean_sig[s]["radial"] for s, _, g in lad("intrinsics", 0.02, (1, 3, 5))]
R.check("P9 a k1 error of 0.02 doubles the radial residual ratio", min(r9) >= 2.0, f"ratios {', '.join(f'{x:.2f}' for x in r9)}")
R["p8_ratios"] = ", ".join(f"{x:.2f}" for x in r8)
R["p9_ratios"] = ", ".join(f"{x:.2f}" for x in r9)

# A1 answerability and the magnitudes for the held-out runs
mstar, ans = {}, {}
for f in FAULTS7:
    rows = []
    for k in range(3):
        n_cross = sum(crosses(lad_sig[i], model, OWN[f]) for i, c in enumerate(lad_cfg)
                      if c["fault"] == f and ladder(f, c["seed"])[k] == c["mag"])
        rows.append(n_cross)
    ans[f] = rows
    hit = [k for k in range(3) if rows[k] >= 5]
    mstar[f] = hit[0] if hit else None
R.check("A1 every fault answerable on its ladder", all(v is not None for v in mstar.values()),
        "; ".join(f"{f} {'/'.join(map(str, ans[f]))} of 6" for f in FAULTS7))
R["answer"] = {f: ans[f] for f in FAULTS7}
R["mstar_step"] = {f: mstar[f] for f in FAULTS7}
for f in FAULTS7:
    k = mstar[f] if mstar[f] is not None else 2
    R[f"m_{f}"] = ("focal " + str(LAD_F[k]) + ", k1 " + str(LAD_K1[k])) if f == "intrinsics" else str(LADDER[f][k])
    R[f"ans_{f}"] = "yes" if mstar[f] is not None else "no"
print(f"[{time.time() - T0:.0f} s] magnitudes written: {[R.values['m_' + f] for f in FAULTS7]}", flush=True)
(R.out("data") / "magnitudes.json").write_text(json.dumps({f: R.values[f"m_{f}"] for f in FAULTS7}))

# ---------------------------------------------------------------- stage B: held out (V2_02, other seeds, magnitudes)
rng = np.random.default_rng(34)
te_cfg = []
for s, k0 in enumerate(STARTS):
    c = faults.segment(TEST, k0, SEG_N)
    te_cfg.append(c)
    for f in FAULTS7:
        seed = 100 + s
        lk = ladder(f, seed)[mstar[f] if mstar[f] is not None else 2]
        u = rng.uniform()
        m = lk * (1 + u) if f != "texture" else lk / (1 + u)          # texture: a smaller strip is the larger fault
        te_cfg.append(faults.inject(c, f, round(m, 4), seed))
te_o = [faults.run(o["cfg"], sig_odo) | {"warnings": o["warnings"]} for o in pool_run(te_cfg)]
te_sig = [faults.signature(o) for o in te_o]
lab = list(faults.FAULTS)
cm = np.zeros((8, 8), int)
pred = [faults.diagnose(g, model) for g in te_sig]
for c, p in zip(te_cfg, pred):
    cm[lab.index(c["fault"]), lab.index(p)] += 1
acc = np.trace(cm) / cm.sum()
R.check("B1 blind diagnosis on held-out runs at least 50 %", acc >= 0.5, f"{np.trace(cm)} of {cm.sum()} ({100 * acc:.0f} %)")
R["b1_acc_pct"] = f"{100 * acc:.0f}"
R["b1_correct"] = int(np.trace(cm))
R["b1_n"] = int(cm.sum())
R["confusion"] = cm.tolist()
R["test_warnings"] = "; ".join(sorted({w for o in te_o for w in o["warnings"]})) or "none"
for f in faults.FAULTS:
    R[f"b1_{f}"] = int(cm[lab.index(f), lab.index(f)])
cm_tr = np.zeros((8, 8), int)                                     # in-sample, at m* (recorded)
for c, g in zip(cl_cfg + lad_cfg, clean_sig + lad_sig):
    if c["fault"] == "clean" or (mstar[c["fault"]] is not None and c["mag"] == ladder(c["fault"], c["seed"])[mstar[c["fault"]]]):
        cm_tr[lab.index(c["fault"]), lab.index(faults.diagnose(g, model))] += 1
R["confusion_train"] = cm_tr.tolist()
R["train_acc_pct"] = f"{100 * np.trace(cm_tr) / cm_tr.sum():.0f}"
# ATE of each class (ground truth; not used by the diagnosis)
for f in faults.FAULTS:
    a = [o["truth"]["ate_m"] * 1e3 for c, o in zip(te_cfg, te_o) if c["fault"] == f]
    R[f"ate_{f}_mm"] = f"{np.median(a):.1f}"
R["ate_clean_train_mm"] = f"{np.median([o['truth']['ate_m'] * 1e3 for o in clean_o]):.1f}"
R["ate_clean_train_range_mm"] = (f"{min(o['truth']['ate_m'] for o in clean_o) * 1e3:.1f} to "
                                 f"{max(o['truth']['ate_m'] for o in clean_o) * 1e3:.1f}")
# the mystery run: fixed before the run, segment 2 of the held-out set, the class drawn with seed 7
myst_i = 2 * 8 + 1 + int(np.random.default_rng(7).integers(0, 7))
myst = te_o[myst_i]
R["myst_fault"] = te_cfg[myst_i]["fault"]
R["myst_mag"] = te_cfg[myst_i]["mag"]
R["myst_pred"] = pred[myst_i]
ms = te_sig[myst_i]
for k, v in faults.features(ms, model["ref"]).items():
    R[f"myst_{k}"] = f"{v:.3g}"
R["myst_ate_mm"] = f"{myst['truth']['ate_m'] * 1e3:.1f}"
print(f"[{time.time() - T0:.0f} s] held out done", flush=True)
# (post hoc, values only, added after the first full run to put the ledger's tests in results.json)
for f in faults.FAULTS:
    R[f"b1_{f}_as_false_loop"] = int(cm[lab.index(f), lab.index("false_loop")])
R["b1_clean_as_intrinsics"] = int(cm[0, lab.index("intrinsics")])
for f in ("time_offset", "intrinsics", "bias_step", "dynamic"):
    R[f"b1_{f}_trueloop_over"] = sum(bool(faults.loop_test([l["chi2"] for l in o["loops"] if not l["false"]]).any())
                                     for c, o in zip(te_cfg, te_o) if c["fault"] == f)
te_clean = [g for c, g in zip(te_cfg, te_sig) if c["fault"] == "clean"]
rd = sorted(abs(g["radial"] - model["ref"]["radial"]) for g in te_clean)
R["b1_radial_dev_clean_test"] = f"{rd[2]:.2f} to {rd[-1]:.2f}"
R["b1_radial_th"] = f"{model['th']['radial_dev']:.2f}"
R["dyn_max_ate_m"] = f"{max(o['truth']['ate_m'] for c, o in zip(te_cfg, te_o) if c['fault'] == 'dynamic'):.0f}"
from slamfoundry import datasets, lie
from slamfoundry.pose import inv_T
tgv, Tgv, rawv = datasets.euroc_groundtruth(TRAIN)
ratios, ba0, ba1 = [], [], []
for o in clean_o:
    G = np.array([faults._gt_at((tgv, Tgv), tt) for tt in o["t"]])
    for l in o["loops"]:
        i, j = l["i"], l["j"]
        Ze = np.eye(4); Ze[:3, :3] = o["R"][i].T @ o["R"][j]; Ze[:3, 3] = o["R"][i].T @ (o["p"][j] - o["p"][i])
        e = lie.SE3.log(inv_T(inv_T(G[i]) @ G[j]) @ Ze)
        ratios.append(np.linalg.norm(e[:3]) / (np.sqrt(3 * (j - i)) * sig_odo[1]))
    for idx, store in ((20, ba0), (-1, ba1)):
        store.append(np.abs(o["ba"][idx] - rawv[np.searchsorted(tgv, o["t"][idx]), 14:17]).max())
R["p5_drift_ratio_max"] = f"{max(ratios):.1f}"
R["a1_ba_err_k20"] = f"{max(ba0):.2f}"
R["a1_ba_err_end"] = f"{max(ba1):.2f}"
R["a1_clean_ba_step"] = f"{min(g['ba_step'] for g in clean_sig):.2f} to {max(g['ba_step'] for g in clean_sig):.2f}"
R["a1_ba_th"] = f"{model['th']['ba_step']:.2f}"
for f in FAULTS7:
    R[f"ans_{f}_n"] = "/".join(map(str, ans[f]))
R["myst_ms_med"] = f"{np.median(myst['ms']):.0f}"

# ---------------------------------------------------------------- P9r, A1r (registered after the decision of 2026-12-20)
te_clean_o = {c["k0"]: o for c, o in zip(te_cfg, te_o) if c["fault"] == "clean"}
p9r_cfg = [faults.inject(faults.segment(TEST, k0, SEG_N), "intrinsics", 0.02, 201 + 2 * s) for s, k0 in enumerate(STARTS)]
a1r_cfg = [faults.inject(faults.segment(TEST, k0, SEG_N), "bias_step", m, 200 + s)
           for s, k0 in enumerate(STARTS) for m in LADDER["bias_step"]]
ho_o = pool_run(p9r_cfg + a1r_cfg)
p9r_o, a1r_o = ho_o[:len(p9r_cfg)], ho_o[len(p9r_cfg):]
R["ho_warnings"] = "; ".join(sorted({w for o in ho_o for w in o["warnings"]})) or "none"


def track_var(cfg, t_run):
    """Per keyframe of the run, the median |injected left-image displacement - its track's mean| over the outer
    (r > 250 px) and inner (r < 150 px) observations (nan with fewer than 3)."""
    fe = faults.frontend(cfg["seq"])
    imu, gt = datasets.euroc_imu(cfg["seq"]), datasets.euroc_groundtruth(cfg["seq"])[:2]
    trc, _, K, _ = faults.apply(faults.segment(cfg["seq"], cfg["k0"], cfg["n"]), fe, imu, gt)
    trf = faults.apply(cfg, fe, imu, gt)[0]
    kf = np.concatenate([np.full(len(i), k) for k, (_, i, _) in enumerate(trf)])
    ids = np.concatenate([i for _, i, _ in trf])
    d = np.vstack([zf[:, :2] - zc[:, :2] for (_, _, zc), (_, _, zf) in zip(trc, trf)])
    rad = np.linalg.norm(np.vstack([zf[:, :2] for _, _, zf in trf]) - K[:2, 2], axis=1)
    _, inv = np.unique(ids, return_inverse=True)
    cnt = np.bincount(inv)
    mean = np.stack([np.bincount(inv, d[:, c]) / cnt for c in range(2)], 1)
    v = np.linalg.norm(d - mean[inv], axis=1)
    out = np.full((len(trf), 2), np.nan)
    for k in range(len(trf)):
        for c, sel in enumerate(((kf == k) & (rad > 250), (kf == k) & (rad < 150))):
            if sel.sum() >= 3:
                out[k, c] = np.median(v[sel])
    t_tr = np.array([t for t, _, _ in trf])
    assert len(t_tr) == len(t_run) and np.allclose(t_tr, t_run), "keyframes of the run and its tracks differ"
    return out


def ratio_pred(b, oc, v, skip=20):
    assert len(oc["res_out"]) == len(v), "clean and faulted runs have different keyframes"
    out = np.sqrt(oc["res_out"] ** 2 + (b * v[:, 0]) ** 2)[skip:]
    inn = np.sqrt(oc["res_in"] ** 2 + (b * v[:, 1]) ** 2)[skip:]
    return float(np.nanmedian(out) / np.nanmedian(inn))


tr9 = [(faults.signature(o)["radial"], clean_o[s], track_var(o["cfg"], o["t"]))
       for m in LAD_K1 for s, o, _ in lad("intrinsics", m, (1, 3, 5))]
bs = np.linspace(0, 2, 401)
loss = [sum(np.log(ratio_pred(b, oc, v) / meas) ** 2 for meas, oc, v in tr9) for b in bs]
b9 = float(bs[int(np.argmin(loss))])
band9 = 3 * np.sqrt(min(loss) / (len(tr9) - 1))
ho9 = []
for o in p9r_o:
    oc, v = te_clean_o[o["cfg"]["k0"]], track_var(o["cfg"], o["t"])
    meas = faults.signature(o)["radial"]
    ho9.append((meas, ratio_pred(b9, oc, v), faults.signature(oc)["radial"]))
dev9 = [abs(np.log(m / p_)) for m, p_, _ in ho9]
dev9_0 = [abs(np.log(m / c)) for m, _, c in ho9]
R.check("P9r (registered after the decision of 2026-12-20) the k1 residual follows the along-track variation",
        max(dev9) <= band9, f"b {b9:.2f}, bound {band9:.3f}; |log(measured / predicted)| "
        + ", ".join(f"{x:.3f}" for x in dev9) + "; with b = 0: " + ", ".join(f"{x:.3f}" for x in dev9_0))
R["p9r_b"], R["p9r_band"] = f"{b9:.2f}", f"{band9:.3f}"
R["p9r_meas"] = ", ".join(f"{m:.2f}" for m, _, _ in ho9)
R["p9r_pred"] = ", ".join(f"{p_:.2f}" for _, p_, _ in ho9)
R["p9r_clean"] = ", ".join(f"{c:.2f}" for _, _, c in ho9)
R["p9r_miss"] = f"{max(dev9):.2f}"
R["p9r_b0_would_pass"] = "yes" if max(dev9_0) <= band9 else "no"


def paired_step(o, oc, skip=20, lag=30):
    """max over 3 s windows of |d(t + 3 s) - d(t)|, d = b_a(fault) - b_a(clean) at the faulted run's keyframes."""
    bc = np.stack([np.interp(o["t"], oc["t"], oc["ba"][:, i]) for i in range(3)], 1)
    d = (o["ba"] - bc)[skip:]
    return float(np.linalg.norm(d[lag:] - d[:-lag], axis=1).max()) if len(d) > lag else 0.0


a1r = {m: [paired_step(o, te_clean_o[o["cfg"]["k0"]]) for o in a1r_o if o["cfg"]["mag"] == m] for m in LADDER["bias_step"]}
a1r_n = {m: sum(x >= 0.5 * m for x in v) for m, v in a1r.items()}
R.check("A1r (registered after the decision of 2026-12-20) the bias step answerable, faulted minus clean",
        any(n >= 5 for n in a1r_n.values()),
        "; ".join(f"{m} m/s^2: {a1r_n[m]} of 6 reach {0.5 * m:.2f} (" + ", ".join(f"{x:.2f}" for x in a1r[m]) + ")"
                  for m in LADDER["bias_step"]))
for m in LADDER["bias_step"]:
    R[f"a1r_{round(10 * m)}_n"], R[f"a1r_{round(10 * m)}_med"] = a1r_n[m], f"{np.median(a1r[m]):.2f}"   # keys a1r_1, _2, _4
oth = [paired_step(o, clean_o[c["seed"]]) for c, o in zip(lad_cfg, lad_o)
       if c["fault"] in ("time_offset", "intrinsics", "dynamic", "texture", "dropped")]
R["a1r_other_max"], R["a1r_other_med"] = f"{max(oth):.2f}", f"{np.median(oth):.2f}"
print(f"[{time.time() - T0:.0f} s] P9r, A1r done", flush=True)


# ---------------------------------------------------------------- degenerate motion (simulation)
from slamfoundry import preint as pre
dg = {}
for kind in ("figure8", "const"):
    ss = []
    for seed in range(10):
        sim = vio.simulate(3.0, kind=kind, seed=seed, noise=vio.Noise(), sigma_px=1.0, walk=True)
        ks = [f[0] for f in sim.frames][:21]
        Tbc = sim.cam.T_BC
        pc = np.einsum("nij,j->ni", sim.R[ks], Tbc[:3, 3]) + sim.p[ks]
        pims = [pre.preintegrate(sim.gyro[a:b + 1], sim.acc[a:b + 1], sim.dt, sim.bg[a], sim.ba[a]) for a, b in zip(ks, ks[1:])]
        # vision's positions carry 1 cm of noise (a stereo-only window's level, chapter 20 F1)
        pcn = pc + np.random.default_rng(50 + seed).normal(0, 0.01, pc.shape)
        al = vio.align(sim.R[ks], pcn, pims, Tbc[:3, 3])
        ss.append((al["s"], al["sv"][-1]))
    dg[kind] = np.array(ss)
e8, ec = np.median(np.abs(dg["figure8"][:, 0] - 1)), np.median(np.abs(dg["const"][:, 0] - 1))
R.check("D1 constant velocity leaves the scale loose", ec >= 5 * e8, f"median |s - 1| {ec:.3f} against {e8:.3f}")
R["d1_const"] = f"{ec:.3f}"
R["d1_fig8"] = f"{e8:.3f}"
R["d1_sv_const"] = f"{np.median(dg['const'][:, 1]):.2e}"
R["d1_sv_fig8"] = f"{np.median(dg['figure8'][:, 1]):.2e}"


def scale_info(R_B, pc, dts, a_s_override=None):
    """D1r: |P a_s|^2 / |a_s|^2 for eq-align's scale column a_s against the velocity and gravity columns (unit weights)."""
    N = len(R_B)
    A = np.zeros((6 * (N - 1), 3 * N + 4))
    for i, T in enumerate(dts):
        j, RiT, r = i + 1, R_B[i].T, 6 * i
        A[r:r + 3, 3 * i:3 * i + 3] = -RiT * T
        A[r + 3:r + 6, 3 * i:3 * i + 3], A[r + 3:r + 6, 3 * j:3 * j + 3] = -RiT, RiT
        A[r:r + 3, 3 * N:3 * N + 3], A[r + 3:r + 6, 3 * N:3 * N + 3] = -0.5 * RiT * T**2, -RiT * T
        A[r:r + 3, -1] = RiT @ (pc[j] - pc[i])
    if a_s_override is not None:
        A[:, -1] = A[:, a_s_override]
    a, Nu = A[:, -1], A[:, :-1]
    res = a - Nu @ np.linalg.lstsq(Nu, a, rcond=None)[0]
    return float(res @ res / (a @ a))


info = {}
for kind in ("figure8", "const"):
    v = []
    for seed in range(10, 20):
        sim = vio.simulate(3.0, kind=kind, seed=seed, noise=vio.Noise(), sigma_px=1.0, walk=True)
        ks = [f[0] for f in sim.frames][:21]
        pc = np.einsum("nij,j->ni", sim.R[ks], sim.cam.T_BC[:3, 3]) + sim.p[ks]
        dts = [(b - a) * sim.dt for a, b in zip(ks, ks[1:])]
        if kind == "figure8" and seed == 10:          # the check's own test: a scale column equal to a velocity column
            assert scale_info(sim.R[ks], pc, dts, a_s_override=3) < 1e-20, "D1r's information fails its own test"
        v.append(scale_info(sim.R[ks], pc, dts))
    info[kind] = float(np.median(v))
R.check("D1r (registered after the decision of 2026-12-20) constant velocity carries at most 1/25 of the scale information",
        info["const"] <= info["figure8"] / 25 and info["figure8"] >= 1e-12,
        f"relative information of s: constant velocity {info['const']:.2e}, figure eight {info['figure8']:.2e}, "
        f"ratio {info['const'] / info['figure8']:.2e}")
R["d1r_const"], R["d1r_fig8"] = f"{info['const']:.1e}", f"{info['figure8']:.1e}"
R["d1r_ratio"] = f"{info['const'] / info['figure8']:.1e}"
for sd, tag in ((0.001, "1mm"), (0.0, "0mm")):                  # (post hoc) the ledger's noise sweep, values only
    for kind in ("figure8", "const"):
        ss = []
        for seed in range(10):
            sim = vio.simulate(3.0, kind=kind, seed=seed, noise=vio.Noise(), sigma_px=1.0, walk=True)
            ks = [f[0] for f in sim.frames][:21]
            Tbc = sim.cam.T_BC
            pc = np.einsum("nij,j->ni", sim.R[ks], Tbc[:3, 3]) + sim.p[ks]
            pims = [pre.preintegrate(sim.gyro[a:b + 1], sim.acc[a:b + 1], sim.dt, sim.bg[a], sim.ba[a]) for a, b in zip(ks, ks[1:])]
            pcn = pc + np.random.default_rng(50 + seed).normal(0, sd, pc.shape)
            ss.append(vio.align(sim.R[ks], pcn, pims, Tbc[:3, 3])["s"])
        R[f"d1_{kind}_{tag}_s"] = f"{np.median(ss):.2f}"
R["d1_fig8_s"] = f"{np.median(dg['figure8'][:, 0]):.2f}"
rg = np.random.default_rng(3)
Kd = np.array([[458.0, 0, 376], [0, 458.0, 240], [0, 0, 1]])
Xw = np.c_[rg.uniform(-2, 2, (200, 2)), rg.uniform(3, 8, 200)]


def proj(T_cw, X):
    Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
    return (Xc[:, :2] / Xc[:, 2:]) * 458.0 + [376, 240] + rg.normal(0, 0.5, (len(X), 2))


u1 = proj(np.eye(4), Xw)
rh = {}
for name, T in (("rot", pose.make_T(pose.rotvec_to_R([0, np.radians(5), 0]), np.zeros(3))),
                ("trans", pose.make_T(np.eye(3), np.array([0.3, 0, 0])))):
    rh[name] = vo.two_view_init(u1, proj(T, Xw), Kd)[2]
R.check("D2 pure rotation picks the homography, translation does not", rh["rot"] > 0.45 > rh["trans"],
        f"R_H {rh['rot']:.2f} (rotation), {rh['trans']:.2f} (translation)")
R["d2_rh_rot"] = f"{rh['rot']:.2f}"
R["d2_rh_trans"] = f"{rh['trans']:.2f}"

# ---------------------------------------------------------------- figures and data
R["n_runs"] = len(rep) + len(outs) + len(te_o)
NAMES = {"clean": "clean", "time_offset": "time offset", "intrinsics": "intrinsics", "bias_step": "bias step",
         "dynamic": "moving object", "texture": "texture loss", "dropped": "dropped stream", "false_loop": "false loop"}


def panel_data(o):
    t = o["t"] - o["t"][0]
    w = faults.hp(o["w_cam"])
    dth = np.array([np.linalg.lstsq(B + 1e-9 * np.eye(3), a, rcond=None)[0] for a, B in zip(o["rot_a"], o["rot_B"])])
    proj_ = np.einsum("kj,kj->k", dth, w) / np.maximum(np.linalg.norm(w, axis=1), 1e-9)
    return {"t": t, "tracks": o["n_tracks"], "out": o["out_frac"], "chi": o["imu_chi2"],
            "ba": np.linalg.norm(o["ba"] - o["ba"][20], axis=1), "dt": np.r_[0.1, np.diff(o["t"])],
            "wn": np.linalg.norm(w, axis=1), "rot": proj_ * 1e3, "err": o["truth"]["err_m"] * 1e3}


# interactive data: segment 1 of training, every fault at every ladder magnitude, and its clean run
seg = 1
series = {"clean": {"0": {k: np.round(v, 4).tolist() for k, v in panel_data(clean_o[seg]).items()}}}
for f in FAULTS7:
    series[f] = {}
    for c, o in zip(lad_cfg, lad_o):
        if c["fault"] == f and c["seed"] == seg:
            pdict = panel_data(o)
            series[f][str(c["mag"])] = {k: np.round(np.nan_to_num(v, nan=-1), 4).tolist() for k, v in pdict.items()}
            series[f][str(c["mag"])]["loops"] = [[l["i"], l["j"], round(l["chi2"], 2), l["false"]] for l in o["loops"]]
series["clean"]["0"] = {k: np.round(np.nan_to_num(np.asarray(v, float), nan=-1), 4).tolist()
                        for k, v in panel_data(clean_o[seg]).items()}
series["clean"]["0"]["loops"] = [[l["i"], l["j"], round(l["chi2"], 2), l["false"]] for l in clean_o[seg]["loops"]]
R.data("atlas_series", {"series": series, "bound": chi2.ppf(0.99, 6), "th": model["th"], "names": NAMES})

# exercise data: six time-offset runs and four loop sets, fixed
ex_to = [(s, o) for s, o, _ in lad("time_offset", 0.010, (0, 1, 2))] + [(s, clean_o[s]) for s in (3, 4, 5)]
ex = {"offset": [{"rot_a": o["rot_a"].tolist(), "rot_B": o["rot_B"].tolist(), "w_cam": o["w_cam"].tolist()}
                 for _, o in ex_to],
      "loops": [[l["chi2"] for l in o["loops"]] for _, o, _ in lad("false_loop", 0.3, (0, 1))]
      + [[l["chi2"] for l in o["loops"]] for o in clean_o[:2]],
      "ref_ms": model["ref"]["offset_ms"], "th_ms": model["th"]["offset_dev"]}
R.data("exercise", ex)
for i, (_, o) in enumerate(ex_to):
    d = faults.offset_estimate(o["rot_a"], o["rot_B"], o["w_cam"]) * 1e3
    R[f"ex_to{i}_ms"] = round(d, 3)
    R[f"ex_to{i}_verdict"] = "offset" if abs(d - ex["ref_ms"]) > ex["th_ms"] else "none"
for i, xs in enumerate(ex["loops"]):
    R[f"ex_loop{i}_verdict"] = "false loop" if faults.loop_test(xs).any() else "none"

# figure: every fault at m* on training segment 1, in the one output that is meant to show it
OUTPUT = {"time_offset": ("rot", "rotational residual (mrad)"), "intrinsics": ("chi", r"IMU $\chi^2$"),
          "bias_step": ("ba", r"change of $b_a$ since 2 s (m/s²)"), "dynamic": ("out", r"share of $|r| > 3$ px"),
          "texture": ("tracks", "tracks per keyframe"), "dropped": ("dt", "keyframe interval (s)"),
          "false_loop": ("loops", r"loop $\chi^2$ before the solve")}
fig, ax = plt.subplots(2, 4, figsize=(11, 5))
for a, f in zip(ax.ravel(), FAULTS7):
    k = mstar[f] if mstar[f] is not None else 2
    o = next(o for c, o in zip(lad_cfg, lad_o) if c["fault"] == f and c["seed"] == seg and c["mag"] == ladder(f, seg)[k])
    key, label = OUTPUT[f]
    pf, pcl = panel_data(o), panel_data(clean_o[seg])
    if key == "loops":
        lp = [(l["j"], l["chi2"], l["false"]) for l in o["loops"]]
        a.plot(*zip(*[(o["t"][j] - o["t"][0], x) for j, x, bad in lp if not bad]), "o", color="#8a8a8a", ms=4)
        a.plot(*zip(*[(o["t"][j] - o["t"][0], x) for j, x, bad in lp if bad]), "^", color=C[0], ms=9)
        a.axhline(chi2.ppf(0.99, 6), color=C[1], ls="--", lw=1)
    elif key == "rot":
        a.plot(pcl["wn"][20:], pcl[key][20:], "o", color="#8a8a8a", ms=2.5, alpha=0.7)
        a.plot(pf["wn"][20:], pf[key][20:], "^", color=C[0], ms=3, alpha=0.7)
    else:
        a.plot(pf["t"], pf[key], color=C[0], lw=1.3)
        a.plot(pcl["t"], pcl[key], color="#8a8a8a", lw=0.9, ls="--")
    if key in ("chi", "loops"):
        a.set_yscale("log")
    if key == "loops":
        a.set_ylim(3, 60); a.set_yticks([3, 10, 30], ["3", "10", "30"]); a.minorticks_off(); a.set_xlim(0, 30)
    a.set_title(NAMES[f]); a.set_ylabel(label, fontsize=9)
    a.set_xlabel("high-passed rate (rad/s)" if key == "rot" else "time in segment (s)", fontsize=9)
a = ax.ravel()[-1]
a.axis("off")
for args, kw in (([], dict(color=C[0], marker="^", label="with the fault")), ([], dict(color="#8a8a8a", marker="o", ls="--", label="without it")),
                 ([], dict(color=C[1], ls="--", label="99 % bound"))):
    a.plot(args, args, **kw)
a.legend(loc="center", fontsize=10)
fig.tight_layout()
R.fig(fig, "atlas_panels")

# figure: answerability, the own feature against magnitude, clean band
AXES = {"time_offset": ("offset (s)", "estimated offset (ms)"), "intrinsics": ("error: focal (%), $k_1$ (×100)", "change of radial ratio"),
        "bias_step": ("step (m/s²)", r"change of $b_a$ in 3 s (m/s²)"), "dynamic": ("points on the object", "largest outlier share"),
        "texture": ("strip left of the image", "fewest tracks (share)"), "dropped": ("gap (s)", "longest interval (keyframes)"),
        "false_loop": ("loop error (m)", r"largest loop $\chi^2$ / bound")}
fig, ax = plt.subplots(2, 4, figsize=(11, 5.4))
for a, f in zip(ax.ravel(), FAULTS7):
    key = OWN[f][0]
    cvals = [faults.features(g, model["ref"])[key] for g in clean_sig]
    a.axhspan(min(cvals), max(cvals), color="#dddddd", lw=0)
    a.axhline(model["th"][key], color=REF, ls="--", lw=1)
    for s in range(6):
        ms_ = ladder(f, s)
        v = [faults.features(next(g for c, g in zip(lad_cfg, lad_sig) if c["fault"] == f and c["seed"] == s
                                  and c["mag"] == m), model["ref"])[key] for m in ms_]
        k1 = f == "intrinsics" and s % 2                          # odd segments get a k1 error, even ones a focal error
        a.plot(range(3), v, marker="^" if k1 else "o", ms=4, lw=1, color=C[1] if k1 else C[0], ls="--" if k1 else "-")
    a.set_xticks(range(3), [f"{m:g}" for m in ladder(f, 0)] if f != "intrinsics" else ["1, 0.5", "2, 1", "4, 2"])
    a.set_title(NAMES[f]); a.set_xlabel(AXES[f][0], fontsize=9); a.set_ylabel(AXES[f][1], fontsize=9)
    if key in ("loop_max", "imu_chi2"):
        a.set_yscale("log")
a = ax.ravel()[-1]
a.axis("off")
a.plot([], [], "o-", color=C[0], label="one segment")
a.plot([], [], "^--", color=C[1], label="one segment, $k_1$ error")
a.plot([], [], "--", color=REF, lw=1, label="threshold")
a.fill_between([], [], color="#dddddd", label="six clean runs")
a.legend(loc="center", fontsize=10)
fig.tight_layout()
R.fig(fig, "atlas_answer")

# figure: time-offset signature
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
o_c, o_t = clean_o[seg], next(o for c, o in zip(lad_cfg, lad_o) if c["fault"] == "time_offset" and c["seed"] == seg
                             and c["mag"] == 0.020)
for o, lbl, col, mk in ((o_c, "clean", REF, "o"), (o_t, "20 ms offset", C[0], "^")):
    pdd = panel_data(o)
    w = faults.hp(o["w_cam"])[20:]
    dth = np.array([np.linalg.lstsq(B + 1e-9 * np.eye(3), a, rcond=None)[0] for a, B in zip(o["rot_a"], o["rot_B"])])[20:]
    ax[0].scatter(w[:, 1], dth[:, 1] * 1e3, s=5, color=col, marker=mk, alpha=0.6)
    d = faults.offset_estimate(o["rot_a"], o["rot_B"], o["w_cam"])
    xs = np.linspace(w[:, 1].min(), w[:, 1].max(), 2)
    ax[0].plot(xs, d * xs * 1e3, color=col, lw=1.8, marker=mk, ms=0, label=f"{lbl}: slope {d * 1e3:.1f} ms")
ax[0].set_xlabel("high-passed rate about camera y (rad/s)")
ax[0].set_ylabel("rotational residual about y (mrad)")
offs = {m: [g["offset_ms"] for s, _, g in lad("time_offset", m)] for m in LADDER["time_offset"]}
lg = ax[0].legend(fontsize=9, loc="lower right", markerscale=1)
for h, mk in zip(lg.legend_handles, "o^"):
    h.set_marker(mk); h.set_markersize(5)
dots = [(0, [g["offset_ms"] for g in clean_sig])] + [(m * 1e3, offs[m]) for m in LADDER["time_offset"]]
for x, v in dots:
    ax[1].plot(x + np.linspace(-0.4, 0.4, len(v)), v, "o", color=C[0], ms=5, alpha=0.8, label="one segment" if x == 0 else None)
ax[1].plot([0, 20], [c_off, c_off + 20], color=C[1], ls="--", label="all of the injected offset")
ax[1].set_xticks([0, 5, 10, 15, 20]); ax[1].set_xlabel("injected offset (ms)")
ax[1].set_ylabel("estimated offset (ms)")
ax[1].legend(fontsize=9)
fig.tight_layout()
R.fig(fig, "atlas_timeoffset")

# figure: confusion matrix
fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=6)
for i in range(8):
    for j in range(8):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] >= 4 else REF)
ax.set_xticks(range(8)); ax.set_yticks(range(8))
ax.set_xticklabels([NAMES[f] for f in lab], rotation=40, ha="right")
ax.set_yticklabels([NAMES[f] for f in lab])
ax.set_xlabel("diagnosed"); ax.set_ylabel("injected")
ax.grid(False)
R.fig(fig, "atlas_confusion")

# figure: false loops
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.scatter(np.zeros(len(true_x)) + rng.uniform(-0.15, 0.15, len(true_x)), true_x, s=8, color=REF, label="true loops")
for i, m in enumerate(LADDER["false_loop"]):
    ax.scatter(np.full(6, i + 1) + rng.uniform(-0.1, 0.1, 6), fl[m], s=14, color=C[0], marker="^")
ax.axhline(chi2.ppf(0.99, 6), color=C[1], ls="--")
ax.text(3.3, chi2.ppf(0.99, 6), "99 % bound", va="bottom", ha="right", fontsize=8, color=REF)
ax.set_yscale("log")
ax.set_xticks(range(4)); ax.set_xticklabels(["true loops"] + [f"false, {m} m" for m in LADDER["false_loop"]])
ax.set_ylabel("loop against odometry, chi^2")
R.fig(fig, "atlas_falseloop")

# figure: the mystery run, without its label
pdd = panel_data(myst)
fig, ax = plt.subplots(2, 4, figsize=(13, 5.2))
for a, (key, title) in zip(ax.ravel(), [("tracks", "tracks per keyframe"), ("dt", "keyframe interval (s)"),
                                        ("out", "share of |r| > 3 px"), ("chi", "IMU factor chi^2"),
                                        ("ba", "|b_a - b_a at 2 s| (m/s^2)")]):
    a.plot(pdd["t"], pdd[key], color=REF, lw=0.9)
    a.set_title(title)
    a.set_xlabel("time in segment (s)")
    if key == "chi":
        a.set_yscale("log")
    if key == "dt":
        a.set_ylim(0, max(0.3, 1.2 * pdd["dt"].max()))
a = ax[1, 1]
a.scatter(pdd["wn"][20:], pdd["rot"][20:], s=5, color=REF)
a.set_title("rotational residual against rate")
a.set_xlabel("|high-passed rate| (rad/s)"); a.set_ylabel("mrad")
a = ax[1, 2]
lx = [l["chi2"] for l in myst["loops"]]
a.scatter(range(len(lx)), lx, color=REF, s=16)
a.axhline(chi2.ppf(0.99, 6), color=C[1], ls="--")
a.text(0, chi2.ppf(0.99, 6), "99 % bound", va="bottom", fontsize=8)
a.set_yscale("log"); a.set_title("loop against odometry, chi^2"); a.set_xlabel("loop")
a = ax[1, 3]
a.plot(pdd["t"][:len(myst["ms"])], myst["ms"][:len(pdd["t"])], color=REF, lw=0.7)
a.set_title("processing time per keyframe (ms)"); a.set_xlabel("time in segment (s)")
fig.tight_layout()
R.fig(fig, "atlas_mystery")
if (HERE / "gate_cause.json").exists() and not SMOKE:
    R.add_diagnostic("gate_cause")                 # why P5 and B1 moved on 28 December 2026 (gate_cause.py, not a check here)
R["minutes"] = f"{(time.time() - T0) / 60:.1f}"
R.write()
