"""Diagnostic (2026-12-22): does the 50-iteration cap cost chapter 26's odometry accuracy? Not a check.

Two questions, on the same frames as M4 with the lab's settings:
  chain       the whole odometry with the cap at 50, 200 and 10: does the trajectory score change?
  same start  in the cap-50 run, every fifth capped frame is registered again from the same guess and map, 200 iterations.
              "shift": distance between the 50th and the 200th pose. "wander": largest distance between any two of the
              last 50 poses. A frame that was merely slow stops before 200 and has a shift larger than its wander; a frame
              in a limit cycle (points whose five neighbours alternate) never stops and shifts by no more than it wanders.
A third part serves M4's other weakness, that it rests on the sequence it was developed on. No other KITTI sequence with
Velodyne scans is on this machine, but the settings were developed on frames 0 to 699 (ledger, D1 to D3) and the smoke
run used 0 to 1199, so frames 1200 to 4540 are new to them. KISS-ICP runs on the same scans, and both are scored there alone,
and on stretches of 320 m, whose spread says how much one short new drive could decide.
Known answer: the cap-50 row must give M4's own t_err, r_err and share of capped frames (results.json, full run).
Prediction, before the run: limit cycles, shifts under 1 mm, and trajectory scores that agree to 0.01 percentage points.
Run: python chapters/26-lidar-3d/cap_cause.py [--smoke]   (frames 0 to 899; the full run writes cap_cause.json
and the cap_ values of results.json)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import diagnostic
from slamfoundry import datasets, lio, pose
from slamfoundry import eval as ev

SMOKE = "--smoke" in sys.argv
EVERY = 5                                               # every fifth capped frame is continued to 200 iterations
TC = datasets.kitti_poses("00")
NF = 900 if SMOKE else len(TC)
TC = TC[:NF]
TR = datasets.kitti_calib("00")["T_cam0_velo"]
step = lio.scan_to_map


def scan(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    r = np.linalg.norm(X, axis=1)
    return lio.kitti_vertical_correction(X[(r > 2.5) & (r < 100)])


def gap(A, B):
    """(mm, mdeg) between two poses."""
    E = pose.inv_T(A) @ B
    return 1e3 * np.linalg.norm(E[:3, 3]), 1e3 * np.degrees(pose.rotation_angle(E[:3, :3]))


def run_kiss():
    """validate.py's run_kiss: KISS-ICP 1.3.0, default configuration, after the correction its KITTI reader applies."""
    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP
    from kiss_icp.pybind import kiss_icp_pybind as kp
    k, poses = KissICP(load_config(None)), []
    for i in range(NF):
        X = datasets.kitti_velodyne(i)[:, :3].astype(np.float64)
        k.register_frame(np.asarray(kp._correct_kitti_scan(kp._Vector3dVector(X))), np.array([]))
        poses.append(k.last_pose.copy())
    return np.array(poses)


def errors(P, a=0, b=None):
    """KITTI's (t %, r deg/100 m) on frames a to b of a Velodyne trajectory."""
    s = ev.kitti_segment_errors(TC[a:b], (TR @ P @ pose.inv_T(TR))[a:b])
    return 100 * s[:, 2].mean(), float(np.degrees(s[:, 3].mean()) * 100)


def run(cap):
    if cap == "kiss":
        return cap, run_kiss(), [], np.array([])
    capped, seen = [], 0

    def capped_step(src, lmap, T0, md):
        nonlocal seen
        T, info = step(src, lmap, T0, md, max_iter=cap)
        seen += info["iterations"] == cap
        if cap == 50 and info["iterations"] == 50 and seen % EVERY == 0:
            Tl, li = step(src, lmap, T0, md, max_iter=150)
            stopped, tail = li["iterations"] < 150, [Tl]
            while not stopped and len(tail) <= 50:                 # one iteration at a time, to keep every pose
                Tl, _ = step(src, lmap, tail[-1], md, max_iter=1)
                tail.append(Tl)
                stopped = max(gap(tail[-2], Tl)) < 1e-3
            t = np.array([X[:3, 3] for X in tail])
            wander = 0.0 if stopped else 1e3 * max(np.linalg.norm(t - x, axis=1).max() for x in t)
            capped.append((*gap(T, tail[-1]), wander, float(stopped)))
        return T, info
    lio.scan_to_map = capped_step                                    # Odometry.step looks the name up at each call
    od = lio.Odometry(max_dist=1.0, lmap=lio.LocalMap(0.5, 2))
    for i in range(NF):
        od.step(scan(i))
    return cap, np.array(od.poses), od.iters, np.array(capped)


if __name__ == "__main__":
    OUT = {"frames": NF}
    with Pool(3) as p:
        res = {c: r for c, *r in p.map(run, [50, 200, 10, "kiss"], chunksize=1)}
    lo, kiss = res[50][0], res.pop("kiss")[0]
    new = 450 if SMOKE else 1200
    for nm, P in (("lo", lo), ("kiss", kiss)):
        OUT[f"{nm}_all"], OUT[f"{nm}_new"] = ([round(x, 4) for x in errors(P, a)] for a in (0, new))
    dist, cut = ev.path_length(TC), []
    while dist[-1] - (dist[cut[-1]] if cut else 0) >= 320:
        cut.append(int(np.searchsorted(dist, (dist[cut[-1]] if cut else 0) + 320)))
    cut = [0] + cut
    lr = np.array([[np.log(x / y) for x, y in zip(errors(lo, a, b), errors(kiss, a, b))] for a, b in zip(cut[:-1], cut[1:])])
    OUT["stretch_320m"] = dict(n=len(lr), ratio_t=[round(float(x), 2) for x in np.exp(np.sort(lr[:, 0]))],
                               sd_log_ratio_t=round(float(lr[:, 0].std(ddof=1)), 3), sd_log_ratio_r=round(float(lr[:, 1].std(ddof=1)), 3))
    for c, (P, it, cap) in res.items():
        E = TR @ P @ pose.inv_T(TR)
        s = ev.kitti_segment_errors(TC, E)
        OUT[f"cap{c}"] = dict(t=round(100 * s[:, 2].mean(), 4), r=round(float(np.degrees(s[:, 3].mean()) * 100), 5),
                              ate_m=round(float(ev.ate(TC, ev.align(TC, E, "se3")[0])[1]), 3),
                              capped_pct=round(100 * float(np.mean(np.array(it) >= c)), 1))
        if len(cap):
            q = lambda x: [round(float(v), 4) for v in np.percentile(x, [50, 95, 100])]
            OUT["same_start"] = dict(n=len(cap), shift_mm=q(cap[:, 0]), shift_mdeg=q(cap[:, 1]), wander_mm=q(cap[:, 2]),
                                     stopped_by_200=int(cap[:, 3].sum()))
    print(json.dumps(OUT, indent=1))
    if not SMOKE:
        S, C50 = OUT["same_start"], OUT["cap50"]
        V = {"cap_n": S["n"], "cap_shift_med_mm": f"{S['shift_mm'][0]:.2f}", "cap_shift_p95_mm": f"{S['shift_mm'][1]:.2f}",
             "cap_shift_max_mm": f"{S['shift_mm'][2]:.1f}", "cap_shift_med_mdeg": f"{S['shift_mdeg'][0]:.2f}",
             "cap_shift_p95_mdeg": f"{S['shift_mdeg'][1]:.2f}", "cap_wander_med_mm": f"{S['wander_mm'][0]:.2f}",
             "cap_stopped_later_pct": f"{100 * S['stopped_by_200'] / S['n']:.0f}"}
        for c in (10, 50, 200):
            V |= {f"cap_{c}_t": f"{OUT[f'cap{c}']['t']:.3f}", f"cap_{c}_r": f"{OUT[f'cap{c}']['r']:.4f}",
                  f"cap_{c}_ate_m": f"{OUT[f'cap{c}']['ate_m']:.2f}", f"cap_{c}_pct": f"{OUT[f'cap{c}']['capped_pct']:.0f}"}
        for nm in ("lo", "kiss"):
            V |= {f"cap_new_{nm}_t": f"{OUT[nm + '_new'][0]:.2f}", f"cap_new_{nm}_r": f"{OUT[nm + '_new'][1]:.3f}"}
        V |= {"cap_new_from": new, "cap_new_ratio_t": f"{OUT['lo_new'][0] / OUT['kiss_new'][0]:.2f}",
              "cap_new_ratio_r": f"{OUT['lo_new'][1] / OUT['kiss_new'][1]:.2f}", "cap_str_n": len(lr),
              "cap_str_min": f"{OUT['stretch_320m']['ratio_t'][0]:.2f}", "cap_str_max": f"{OUT['stretch_320m']['ratio_t'][-1]:.2f}"}
        diagnostic(__file__, V)
        print(json.dumps(V, indent=1))
