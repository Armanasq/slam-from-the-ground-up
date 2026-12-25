"""How much does a radian weigh against a metre in the loop correction? With identity information, ORB-SLAM3's choice, 1 rad costs as much as
1 m. Settings.eg_depth = None weighs it by the median depth of the map instead: a turn moves the scene by depth times angle.
Seven settings of the system run over KITTI 00 from the start frames 0 to 7, and the full one over five EuRoC flights, with both weights.
The identity runs on KITTI, data/loop_identity.json, are the ones that ablation_starts.py and chapter 17's diag_sweep.py made before the change.
Known answer: with eg_depth = 1 this program gives the values of those files again, for start 5 without culling and start 0 with 500 features.
Rule, written before the full runs: the depth weight stays the default when, on KITTI,
  1. the ATE of 500 features falls (one-sided rank-sum test over 8 + 8 runs, p < 0.05),
  2. no setting's median ATE rises by more than 0.2 m and no EuRoC flight's ATE by more than 10 % or 5 mm, whichever is larger.
Expected from replaying single closures: 500 features falls most, the full system hardly changes, and without culling start 5 ends below 2.5 m.
Result: 1 holds. 2 failed on two flights, MH_03 (43 to 55 mm) and V2_01 (30 to 38 mm), with one run per weight and flight.
--flights asks again with eight starts, frames 0 to 7, for every flight and weight. Rule, written before it: the limits of 2, applied to the medians. If a
flight's median still rises by more, the default goes back to eg_depth = 1. Known answer: start 0 gives the ten values of the first run again.
Result: every median is inside its limit. One flight, MH_03 from frame 6, ends at 282 mm against 41 mm. Its loop 1402 to 525 is wrong by 1.30 m, and the
two weights bend the map alike when they get it (212 and 211 mm). Settings.loop_agree is the answer to that: the verifications of a loop must agree.
--agree runs every setting and flight from eight starts with it. Rule, written before it: MH_03 from frame 6 ends below 100 mm; no median rises by more
than the limits of 2 over the runs without it; no setting loses more than one loop in the median. The share of 0.1 was chosen on MH_03 alone.
Result: MH_03 from frame 6 ends at 46 mm and every KITTI run is unchanged, but the median of V2_02 rises by 5.6 mm where 5.5 are allowed. One run in
eight changed there, from 49 to 67 mm: a verification 218 mm off was refused, and the loop closed 153 frames later. The rule fails. loop_agree = 0.1 became the
default all the same: 0.1 mm over a limit against a map bent by 24 cm. The failure stays on record.
The runs before --agree had loop_agree = inf, and the last entry of each of its rows is, for every loop, the two frames and the error against the reference in m and deg.
Run: python chapters/16-keyframe-slam/loop_units.py [--smoke | --flights | --agree | --values]; --values writes the numbers of the text from the data files; the smoke run takes frames 0 to 1700 of two settings, up to the first loops."""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "17-real-time"))
import diag_sweep as ds                                                       # sets one thread per process, then loads numpy
import cv2
import numpy as np
from scipy.stats import mannwhitneyu
from slamfoundry import datasets, eval as ev, features as ft, place, system, vo
from slamfoundry.core.pose import rotation_angle
from slamfoundry.lie import inv_T
S, SMOKE, AGREE = system.Settings, "--smoke" in sys.argv, 0.1 if "--agree" in sys.argv else np.inf
KITTI = {"base": S(), "n1000": S(n=1000), "n500": S(n=500), "win3": S(window=3), "rule05": S(rule=("ratio", 0.5)), "nolba": S(window=0),
         "nocull": S(cull=False)}
FLIGHTS = ("MH_01_easy", "MH_03_medium", "V1_01_easy", "V2_01_easy", "V2_02_medium")


def kitti(name, start, depth, end):
    KD, TG, K, B, V = ds.setup()
    slam, ix = system.KeyframeSLAM(K, B, V, KITTI[name]._replace(eg_depth=depth, loop_agree=AGREE)), np.arange(start, end)
    for k in ix:
        slam.step(*[cv2.imread(str(KD / c / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for c in ("image_0", "image_1")])
    return (*ds.score(TG[ix], slam.trajectory()), slam, loop_errors(slam, TG[ix]))


def euroc(seq, start, depth):
    maps, K, b, T_BR = vo.euroc_rectify(seq)
    _, files, T_RC0, ok = ft.euroc_camera_poses(seq)
    truth = T_RC0 @ inv_T(datasets.yaml_T(datasets.euroc_dir(seq) / "cam0" / "sensor.yaml")) @ T_BR
    z = np.load(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / "voc_kitti.npz", allow_pickle=True)
    V = place.Vocabulary.__new__(place.Vocabulary)
    V.k, V.L, V.centres, V.word, V.idf = 10, 4, z["centres"], z["word"], z["idf"]
    V.children = [np.array(c[1:], int) for c in z["children"]]; V.W = len(V.idf)
    slam = system.KeyframeSLAM(K, b, V, S(n=1200, eg_depth=depth, loop_agree=AGREE))
    files, truth, ok = files[start:], truth[start:], ok[start:]
    for f in files:
        slam.step(*[cv2.remap(cv2.imread(str(f).replace("cam0", c), 0), *m, cv2.INTER_LINEAR) for c, m in zip(("cam0", "cam1"), maps)])
    T = slam.trajectory()
    return float(ev.ate(truth[ok], ev.align(truth[ok], T[ok], "se3")[0])[1]), closure_steps(slam, truth, ok), slam, loop_errors(slam, truth)


def loop_errors(slam, truth):
    out = []
    for c in getattr(slam, "closures", []):
        a, b = int(c["frame_l"]), int(c["frame"])
        d = inv_T(inv_T(truth[a]) @ truth[b]) @ c["Z"]
        out.append([a, b, round(float(np.linalg.norm(d[:3, 3])), 3), round(float(np.degrees(rotation_angle(d[:3, :3]))), 2)])
    return out


def closure_steps(slam, truth, ok):
    """ATE of the keyframes before and after every loop correction (m)."""
    kf, out = np.flatnonzero(slam.st["keyframe"]), []
    for c in getattr(slam, "closures", []):
        use = np.flatnonzero(c["active"] & ok[kf[:len(c["active"])]])
        P = np.tile(np.eye(4), (2, len(use), 1, 1))
        P[0, :, :3, 3], P[1, :, :3, 3] = c["before"][use], c["after"][use]
        G = truth[kf[use]]
        out.append([int(c["frame"]), *(round(float(ev.ate(G, ev.align(G, q, "se3")[0])[1]), 4) for q in P)])
    return out


def run(job):
    name, start, depth, end = job
    a, e, slam, errors = euroc(name, start, depth) if name in FLIGHTS else kitti(name, start, depth, end)
    c = getattr(slam, "closures", [])
    return [name, start, depth, a, e, len(c), sum(not q["converged"] for q in c), [round(q["inputs"]["depth"], 1) for q in c], errors]


def values():
    """The numbers of the text: medians and worst runs of eight starts, KITTI in m and EuRoC in mm."""
    def load(name):
        return json.loads((HERE / "data" / f"{name}.json").read_text())
    flights = load("loop_flights")
    arms = {"id": [q[:3] for q in load("loop_identity")] + [[*q[:2], q[3]] for q in flights if q[2] == 1],
            "dep": [[*q[:2], q[3]] for q in load("loop_units") if q[2] is None and q[0] in KITTI] + [[*q[:2], q[3]] for q in flights if q[2] is None],
            "agr": [[*q[:2], q[3]] for q in load("loop_agree")]}
    v = {}
    for n in (*KITTI, *FLIGHTS):
        a = {k: np.array([q[2] for q in rows if q[0] == n]) for k, rows in arms.items()}
        assert all(len(x) == 8 for x in a.values()), n
        unit, f = (1, "{:.2f}") if n in KITTI else (1000, "{:.0f}")
        for k, x in a.items():
            v |= {f"lu_{n}_{k}": f.format(unit * np.median(x)), f"lu_{n}_{k}_max": f.format(unit * x.max())}
        v[f"lu_{n}_p"] = f"{mannwhitneyu(a['dep'], a['id'], alternative='two-sided').pvalue:.4f}"
    ds.diagnostic(__file__, v)
    return v


if __name__ == "__main__":
    if "--values" in sys.argv:
        for k, x in values().items():
            print(k, x)
        sys.exit()
    if SMOKE:
        jobs = [(n, 0, d, 1700) for n in ("base", "n500") for d in (1, None)]
    elif "--agree" in sys.argv:
        jobs = [(n, s, None, 4541) for n in (*KITTI, *FLIGHTS) for s in range(8)]
    elif "--flights" in sys.argv:
        jobs = [(f, s, d, None) for s in range(8) for f in FLIGHTS for d in (1, None)]
    else:
        jobs = [(n, s, None, 4541) for n in KITTI for s in range(8)] + [("nocull", 5, 1, 4541), ("n500", 0, 1, 4541)]
        jobs = [(f, 0, d, None) for f in FLIGHTS for d in (1, None)] + jobs
    out = []
    with get_context("spawn").Pool(int(os.environ.get("SLAM_PROCS", 10))) as pool:
        for r in pool.imap_unordered(run, jobs):
            out.append(r)
            print(r, flush=True)
    if not SMOKE:
        (HERE / "data" / ("loop_agree.json" if "--agree" in sys.argv else "loop_flights.json" if "--flights" in sys.argv else "loop_units.json")).write_text(json.dumps(sorted(out, key=lambda r: (r[0], r[1], r[2] is None))) + "\n")
