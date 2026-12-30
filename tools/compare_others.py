"""SLAMFoundry against other systems on this machine, on the same data, scored by the same code: KISS-ICP, ORB-SLAM3 (stored runs) and GTSAM.
Measurement only: every system has its own defaults. Each comparison says what is matched and what is not, and goes into docs/benchmarks.json.

usage: python tools/compare_others.py kiss|orbslam3|graphs [--traj DIR] [--jobs J] [--smoke] [--no-record]
       python tools/compare_others.py times [--smoke]                 one core, nothing else running; refuses above a load of 4

kiss      lio.Odometry and KISS-ICP (pip install kiss-icp) on the whole of KITTI 00, 09 and 10, 5 draws each (draw d starts at scan d), no loop closing
          and no sweep correction on either side, one thread each. KISS-ICP crops to 100 m, which drops nothing of 00 (checked; the page says what of the others).
          Twice: on the scans as they are, and with KITTI's vertical beam angle corrected on both sides (ours by
          lio.kitti_vertical_correction, theirs by the function of its KITTI reader).
orbslam3  the stored trajectories of $SLAM_EXTRA/orbslam3_runs (chapters 16, 20 and 35 say how they were made) against KeyframeSLAM and
          StereoInertial: KITTI 00, 09 and 10, EuRoC V2_01 and V2_02, and V2_03 for StereoInertial. ORB-SLAM3 was not run on V1_01, MH_01 or MH_03.
graphs    solve.solve against GTSAM's Levenberg-Marquardt (batch) and iSAM2 (one update per pose) on $SLAM_EXTRA/g2o.
--traj DIR: the folder of `benchmark.py --keep DIR` (the EuRoC runs in it are used) and where missing runs are made. A file that is there
is used only if the {stem}.stamp.json beside it says it was made of what is asked (benchmark.stamp; KISS-ICP's runs also its version and
this file) and the library has no changes; else it is made again.

The smoke tests, --smoke, fixed before the first run. All: every error equals evo's, computed from the same trajectories, to 1e-6 m.
kiss: 200 scans; no point of them lies at 0 m or beyond 100 m, and the two corrections of the vertical angle agree to 1e-9 m on them. The
full run also asks that KISS-ICP with the correction, draw 0, has a KITTI translation error on 00 in 0.40 to 0.65 % (the authors publish
0.50 % over KITTI 00-10 with it).
orbslam3: every stamp of a stored trajectory is one of the images it was fed (1 microsecond), and the median ATE of V2_01 on all its
frames is within a factor 1.5 of the paper's (stereo 4.1 cm, stereo-inertial 3.2 cm, Campos et al. 2021, Table II).
graphs: on a graph without noise all three end at a cost below 1e-12; in space, the cost of our answer by GTSAM's own Logmap equals the
one our solver reports, to 1e-9."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import benchmark as b                                                    # noqa: E402
from slamfoundry import compare, datasets, score                         # noqa: E402
from slamfoundry.core.pose import inv_T                                  # noqa: E402
from slamfoundry.core.types import Trajectory                            # noqa: E402
from slamfoundry.io import euroc, kitti, tum                             # noqa: E402

DRAWS, ALL = 5, b.ALL                                                    # ALL: more frames than any recording
SAME = 1_000_000                                                         # ns: two systems' stamps of one image
KITTI = "00", "09", "10"                                                 # the last two held out until the comparisons of 2026-12-30
G2O = "intel", "manhattan", "parking-garage", "sphere2500"
PAPER = {"st": 0.041, "si": 0.032}                                       # ORB-SLAM3 on V2_01, m


def check(passed, what):
    print(("PASS  " if passed else "FAIL  ") + what, flush=True)
    if not passed:
        raise SystemExit(1)


def record_section(key, section, write):
    section.update(version=b.version(), date=str(datetime.date.today()))
    section["text"] = [f"Commit {section['version']['commit']}{' with changes' if section['version']['uncommitted'] else ''}, "
                       f"{section['date']}.", "", *section["text"]]
    for t in section.get("tables", []):
        print(" | ".join(t["header"]))
        for r in t["rows"]:
            print(" | ".join(str(x) for x in r))
    if not write:
        return
    import benchmark_page
    path = ROOT / "docs" / "benchmarks.json"
    record = json.loads(path.read_text())
    record.setdefault("compared", {})[key] = section
    score.to_json(json.loads(b._clean(json.dumps(record))), path)
    benchmark_page.write()


# ---------- trajectories: ours, theirs, and the frames both have ----------

def run_ours(traj, jobs, todo):
    """todo: (pipeline, sequence, draw). Makes the trajectory files that are not there as asked (b.made), KITTI 00 whole."""
    def one(w):
        pipeline, sequence, draw = w
        folder = traj / "full" if sequence.startswith("kitti") else traj
        stem = b.stem_name(pipeline, sequence, draw)
        if b.made(folder / stem, b.stamp(pipeline, sequence, ALL, draw)):
            return
        folder.mkdir(parents=True, exist_ok=True)
        r = b.spawn(pipeline, sequence, ALL, folder, draw)
        check(r["status"] == "ok" and not r["score_error"], f"run {stem}: {r.get('error') or r.get('score_error') or 'ok'}")

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, todo))


def ours(traj, pipeline, sequence, draw, part="est"):
    folder = traj / "full" if sequence.startswith("kitti") else traj
    f = folder / f"{b.stem_name(pipeline, sequence, draw)}_{part}.txt"
    return tum.read_trajectory(f, child="cam0" if sequence.startswith("kitti") and pipeline != "lio" else
                               "velo" if pipeline == "lio" else "body") if f.exists() else None


def at(run, images):
    """(which images the run has a pose of, the index of that pose)."""
    k = np.clip(np.searchsorted(run.stamps, images - SAME), 0, len(run.stamps) - 1)
    return np.abs(run.stamps[k] - images) <= SAME, k


def common_frames(runs, images, least=0.5):
    """Cuts every run to the images that all of them have a pose of. A run with poses for less than `least` of the images counts as failed
    (None) and takes no frame from the others. Returns (the runs, the number of common frames, the share of the images each run has)."""
    have = [None if r is None else at(r, images) for r in runs]
    share = [0.0 if h is None else float(h[0].mean()) for h in have]
    good = [s >= least for s in share]
    both = np.logical_and.reduce([h[0] for h, g in zip(have, good) if g] or [np.zeros(len(images), bool)])
    cut = [Trajectory(images[both], r.T[h[1][both]], "world", r.child) if g else None for r, h, g in zip(runs, have, good)]
    return cut, int(both.sum()), share


def evo_apart(ref, runs, errors):
    """The largest difference of an error to evo's ATE of the same two trajectories, m."""
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tum.write_trajectory(f"{tmp}/ref.txt", ref)
        for run, e in zip(runs, errors):
            if run is not None:
                tum.write_trajectory(f"{tmp}/run.txt", run)
                worst = max(worst, abs(b.evo_ate(f"{tmp}/ref.txt", f"{tmp}/run.txt") - e))
    return worst


HEADER = ["sequence", "error", "common frames of fed", "ours", "theirs", "images with a pose, ours / theirs", "verdict", "p",
          "these runs would show"]


def verdict_row(sequence, what, n, fed, v, share, scale=1.0, digits=1):
    e = [b.spread([float(x) if np.isfinite(x) else None for x in side[sequence]]) for side in v.errors]
    who = {"A": "ours better", "B": "**ours worse**", "cannot tell": "cannot tell"}[v.answer]
    failed = [int((~np.isfinite(side[sequence])).sum()) for side in v.errors]
    cells = [_number(x, scale, digits) + (f", {f} failed" if f else "") for x, f in zip(e, failed)]
    detect = f"{100 * (1 - 1 / v.detectable):.0f} % or more" if np.isfinite(v.detectable) else "no difference"
    pct = " / ".join(f"{100 * min(s):.1f} %" for s in share)
    return [sequence, what, f"{n} of {fed}", *cells, pct, who, f"{v.p:.3f}", detect]


def _number(v, scale, digits):
    import benchmark_page
    return benchmark_page.number(v, scale, digits)


def trajectories_verdict(sequence, ref, images, A, B, names):
    """Both sides cut to their common frames, the verdict of compare, checked against evo. KITTI drift too where the sequence has it."""
    cut, n, share = common_frames(A + B, images)
    a, c = cut[:len(A)], cut[len(A):]
    if n < 30:
        check(False, f"{sequence}: {n} common frames")
    ref = ref[np.flatnonzero((ref.stamps >= images[0] - SAME) & (ref.stamps <= images[-1] + SAME))]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        v = compare.compare({sequence: a}, {sequence: c}, {sequence: ref}, names, cover=0.0)
    apart = max(evo_apart(ref, a, v.errors[0][sequence]), evo_apart(ref, c, v.errors[1][sequence]))
    check(apart <= 1e-6, f"{sequence}, {names[0]} and {names[1]}: {n} common frames, errors equal evo's to {apart:.1e} m")
    print(v, flush=True)
    for w in dict.fromkeys(str(w.message) for w in said):
        print("warning ", w)
    sides = share[:len(A)], share[len(A):]
    rows = [verdict_row(sequence, "ATE, cm", n, len(images), v, sides, 100)]
    if sequence.startswith("kitti"):
        def drift(r):
            q = r is not None and score.score(ref, r, "se3", max_diff=b.MAX_DIFF).kitti
            return q[0] if q else np.inf
        d = compare.judge({sequence: [drift(r) for r in a]}, {sequence: [drift(r) for r in c]}, names)
        rows.append(verdict_row(sequence, "KITTI translation, %", n, len(images), d, sides, 1, 2))
    return rows


# ---------- KISS-ICP ----------

def kiss_one(seq, draw, n, corrected, system, out):
    """One run of KISS-ICP, or of lio.Odometry (system "lio"), over KITTI `seq` in this process: the trajectory as TUM file `out`.txt, times and facts of the scans
    in `out`.json. corrected: the scans' vertical angle is corrected first, each system by its own function."""
    from slamfoundry import lio, stress
    stamps = kitti.stamps(seq)[:n][draw:]
    facts = {"points": 0, "beyond_100_m": 0, "at_0_m": 0, "load_max": os.getloadavg()[0]}
    ms, t = [], [0.0]

    def scans():
        for k in range(len(stamps)):
            P = datasets.kitti_velodyne(k + draw, seq)[:, :3].astype(float)
            r = np.linalg.norm(P, axis=1)
            facts["points"] += len(P)
            facts["beyond_100_m"] += int((r >= 100).sum())
            facts["at_0_m"] += int((r <= 0).sum())
            if corrected:
                P = lio.kitti_vertical_correction(P) if system == "lio" else _kiss_correction(P)
            if k % 50 == 49:
                facts["load_max"] = max(facts["load_max"], os.getloadavg()[0])
            t[0] = time.perf_counter()
            yield P
            ms.append(1e3 * (time.perf_counter() - t[0]))       # from handing the scan over to asking for the next: register_frame

    if system == "lio":
        odometry = lio.Odometry()
        T = np.array([odometry.step(P) for P in scans()])
    else:
        T = stress.kiss_icp({"scan": (stamps, scans())}).T
    tum.write_trajectory(f"{out}.txt", Trajectory(stamps, T, "world", "velo"))
    facts.update(ms_per_frame_median=float(np.median(ms)), load_max=max(facts["load_max"], os.getloadavg()[0]))
    Path(f"{out}.json").write_text(json.dumps(facts))


def _kiss_correction(P):
    from kiss_icp.pybind import kiss_icp_pybind as k
    return np.asarray(k._correct_kitti_scan(k._Vector3dVector(P)))


def run_kiss(folder, seq, draw, n, corrected=False, system="kiss"):
    out = folder / (f"{system}_{seq}_d{draw}_{n}" + ("_corrected" if corrected else ""))
    also = {"system": system, "corrected": corrected, "compare_others": b.digest(__file__)}
    if system == "kiss":
        from importlib.metadata import version
        also["kiss_icp"] = version("kiss-icp")
    of = b.stamp("lio", f"kitti_{seq}", n, draw, **also)
    if not (b.made(out, of, ".txt") and Path(f"{out}.json").exists()):
        folder.mkdir(parents=True, exist_ok=True)
        Path(f"{out}.stamp.json").unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "one-kiss", seq, str(draw), str(n), str(int(corrected)), system, str(out)]
        p = subprocess.run(cmd, env={**os.environ, **b.ONE_THREAD, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
        check(p.returncode == 0, f"{system} draw {draw}: exit {p.returncode} {p.stderr.strip()[-300:]}")
        Path(f"{out}.stamp.json").write_text(json.dumps(of))
    return tum.read_trajectory(f"{out}.txt", child="velo"), json.loads(Path(f"{out}.json").read_text())


def kiss(a):
    from importlib.metadata import version
    from slamfoundry import lio
    draws = 2 if a.smoke else DRAWS
    folder = a.traj / ("kiss_smoke" if a.smoke else "full")
    folder.mkdir(parents=True, exist_ok=True)
    P = datasets.kitti_velodyne(0, "00")[:, :3].astype(float)
    apart = float(np.abs(lio.kitti_vertical_correction(P) - _kiss_correction(P)).max())
    check(apart <= 1e-9, f"the two corrections of the vertical angle agree to {apart:.1e} m")
    names = "lio.Odometry", "KISS-ICP"
    rows, notes = {"": [], "corrected: ": []}, []
    for seq in KITTI[:1] if a.smoke else KITTI:                  # held-out data are not for a smoke test
        n, sequence = 200 if a.smoke else len(kitti.stamps(seq)), f"kitti_{seq}"

        def mine(d):
            stem, frames = folder / b.stem_name("lio", sequence, d), n if a.smoke else ALL
            if not b.made(stem, b.stamp("lio", sequence, frames, d)):
                r = b.spawn("lio", sequence, frames, folder, d)
                check(r["status"] == "ok" and not r["score_error"], f"lio {seq} draw {d}: {r.get('error') or r.get('score_error') or 'ok'}")
            return tum.read_trajectory(f"{stem}_est.txt", child="velo")

        with ThreadPoolExecutor(a.jobs) as pool:
            A = list(pool.map(mine, range(draws)))
            B, C, D = (list(pool.map(lambda d: run_kiss(folder, seq, d, n, corrected, system), range(draws)))
                       for corrected, system in ((False, "kiss"), (True, "lio"), (True, "kiss")))
        far, points = (max(f[k] for _, f in B) for k in ("beyond_100_m", "points"))
        check(not any(f["at_0_m"] for _, f in B), f"{seq}: no point at 0 m")
        if seq == "00":
            check(not far, f"{points} points of {n} scans, none beyond 100 m: the range limits drop nothing")
        notes.append(f"{seq} {n} scans, {far} of {points} points")
        gt = kitti.poses(seq)
        ref = Trajectory(gt.stamps[:n], gt.T[:n] @ datasets.kitti_calib(seq)["T_cam0_velo"], "world", "velo")
        images = ref.stamps[draws - 1:]                          # the frames every draw was fed
        for title, ours_, theirs in (("", A, B), ("corrected: ", [t for t, _ in C], D)):
            rows[title] += [[title + r[0], *r[1:]] for r in trajectories_verdict(sequence, ref, images, ours_, [t for t, _ in theirs], names)]
        if seq == "00" and not a.smoke:
            t_rel = score.score(ref, D[0][0], "se3", max_diff=b.MAX_DIFF).kitti[0]
            check(0.40 <= t_rel <= 0.65, f"KISS-ICP with its KITTI scan correction, draw 0: {t_rel:.3f} %")
    text = [f"`lio.Odometry` against KISS-ICP {version('kiss-icp')}, KITTI {', '.join(KITTI)}, all scans, {draws} draws each (draw d starts at scan d),",
            "both scored from the same scan on.", "",
            "- Matched: scans, one thread, no loop closing, no sweep correction (KITTI's scans come corrected for motion), poses as given out.",
            "  First table: the scans as they are. Second: the vertical angle of KITTI's",
            "  beams corrected by 0.205 deg on both sides, which KISS-ICP's own KITTI reader does (ours by `lio.kitti_vertical_correction`)",
            "- Not matched: each has its own defaults (KISS-ICP's map voxel is 1 m with 20 points, ours 0.5 m with 2; its threshold adapts,",
            "  ours is fixed)",
            f"- Points beyond KISS-ICP's 100 m, which it drops: {'; '.join(notes)}",
            "- KITTI 00 is development data of SLAMFoundry and a tuning sequence of most LiDAR odometry, and its reference is too long in the first frames.",
            "  09 and 10 were held out: nothing in SLAMFoundry had seen them before this comparison. Whether KISS-ICP's authors tuned on them is not known here",
            ""]
    record_section("1_kiss", {"title": "Against KISS-ICP", "text": text, "tables": [{"header": HEADER, "rows": x} for x in rows.values()]},
                   not (a.smoke or a.no_record))


def orb_runs(folder, sequence, inertial):
    """The stored runs of one folder, as trajectories of the body (EuRoC) or of cam0 (KITTI), and the images they were fed."""
    T_BC = None
    if not (sequence.startswith("kitti") or inertial):                   # a stereo run gives the left camera
        T_BC = datasets.yaml_T(datasets.euroc_dir(sequence) / "cam0" / "sensor.yaml")
    runs, metas = [], []
    for d in sorted(folder.glob("run_*")):
        meta = json.loads((d / "meta.json").read_text())
        if meta["exit"] != 0:
            runs.append(None)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)                 # repeated lines for frames without a pose
            t = tum.read_trajectory(d / "f_traj.txt", child="cam0" if sequence.startswith("kitti") else "body", ns=True)
        if T_BC is not None:
            t = Trajectory(t.stamps, t.T @ inv_T(T_BC), "world", "body")
        runs.append(t)
        metas.append(meta)
    return runs, metas


def orb_loads(metas):
    """The 1-minute loads that meta.json names, as text; ORB-SLAM3 runs at the camera's rate, so a busy machine costs it frames."""
    x = [max(m["load_before"][0], m["load_after"][0]) if "load_before" in m else m.get("load_avg_1m_end") for m in metas]
    x = [v for v in x if v is not None]
    if x and f"{min(x):.0f}" == f"{max(x):.0f}":
        return f"load {x[0]:.0f}"
    return f"load {min(x):.0f} to {max(x):.0f}" if x else "load not recorded, three runs side by side"


def euroc_images(sequence, inertial):
    left, right = ({m.stamp for m in euroc.camera(sequence, c)} for c in ("cam0", "cam1"))
    t = np.array(sorted(left & right), np.int64)
    if inertial:                                                         # StereoInertial starts with the first IMU sample
        imu = euroc.imu(sequence)
        t = t[(t >= imu[0].stamp) & (t <= imu[-1].stamp)]
    return t


def orbslam3(a):
    root = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    flights = ["V2_01_easy"] if a.smoke else ["V2_01_easy", "V2_02_medium"]
    draws = 1 if a.smoke else DRAWS
    todo = [(p, s, d) for p in ("keyframe_slam", "stereo_inertial") for s in flights for d in range(draws)]
    todo += [] if a.smoke else [("keyframe_slam", f"kitti_{k}", d) for k in KITTI for d in range(draws)] + [("stereo_inertial", "V2_03_difficult", d) for d in range(draws)]
    run_ours(a.traj, a.jobs, todo)

    # smoke: stamps are images fed, and V2_01 is where the paper has it
    for mode in ("st", "si"):
        runs, metas = orb_runs(root / mode / "V2_01_easy", "V2_01_easy", mode == "si")
        images = np.array(sorted(m.stamp for m in euroc.camera("V2_01_easy", "cam0")), np.int64)
        off = max(np.abs(images[np.clip(np.searchsorted(images, r.stamps - 1000), 0, len(images) - 1)] - r.stamps).max() for r in runs if r)
        check(off <= 1000, f"ORB-SLAM3 {mode}, V2_01: stamps within {off} ns of an image")
        ref = euroc.groundtruth("V2_01_easy")
        med = float(np.median([score.score(ref, r, "se3", max_diff=b.MAX_DIFF).errors["ate_m"]["rmse"] for r in runs if r]))
        check(PAPER[mode] / 1.5 <= med <= PAPER[mode] * 1.5, f"ORB-SLAM3 {mode}, V2_01: median ATE {100 * med:.2f} cm, paper {100 * PAPER[mode]:.1f} cm")

    tables, text = [], []

    def table(title, pipeline, folders, names, part="est", inertial=False):
        rows, notes = [], []
        for sequence, folder in folders:
            B, metas = orb_runs(root / folder, sequence, inertial)
            A = [ours(a.traj, pipeline, sequence, d, part) for d in range(draws)]
            if sequence.startswith("kitti"):
                images, ref = kitti.stamps(sequence[6:]), kitti.poses(sequence[6:])
            else:
                images, ref = euroc_images(sequence, inertial), euroc.groundtruth(sequence)
            if part in ("keyframes", "smoothed"):                        # only the images that are a keyframe of every draw
                keep = np.logical_and.reduce([at(x, images)[0] for x in A])
                images = images[keep]
            rows.extend(trajectories_verdict(sequence, ref, images, A, B, names))
            notes.append(f"{sequence} {len(B)} runs, {orb_loads(metas)}")
        tables.append({"header": HEADER, "rows": [[f"{title}: {r[0]}", *r[1:]] for r in rows]})
        text.append(f"- {title}: " + "; ".join(notes))

    if a.smoke:
        table("stereo", "keyframe_slam", [("V2_01_easy", "st/V2_01_easy")], ("KeyframeSLAM", "ORB-SLAM3"))
        table("inertial, no loops", "stereo_inertial", [("V2_01_easy", "ch20_noloop/V2_01_easy")], ("StereoInertial", "ORB-SLAM3"), inertial=True)
        table("inertial, both corrected", "stereo_inertial", [("V2_01_easy", "si/V2_01_easy")], ("StereoInertial", "ORB-SLAM3"),
              part="smoothed", inertial=True)
    else:
        table("stereo", "keyframe_slam", [("V2_01_easy", "st/V2_01_easy"), ("V2_02_medium", "st/V2_02_medium"),
                                          ("kitti_00", "ch16/kitti_stereo_lc"), ("kitti_09", "st/kitti_09"), ("kitti_10", "st/kitti_10")], ("KeyframeSLAM", "ORB-SLAM3"))
        ref, errors = kitti.poses("00"), {}
        for folder in ("ch16/kitti_stereo_lc", "ch10/kitti_stereo_lc"):   # the same binary and settings, at two loads
            runs, metas = orb_runs(root / folder, "kitti_00", False)
            errors[orb_loads(metas)] = [100 * score.score(ref, r, "se3", max_diff=b.MAX_DIFF).errors["ate_m"]["rmse"] for r in runs]
        text.append("- KITTI 00, ORB-SLAM3 by the load of the machine, ATE on all its frames: " +
                    "; ".join(f"{load}: {', '.join(f'{e:.0f} cm' for e in es)}" for load, es in errors.items()))
        for title, folder in (("inertial, no loops", "ch20_noloop"), ("inertial, loops", "si")):
            table(title, "stereo_inertial", [(s, f"{folder}/{s}") for s in flights], ("StereoInertial", "ORB-SLAM3"), inertial=True)
        table("inertial, no loops, keyframes", "stereo_inertial", [(s, f"ch20_noloop/{s}") for s in flights],
              ("StereoInertial", "ORB-SLAM3"), part="keyframes", inertial=True)
        table("inertial, both corrected", "stereo_inertial", [(s, f"si/{s}") for s in (*flights, "V2_03_difficult")], ("StereoInertial", "ORB-SLAM3"),
              part="smoothed", inertial=True)
    head = ["ORB-SLAM3 v1.0 (commit 4452a3c, the authors' settings) against `KeyframeSLAM` (stereo) and `StereoInertial`, on the frames that every run of both has a",
            f"pose of; {draws} draws of ours. ORB-SLAM3 was stored for KITTI 00, 09 and 10 and the V2 flights only.", "",
            "- Stereo, matched: images, stereo only, loop closing on, both corrected after the run (ORB-SLAM3 saves no poses as given out, so there",
            "  is no causal comparison)",
            "- Stereo, not matched: ORB-SLAM3 runs at the camera's rate on three threads or more and may skip work when late, ours takes every",
            "  frame on one thread and as long as it needs; ORB-SLAM3 rectifies with the calibration of its settings file, ours with the dataset's;",
            "  features (1200 on EuRoC, 2000 on KITTI against our 2000); the vocabularies",
            "- Inertial: `StereoInertial` gives each pose when the frame comes and closes no loop. ORB-SLAM3's file holds every frame as corrected",
            "  after the run, so **causal against corrected: not matched, in ORB-SLAM3's favour**. 'no loops' is ORB-SLAM3 with loop closing off.",
            "  The keyframe rows score both at the keyframes of ours, which the window has smoothed: closer to matched, still not equal",
            "- 'both corrected': `StereoInertial.smooth()` after the last frame against ORB-SLAM3 with its loop closing, both at the keyframes of ours.",
            "  Matched in that both have seen the whole flight; ORB-SLAM3 still runs at the camera's rate and ours takes what it needs",
            "- 'images with a pose': of the worst run of each side; errors are on the common frames only, so a system that drops hard frames is flattered",
            "- All sequences but KITTI 09 and 10 are development data of SLAMFoundry (`registry.csv`)", ""]
    record_section("2_orbslam3", {"title": "Against ORB-SLAM3", "text": head + text + [""], "tables": tables},
                   not (a.smoke or a.no_record))


# ---------- GTSAM ----------

def graph_of(name):
    from slamfoundry import graph
    d = graph.read_g2o(os.path.join(os.environ["SLAM_EXTRA"], "g2o", f"{name}.g2o"))
    return d, d["X0"] if d["X0"] is not None else graph.odometry_chain(d["G"], d["n"], d["factors"])


def noise_free():
    """60 poses on a climbing circle, odometry and loops without noise, the start away from the truth: every cost ends at 0."""
    from slamfoundry import graph, lie
    rng = np.random.default_rng(0)
    truth = [np.eye(4)]
    for _ in range(59):
        truth.append(truth[-1] @ lie.exp_se3(np.array([1.0, 0, 0.05, 0, 0, 0.21])))
    truth = np.array(truth)
    edges = [(i, i + 1) for i in range(59)] + [(i, i + 30) for i in range(0, 30, 3)]
    L = np.linalg.cholesky(np.diag([100.0] * 3 + [400.0] * 3)).T
    factors = [(i, j, inv_T(truth[i]) @ truth[j], L) for i, j in edges]
    X = truth @ np.array([lie.exp_se3(0.1 * rng.standard_normal(6)) for _ in truth])
    X[0] = truth[0]
    return dict(G=lie.SE3, n=60, factors=factors, info=None), X


def solve_ours(d, X):
    from slamfoundry import graph, solve
    P = solve.from_pose_graph(graph.PoseGraph(d["G"], d["n"], d["factors"], fixed=[0]))
    v, report = solve.solve(P, {"x": X}, rank=False)
    return v["x"], report


def poses_of(values, d, X):
    """GTSAM's Values as our array of poses."""
    if X.shape[-1] == 4:
        return np.array([values.atPose3(k).matrix() for k in range(d["n"])])
    return np.array([values.atPose2(k).matrix() for k in range(d["n"])])


def solve_gtsam(d, X):
    """GTSAM's Levenberg-Marquardt with its own parameters, from the same start."""
    import gtsam
    import native_speed
    g, start, _ = native_speed._gtsam_graph(d, X)
    opt = gtsam.LevenbergMarquardtOptimizer(g, start, gtsam.LevenbergMarquardtParams())
    return poses_of(opt.optimize(), d, X), opt.iterations()


def solve_isam(d, X):
    """iSAM2 with its own parameters: one update per pose, with the factors that end there; a new pose starts from the estimate of an
    older one composed with their measurement. Returns (poses, seconds of each update)."""
    import gtsam
    d3 = X.shape[-1] == 4
    pose = gtsam.Pose3 if d3 else lambda T: gtsam.Pose2(T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0]))
    swap = [3, 4, 5, 0, 1, 2] if d3 else [0, 1, 2]
    between, prior = (gtsam.BetweenFactorPose3, gtsam.PriorFactorPose3) if d3 else (gtsam.BetweenFactorPose2, gtsam.PriorFactorPose2)
    ends = [[] for _ in range(d["n"])]
    for i, j, Z, L in d["factors"]:
        ends[max(i, j)].append((i, j, Z, L))
    isam, seconds = gtsam.ISAM2(), []
    for k in range(d["n"]):
        g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
        if k:
            i, j, Z, _ = max(ends[k], key=lambda f: min(f[0], f[1]))     # the odometry where there is one
            old = min(i, j)
            T = (isam.calculateEstimatePose3 if d3 else isam.calculateEstimatePose2)(old).matrix()
            v.insert(k, pose(T @ (Z if i == old else inv_T(Z) if d3 else np.linalg.inv(Z))))
        else:
            v.insert(0, pose(X[0]))
            g.add(prior(0, pose(X[0]), gtsam.noiseModel.Isotropic.Sigma(len(swap), 1e-6)))
        for i, j, Z, L in ends[k]:
            g.add(between(i, j, pose(Z), gtsam.noiseModel.Gaussian.Information((L.T @ L)[np.ix_(swap, swap)])))
        t = time.perf_counter()
        isam.update(g, v)
        seconds.append(time.perf_counter() - t)
    return poses_of(isam.calculateEstimate(), d, X), seconds


def costs(d, X, solutions):
    """For each solution (cost with the logarithm of the error, ours and in space GTSAM's too; cost with GTSAM's own residual), both
    computed by GTSAM's classes."""
    import native_speed
    g, _, log_cost = native_speed._gtsam_graph(d, X)
    import gtsam
    pose = gtsam.Pose3 if X.shape[-1] == 4 else lambda T: gtsam.Pose2(T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0]))
    out = []
    for S in solutions:
        v = gtsam.Values()
        for k, T in enumerate(S):
            v.insert(k, pose(T))
        own = g.error(v) - g.at(g.size() - 1).error(v)                   # without the prior that holds pose 0
        out.append((log_cost(S), own))
    return out


def graphs(a):
    from importlib.metadata import version
    d, X = noise_free()
    sols = [solve_ours(d, X)[0], solve_gtsam(d, X)[0], solve_isam(d, X)[0]]
    worst = max(c for c, _ in costs(d, X, sols))
    check(worst < 1e-12, f"a graph without noise: the largest cost of solve.solve, GTSAM and iSAM2 is {worst:.1e}")
    rows, table = [], {}                                                 # table: the graphs in space, where all minimise one cost
    for name in ["sphere2500"] if a.smoke else G2O:
        d, X = graph_of(name)
        mine, report = solve_ours(d, X)
        batch, iterations = solve_gtsam(d, X)
        inc, _ = solve_isam(d, X)
        cost = costs(d, X, [mine, batch, inc])
        if X.shape[-1] == 4:
            apart = abs(report.cost[-1] / cost[0][0] - 1)
            check(apart <= 1e-9, f"{name}: solve.solve reports {report.cost[-1]:.10g}, GTSAM's Logmap gives {cost[0][0]:.10g} ({apart:.1e})")
        kind = "3-D" if X.shape[-1] == 4 else "2-D"
        if kind == "3-D":
            table[name] = [c for c, _ in cost]
        rows.append([name, kind, d["n"], len(d["factors"]), *(f"{c:.6g}" for c, _ in cost),
                     "-" if kind == "3-D" else " / ".join(f"{o:.6g}" for _, o in cost),
                     f"{report.accepted}{'' if report.converged else ', not converged'} / {iterations}"])
    names = ["solve.solve", "GTSAM batch", "iSAM2"]
    verdicts = []
    if not a.smoke:
        for k, other in ((1, names[1]), (2, names[2])):
            v = compare.judge({s: [table[s][0]] for s in table}, {s: [table[s][k]] for s in table}, (names[0], other))
            verdicts.append(str(v))
            print(v)
    header = ["graph", "kind", "poses", "measurements", "cost, solve.solve", "cost, GTSAM batch", "cost, iSAM2",
              "2-D only: GTSAM's own cost, ours / batch / iSAM2", "steps, ours / GTSAM"]
    text = [f"`solve.solve` against GTSAM {version('gtsam')} on the pose graphs of chapter 13. A cost is half the sum of squared whitened residuals,",
            "computed for all three answers by GTSAM's classes, with the logarithm of the error (`Logmap`) unless said; lower is better.", "",
            "- Matched: files, noise, pose 0 held (ours exactly, GTSAM by a prior of 1e-6), the start of the two batch solvers (the file's poses, the",
            "  odometry where it has none)",
            "- Not matched: iSAM2 takes the graph pose by pose from its own estimates, which is its use, with one update per pose and its default",
            "  relinearisation: a different job from a batch solve. SLAMFoundry has no incremental solver",
            "- In the plane the costs differ: GTSAM's between factor has the residual (x, y, theta), not the logarithm. Set ours in its column against",
            "  GTSAM's in the column of GTSAM's own cost, each on what it minimises; the other numbers of a plane graph score one solver on the other's cost",
            "- GTSAM 4.2 from pip leaves the inverse right Jacobian out in 3-D and ends a little beside the minimum (chapter 13)",
            "- One deterministic run each: `compare`, below, on the two graphs in space cannot reach a verdict; the table is the result", ""]
    record_section("3_gtsam", {"title": "Against GTSAM on pose graphs", "text": text, "tables": [{"header": header, "rows": rows}],
                               "verdicts": verdicts}, not (a.smoke or a.no_record))


# ---------- times ----------

def times(a):
    """One run at a time on the core this is started on. A time counts if the load stayed at or below benchmark.BUSY throughout."""
    load = [os.getloadavg()[0]]
    if load[0] > b.BUSY and not a.smoke:
        raise SystemExit(f"load {load[0]:.1f}: above {b.BUSY:g} a time says nothing. Run it on a quiet machine (--smoke checks the script at any load).")
    n = 100 if a.smoke else len(kitti.stamps("00"))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for round_ in range(1 if a.smoke else 3):                        # in turns, so that a change of load hits both
            r = b.spawn("lio", "kitti_00", n, None, 0)
            check(r["status"] == "ok", f"lio: {r.get('error', 'ran')}")
            _, f = run_kiss(tmp / str(round_), 0, n)
            load += [r["load_max"], f["load_max"]]
            rows.append([f"KITTI 00, round {round_ + 1}, ms per scan (median)", f"{r['ms_per_frame_median']:.1f}", f"{f['ms_per_frame_median']:.1f}", "-"])
    for name in ["intel"] if a.smoke else G2O:
        d, X = graph_of(name)
        best = [np.inf] * 3
        for _ in range(1 if a.smoke else 3):
            for k, f in enumerate((solve_ours, solve_gtsam, solve_isam)):
                t = time.perf_counter()
                out = f(d, X)
                took = time.perf_counter() - t
                if k < 2:
                    best[k] = min(best[k], took)
                elif sum(out[1]) < best[2]:
                    best[2], per = sum(out[1]), out[1]
            load.append(os.getloadavg()[0])
        rows.append([f"{name}, ms, best of rounds: solve.solve, GTSAM batch; iSAM2 all updates (median, worst)", f"{1e3 * best[0]:.0f}", f"{1e3 * best[1]:.0f}",
                     f"{1e3 * best[2]:.0f} ({1e3 * np.median(per):.2f}, {1e3 * max(per):.0f})"])
    usable = max(load) <= b.BUSY
    header = ["job", "SLAMFoundry", "other (KISS-ICP, GTSAM batch)", "iSAM2"]
    print(f"load {min(load):.1f} to {max(load):.1f}: {'times usable' if usable else 'TIMES NOT USABLE, nothing recorded'}")
    text = [f"One thread each on the same core, load at most {max(load):.1f}. KITTI: the time of one scan in `lio.Odometry.step` and in",
            "KISS-ICP's `register_frame`, all of KITTI 00, three rounds in turns. Graphs: from the call with the graph read to the answer; GTSAM's",
            "time includes building its graph from our arrays in Python, as ours includes building the problem.", ""]
    section = {"title": "Times against the others", "text": text, "tables": [{"header": header, "rows": rows}]}
    if usable and not (a.smoke or a.no_record):
        record_section("4_times", section, True)
    else:
        for r in rows:
            print(" | ".join(r))


def main(argv=None):
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "one-kiss":
        seq, draw, n, corrected, system, out = sys.argv[2:]
        return kiss_one(seq, int(draw), int(n), bool(int(corrected)), system, out)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["kiss", "orbslam3", "graphs", "times"])
    p.add_argument("--traj", type=Path, help="the folder of benchmark.py --keep; a temporary one when not given")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-record", action="store_true")
    a = p.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        a.traj = a.traj or Path(tmp)
        {"kiss": kiss, "orbslam3": orbslam3, "graphs": graphs, "times": times}[a.what](a)


if __name__ == "__main__":
    main()
