"""Chapter 16: run ORB-SLAM3 v1.0 as the reference [R] for the keyframe SLAM system, loop closure on.

The binaries are chapter 10's (the authors' examples with the viewer off and two extra save calls, built in chapter 35,
not modified), the settings are the authors' files with no line changed (KITTI's rewritten in the legacy format by
chapter 10's legacy_rectified, which v1.0 needs to read it). Loop closure and map merging are on, as the authors ship
them. validate.py only reads the files written here: $SLAM_EXTRA/orbslam3_runs/ch16[_smoke]/<config>/run_NN/ with
f_traj.txt (every tracked frame of the largest map, 'stamp x y z qx qy qz qw', left camera T_WC), kf_traj.txt,
log.txt (its '*Loop detected' lines count the loop closures) and meta.json. Runs with exit code 0 are kept.

  kitti_stereo_lc   ch10_kitti/stereo_kitti, Stereo/KITTI00-02.yaml, KITTI 00
  euroc_stereo_lc   noviewer/stereo_euroc, Stereo/EuRoC.yaml, V2_01_easy

Usage: python chapters/16-keyframe-slam/run_orbslam3.py [--runs 3] [--smoke]   (--smoke: one run, first 300 frames)
"""
import argparse
import importlib.util
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ch10_runner", HERE.parent / "10-visual-odometry" / "run_orbslam3.py")
ch10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch10)

CONFIGS = {"kitti_stereo_lc": ("ch10_kitti/stereo_kitti", "Stereo/KITTI00-02.yaml", "kitti"),
           "euroc_stereo_lc": ("noviewer/stereo_euroc", "Stereo/EuRoC.yaml", "euroc")}
SMOKE_FRAMES = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    extra = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    src, out = extra / "src", extra / ("ch16_smoke" if a.smoke else "ch16")
    ex = src / "ORB_SLAM3" / "Examples"
    (out / "settings").mkdir(parents=True, exist_ok=True)
    kitti, euroc = Path(os.environ["SLAM_KITTI"]) / "00", Path(os.environ["SLAM_EUROC"]) / "V2_01_easy"

    def sequence(kind):
        if kind == "kitti":
            if not a.smoke:
                return [str(kitti)]
            d = out / "kitti00_first"
            d.mkdir(exist_ok=True)
            for cam in ("image_0", "image_1"):
                if not (d / cam).exists():
                    (d / cam).symlink_to(kitti / cam)
            (d / "times.txt").write_text("".join((kitti / "times.txt").read_text().splitlines(True)[:SMOKE_FRAMES]))
            return [str(d)]
        times = ex / "Stereo" / "EuRoC_TimeStamps" / "V201.txt"
        if a.smoke:
            cut = out / "V201_first.txt"
            cut.write_text("".join(times.read_text().splitlines(True)[:SMOKE_FRAMES]))
            times = cut
        return [str(euroc), str(times), "traj"]

    jobs = []
    for c in a.configs:
        binary, yaml, kind = CONFIGS[c]
        text = (ex / yaml).read_text()
        s = out / "settings" / f"{c}.yaml"
        s.write_text(ch10.legacy_rectified(text) if kind == "kitti" else text)
        for k in range(1 if a.smoke else a.runs):
            jobs.append((c, [str(src / binary), str(src / "ORB_SLAM3" / "Vocabulary" / "ORBvoc.txt"), str(s)]
                         + sequence(kind), out / c / f"run_{k:02d}"))

    def run(job):
        c, cmd, d = job
        meta = d / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["exit"] == 0:
            return f"{d}: kept"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT)
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd, "config": c,
                                    "load_avg_1m_end": os.getloadavg()[0],
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))}, indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
