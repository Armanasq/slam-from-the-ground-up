"""Chapter 29: run ORB-SLAM3 v1.0 RGB-D on the four TUM fr3 sequences, as the reference static-scene system [R].

Separate from validate.py because the binary runs at the camera's rate (it sleeps to keep 30 Hz). validate.py only
reads the files written here: $SLAM_EXTRA/orbslam3_runs/ch29[_smoke]/<sequence>/run_NN/ with CameraTrajectory.txt
(TUM format: time tx ty tz qx qy qz qw, the RGB camera T_WC of every tracked frame), KeyFrameTrajectory.txt, log.txt
and meta.json. Existing runs with exit code 0 are kept.

The binary is $SLAM_EXTRA/orbslam3_runs/ch29/bin/rgbd_tum: the authors' Examples/RGB-D/rgbd_tum.cc with the viewer
off (README.txt there). Settings: the authors' Examples/RGB-D/TUM3.yaml unchanged (loop closing on). The association
file is written by TUM's own associate.py ($SLAM_EXTRA/tum/tools/py3), not by slamfoundry.

Usage: python chapters/29-dynamic-lifelong/run_orbslam3.py [--runs 3] [--smoke]
--smoke runs walking_xyz once on its first 300 associated frames.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEQS = ["sitting_static", "walking_static", "walking_xyz", "walking_halfsphere"]
SMOKE_FRAMES = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    extra = Path(os.environ["SLAM_EXTRA"])
    src = extra / "orbslam3_runs" / "src" / "ORB_SLAM3"
    binary = extra / "orbslam3_runs" / "ch29" / "bin" / "rgbd_tum"
    out = extra / "orbslam3_runs" / ("ch29_smoke" if a.smoke else "ch29")
    tools = extra / "tum" / "tools" / "py3"
    jobs = []
    for s in (["walking_xyz"] if a.smoke else SEQS):
        d = extra / "tum" / f"rgbd_dataset_freiburg3_{s}" / f"rgbd_dataset_freiburg3_{s}"
        assoc = out / s / "associations.txt"
        assoc.parent.mkdir(parents=True, exist_ok=True)
        text = subprocess.run([sys.executable, "-I", str(tools / "associate.py"), str(d / "rgb.txt"), str(d / "depth.txt")],
                              capture_output=True, text=True, check=True).stdout
        lines = text.splitlines(True)
        assoc.write_text("".join(lines[:SMOKE_FRAMES] if a.smoke else lines))
        for k in range(1 if a.smoke else a.runs):
            jobs.append((s, [str(binary), str(src / "Vocabulary" / "ORBvoc.txt"),
                             str(src / "Examples" / "RGB-D" / "TUM3.yaml"), str(d), str(assoc)], out / s / f"run_{k:02d}"))

    def run(job):
        s, cmd, d = job
        meta = d / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["exit"] == 0:
            return f"{d}: kept"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT)
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd,
                                    "sequence": s, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))},
                                   indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
