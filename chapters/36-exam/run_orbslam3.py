"""Chapter 36: the reference system of task 3. ORB-SLAM3 v1.0 stereo-inertial (the authors' example binary, built
for chapter 35) on the held-out EuRoC V1_02_medium, five runs, as chapter 20 did on V2_01 and V2_02.

Slow (about two minutes per run, close to real time), so it is separate from validate.py, which only scores the
files written here: $SLAM_EXTRA/orbslam3_runs/ch36_si/V1_02_medium/run_NN/{f_traj.txt, log.txt, meta.json}.

    python chapters/36-exam/run_orbslam3.py [--runs 5] [--jobs 3]
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    extra = Path(os.environ["SLAM_EXTRA"])
    orb = Path(os.environ.get("ORBSLAM3_DIR", extra / "orbslam3_runs" / "src" / "ORB_SLAM3"))
    ex = orb / "Examples" / "Stereo-Inertial"
    seq = extra / "euroc_heldout" / "V1_02_medium"
    out = extra / "orbslam3_runs" / "ch36_si" / "V1_02_medium"
    commit = subprocess.run(["git", "-C", str(orb), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()

    def run(k):
        d = out / f"run_{k:02d}"
        meta = d / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["exit"] == 0:
            return f"{d}: kept"
        d.mkdir(parents=True, exist_ok=True)
        cmd = [str(ex / "stereo_inertial_euroc"), str(orb / "Vocabulary" / "ORBvoc.txt"), str(ex / "EuRoC.yaml"),
               str(seq), str(ex / "EuRoC_TimeStamps" / "V102.txt"), "traj"]
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT)
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd,
                                    "commit": commit, "jobs": a.jobs,
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))}, indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, range(a.runs)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
