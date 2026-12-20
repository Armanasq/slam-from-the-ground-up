"""Chapter 35: run the authors' ORB-SLAM3 v1.0 example binaries on EuRoC V2_01, V2_02 and V2_03, several times each.

This is the slow part of the lab (about two minutes per run, close to real time), so it is separate from validate.py,
which only scores the files written here. Outputs go to $SLAM_EXTRA/orbslam3_runs/<mode>[_smoke]/<seq>/run_NN/:
f_traj.txt (every tracked frame), kf_traj.txt (keyframes), log.txt (the program's own output) and meta.json.
Existing runs with exit code 0 are kept, so the script can be resumed. --root puts the runs in a subfolder (the
serial reruns of 2026-12-20 use ch35_serial); --quiet L waits before each run until the 1-minute load average is
below L, and meta.json records the load before and after the run.

The build: $ORBSLAM3_DIR, default $SLAM_EXTRA/orbslam3_runs/src/ORB_SLAM3 (a copy of commit 4452a3c built with
build_ch35.sh, see the chapter). Usage:
  python chapters/35-reproducing-a-paper/run_orbslam3.py --mode si --runs 10 --jobs 3 [--smoke]
--smoke runs the same binary, settings and number of runs on the first 600 frames (30 s) of V2_01 only.
"""
import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = {   # binary, settings and timestamp folder, all from the authors' Examples/ tree
    "si": ("Stereo-Inertial/stereo_inertial_euroc", "Stereo-Inertial/EuRoC.yaml", "Stereo-Inertial/EuRoC_TimeStamps"),
    "st": ("Stereo/stereo_euroc", "Stereo/EuRoC.yaml", "Stereo/EuRoC_TimeStamps"),
    "mi": ("Monocular-Inertial/mono_inertial_euroc", "Monocular-Inertial/EuRoC.yaml", "Monocular-Inertial/EuRoC_TimeStamps"),
}
SEQS = {"V2_01_easy": "V201", "V2_02_medium": "V202", "V2_03_difficult": "V203"}
SMOKE_FRAMES = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="si")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seqs", nargs="+", default=list(SEQS), help="a subset of the three sequences")
    ap.add_argument("--tag", default="", help="suffix of the output folder, for a diagnostic set of runs")
    ap.add_argument("--bin", help="override the example binary (e.g. a copy built with the viewer off)")
    ap.add_argument("--root", default="", help="parent folder under orbslam3_runs (e.g. ch35_serial)")
    ap.add_argument("--quiet", type=float, default=None,
                    help="start each run only when the 1-minute load average is below this (checked every 10 s)")
    a = ap.parse_args()

    extra = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    orb = Path(os.environ.get("ORBSLAM3_DIR", extra / "src" / "ORB_SLAM3"))
    ex = orb / "Examples"
    binary = Path(a.bin) if a.bin else ex / MODES[a.mode][0]
    settings, tsdir = ex / MODES[a.mode][1], ex / MODES[a.mode][2]
    euroc = Path(os.environ["SLAM_EUROC"])
    out = extra / a.root / (a.mode + ("_smoke" if a.smoke else "") + (f"_{a.tag}" if a.tag else ""))
    commit = subprocess.run(["git", "-C", str(orb), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "")

    jobs = []
    for seq, short in SEQS.items():
        if seq not in a.seqs:
            continue
        times = tsdir / f"{short}.txt"
        if a.smoke:
            if seq != "V2_01_easy":
                continue
            out.mkdir(parents=True, exist_ok=True)
            cut = out / f"{short}_first{SMOKE_FRAMES}.txt"
            cut.write_text("".join(times.read_text().splitlines(keepends=True)[:SMOKE_FRAMES]))
            times = cut
        for k in range(a.runs):
            jobs.append((seq, times, out / seq / f"run_{k:02d}"))

    def run(job):
        seq, times, d = job
        meta = d / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["exit"] == 0:
            return f"{d}: kept"
        d.mkdir(parents=True, exist_ok=True)
        waited = 0
        while a.quiet is not None and os.getloadavg()[0] >= a.quiet:
            time.sleep(10)
            waited += 10
        load0 = os.getloadavg()
        cmd = [str(binary), str(orb / "Vocabulary" / "ORBvoc.txt"), str(settings), str(euroc / seq), str(times), "traj"]
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT)
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd,
                                    "commit": commit, "cpu": cpu, "host": platform.node(), "jobs": a.jobs,
                                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                                    "load_before": load0, "load_after": os.getloadavg(), "waited_s": waited,
                                    "quiet": a.quiet}, indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
