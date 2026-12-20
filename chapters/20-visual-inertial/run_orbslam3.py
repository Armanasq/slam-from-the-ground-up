"""Chapter 20: ORB-SLAM3 v1.0 stereo-inertial and monocular-inertial on EuRoC V2_01 and V2_02, the reference for
milestone M3. Uses chapter 35's build unchanged ($SLAM_EXTRA/orbslam3_runs/src/ORB_SLAM3, commit 4452a3c, built with
build_ch35.sh) and the authors' example binaries and settings. Outputs: $SLAM_EXTRA/orbslam3_runs/ch20_<mode>
[_smoke]/<seq>/run_NN/ with f_traj.txt, kf_traj.txt, log.txt and meta.json. Runs that exited 0 are kept.
  python chapters/20-visual-inertial/run_orbslam3.py --mode si --runs 5 [--smoke]
--smoke: the first 600 frames (30 s) of V2_01 (--runs runs; the si and mi smoke folders hold one run each).
Mode si_noloop (milestone M3r, after the owner's ruling of 2026-12-20): stereo-inertial with loop closing off, the
authors' Stereo-Inertial/EuRoC.yaml copied to $SLAM_EXTRA/orbslam3_runs/ch20_noloop/settings/ with one line added,
loopClosing: 0 (read by System.cc), as chapter 10 does; the source tree is not modified. Outputs under ch20_noloop/
[smoke/]<seq>/run_NN.
  python chapters/20-visual-inertial/run_orbslam3.py --mode si_noloop --runs 12 --jobs 1 --quiet 32 [--smoke]
--quiet L (as chapter 35's runner): wait before each run until the 1-minute load average is below L; meta.json records
the load before and after. The example paces itself to real time, so under contention its local mapping falls behind
(chapter 35, AUTHORING rule 9); M3r counts only runs that started below the core count. The first no-loop runs of
2026-12-20 started at loads of 176 to 365 on 32 cores and are kept, not used, in ch20_noloop/under_load/.
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODES = {"si": ("Stereo-Inertial/stereo_inertial_euroc", "Stereo-Inertial/EuRoC.yaml", "Stereo-Inertial/EuRoC_TimeStamps"),
         "mi": ("Monocular-Inertial/mono_inertial_euroc", "Monocular-Inertial/EuRoC.yaml",
                "Monocular-Inertial/EuRoC_TimeStamps")}
MODES["si_noloop"] = MODES["si"]
SEQS = {"V2_01_easy": "V201", "V2_02_medium": "V202"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="si")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quiet", type=float, default=None, help="start each run only when the 1-minute load is below this")
    a = ap.parse_args()
    extra = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    orb = extra / "src" / "ORB_SLAM3"
    ex = orb / "Examples"
    out = extra / (f"ch20_{a.mode}" + ("_smoke" if a.smoke else ""))
    settings = ex / MODES[a.mode][1]
    if a.mode == "si_noloop":
        out = extra / "ch20_noloop" / ("smoke" if a.smoke else "")
        (extra / "ch20_noloop" / "settings").mkdir(parents=True, exist_ok=True)
        settings = extra / "ch20_noloop" / "settings" / "EuRoC_noloop.yaml"
        settings.write_text((ex / MODES[a.mode][1]).read_text().rstrip("\n") +
                            "\n\n# chapter 20, M3r: no loop closure or merging\nloopClosing: 0\n")
    jobs = []
    for seq, short in SEQS.items():
        times = ex / MODES[a.mode][2] / f"{short}.txt"
        if a.smoke:
            if seq != "V2_01_easy":
                continue
            out.mkdir(parents=True, exist_ok=True)
            cut = out / f"{short}_first600.txt"
            cut.write_text("".join(times.read_text().splitlines(keepends=True)[:600]))
            times = cut
        jobs += [(seq, times, out / seq / f"run_{k:02d}") for k in range(a.runs)]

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
        cmd = [str(ex / MODES[a.mode][0]), str(orb / "Vocabulary" / "ORBvoc.txt"), str(settings),
               str(Path(os.environ["SLAM_EUROC"]) / seq), str(times), "traj"]
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT)
        load = os.getloadavg()[0]
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd,
                                    "load1": load, "load_before": load0, "load_after": os.getloadavg(),
                                    "waited_s": waited, "quiet": a.quiet, "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                            time.localtime(t0))}, indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s, load {load:.0f}"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
