"""Chapter 10: run ORB-SLAM3 v1.0 as the reference [R] in the configurations the course's VO runs in.

Like chapter 35, this is separate from validate.py because the binaries run close to real time (KITTI 00: 454 s).
validate.py only reads the files written here. Outputs: $SLAM_EXTRA/orbslam3_runs/ch10[_smoke]/<config>/run_NN/
with f_traj.txt (every tracked frame of the largest map, 'stamp_ns x y z qx qy qz qw', left camera T_WC),
kf_traj.txt, log.txt and meta.json. Existing runs with exit code 0 are kept.

Configurations (settings are the authors' files with one line added, loopClosing: 0, and for KITTI stereo rewritten in the legacy
format, see legacy_rectified; so that ORB-SLAM3 runs as an
odometry with local bundle adjustment but no loop closure or map merging, the closest it comes to the course's VO):
  kitti_stereo   ch10_kitti/stereo_kitti, Examples/Stereo/KITTI00-02.yaml, KITTI 00
  kitti_mono     ch10_kitti/mono_kitti, Examples/Monocular/KITTI00-02.yaml, KITTI 00
  euroc_stereo   noviewer/stereo_euroc (chapter 35), Examples/Stereo/EuRoC.yaml, V2_01_easy
  kitti_stereo_lc  as kitti_stereo with the authors' settings unchanged (loop closure on), for context only
The binaries ch10_kitti/* are the authors' examples with the viewer off and two extra save calls (README.txt there).

Usage: python chapters/10-visual-odometry/run_orbslam3.py --configs kitti_stereo kitti_mono euroc_stereo --runs 3
--smoke runs every configuration once on the first 300 frames.
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIGS = {   # binary (relative to src/), settings (relative to Examples/), sequence, loop closure
    "kitti_stereo": ("ch10_kitti/stereo_kitti", "Stereo/KITTI00-02.yaml", "kitti", False),
    "kitti_mono": ("ch10_kitti/mono_kitti", "Monocular/KITTI00-02.yaml", "kitti", False),
    "euroc_stereo": ("noviewer/stereo_euroc", "Stereo/EuRoC.yaml", "euroc", False),
    "kitti_stereo_lc": ("ch10_kitti/stereo_kitti", "Stereo/KITTI00-02.yaml", "kitti", True),
}
SMOKE_FRAMES = 300


def legacy_rectified(text):
    """The authors' Stereo/KITTI00-02.yaml cannot be run by v1.0 as it stands (first smoke runs): its new-format
    parser (File.version "1.0") rejects "Viewer.ViewpointY: -100" as not a real number, and with that fixed it crashes
    printing the settings, because for Camera.type "Rectified" there is no second camera to print
    (src/Settings.cc line 562, originalCalib2_ is null). v1.0 still reads the legacy format (no File.version) that
    ORB-SLAM2 used, so the same values are written in it: K, zero distortion, bf = fx b, ThDepth, the ORB settings."""
    v = dict(l.split(":", 1) for l in text.splitlines() if ":" in l and not l.lstrip().startswith(("#", "%")))
    v = {k.strip(): x.strip() for k, x in v.items()}
    fx = float(v["Camera1.fx"])
    keys = {"Camera.type": '"PinHole"', "Camera.fx": v["Camera1.fx"], "Camera.fy": v["Camera1.fy"],
            "Camera.cx": v["Camera1.cx"], "Camera.cy": v["Camera1.cy"], "Camera.k1": "0.0", "Camera.k2": "0.0",
            "Camera.p1": "0.0", "Camera.p2": "0.0", "Camera.width": v["Camera.width"], "Camera.height": v["Camera.height"],
            "Camera.fps": v["Camera.fps"] + ".0", "Camera.bf": f"{fx * float(v['Stereo.b']):.6f}",
            "Camera.RGB": v["Camera.RGB"], "ThDepth": v["Stereo.ThDepth"]}
    keys.update({k: x for k, x in v.items() if k.startswith(("ORBextractor.", "Viewer."))})
    keys["Viewer.ViewpointY"] = "-100.0"
    return "%YAML:1.0\n# chapter 10: the authors' Stereo/KITTI00-02.yaml in the legacy format (run_orbslam3.py)\n" + \
        "".join(f"{k}: {x}\n" for k, x in keys.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["kitti_stereo", "kitti_mono", "euroc_stereo"], choices=CONFIGS)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    extra = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs"
    src = extra / "src"
    ex = src / "ORB_SLAM3" / "Examples"
    out = extra / ("ch10_smoke" if a.smoke else "ch10")
    sett = out / "settings"
    sett.mkdir(parents=True, exist_ok=True)
    kitti = Path(os.environ["SLAM_KITTI"]) / "00"
    euroc = Path(os.environ["SLAM_EUROC"]) / "V2_01_easy"

    def sequence(kind):
        """The sequence folder the binary reads; for the smoke run a folder whose time file has the first frames."""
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
        binary, yaml, kind, lc = CONFIGS[c]
        s = sett / f"{c}.yaml"
        text = (ex / yaml).read_text()
        if yaml == "Stereo/KITTI00-02.yaml":
            text = legacy_rectified(text)
        s.write_text(text if lc else text.rstrip("\n") + "\n\n# chapter 10: odometry mode, no loop closure or merging\nloopClosing: 0\n")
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
        meta.write_text(json.dumps({"exit": p.returncode, "wall_s": round(time.time() - t0, 1), "cmd": cmd,
                                    "config": c, "load_avg_1m_end": os.getloadavg()[0], "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))},
                                   indent=1))
        return f"{d}: exit {p.returncode}, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(a.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
