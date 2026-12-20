"""Chapter 31: run the authors' DPVO (default config, their weights) on EuRoC V2_01..V2_03 and KITTI 00, several times.

This is the GPU part of the lab, kept apart from validate.py, which only scores the files written here (as chapter
35 does for ORB-SLAM3). Each run is a fresh process with its own seed, so each run draws its own random patches.
Outputs: $SLAM_EXTRA/dpvo/runs/ch31[_smoke]/<seq>/run_NN/{traj.txt, meta.json, log.txt}; traj.txt has one row per
processed frame, "t x y z qx qy qz qw" (TUM order), the camera pose in DPVO's world frame. Finished runs are kept.

The DPVO tree ($DPVO_DIR, default $SLAM_EXTRA/dpvo/DPVO) is used unchanged. It needs a Python with torch and DPVO's
compiled extensions: $DPVO_PYTHON (default $SLAM_EXTRA/dpvo/venv/bin/python) and $DPVO_PYTHONPATH (the folder with
cuda_corr, cuda_ba, lietorch_backends, and the two stand-in modules; see the chapter and ledger.md).
  python chapters/31-learned-slam/run_dpvo.py --runs 5 [--smoke]
  python chapters/31-learned-slam/run_dpvo.py --seqs kitti_00 --runs 10 --first-seed 10 --suffix _k1r [--smoke]   (K1r)
--smoke: the same code, weights, config and number of runs on the whole of V2_01 (the paper's number is the known
answer) and on the first 400 images of KITTI 00.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

STRIDE = 2            # evaluate_euroc.py and evaluate_kitti.py default, used for the published tables
SMOKE_FRAMES = 400    # frames read before the stride, so 200 processed frames
SEQS = ["V2_01_easy", "V2_02_medium", "V2_03_difficult", "kitti_00"]


def worker(a):
    """Runs inside the DPVO Python. Mirrors run() in the authors' evaluate_euroc.py."""
    import numpy as np
    import torch
    from multiprocessing import Process, Queue
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    from dpvo.stream import image_stream
    dpvo_dir = Path(a.dpvo_dir)
    cfg.merge_from_file(str(dpvo_dir / "config" / "default.yaml"))
    cfg.BACKEND_THRESH = 64.0                          # evaluate_euroc.py default
    torch.manual_seed(a.seed)
    q = Queue(maxsize=8)
    reader = Process(target=image_stream, args=(q, a.imagedir, a.calib, STRIDE, 0))
    reader.start()
    slam, n, t0 = None, 0, time.time()
    with torch.no_grad():
        while True:
            t, image, K = q.get()
            if t < 0:
                break
            image = torch.from_numpy(image).permute(2, 0, 1).cuda()
            K = torch.from_numpy(K).cuda()
            if slam is None:
                torch.cuda.reset_peak_memory_stats()
                slam = DPVO(cfg, str(dpvo_dir.parent / "weights" / "dpvo.pth"), ht=image.shape[1], wd=image.shape[2], viz=False)
            slam(t, image, K)
            n += 1
        reader.join()
        poses, _ = slam.terminate()                    # (n, 7): x y z qx qy qz qw, camera in world
    wall = time.time() - t0
    stamps = np.loadtxt(a.stamps)[: len(poses)]
    np.savetxt(Path(a.out) / "traj.txt", np.column_stack([stamps, poses]), fmt="%.9f")
    return {"frames": n, "wall_s": round(wall, 2), "fps": round(n / wall, 1),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20), "torch": torch.__version__}


def frame_list(seq, smoke):
    """Image folder (a folder of links to the first SMOKE_FRAMES images for --smoke), calibration, timestamps of the
    frames DPVO will process (every STRIDE-th image)."""
    if seq.startswith("kitti"):
        d = Path(os.environ["SLAM_KITTI"]) / seq.split("_")[1]
        imgs = sorted((d / "image_2").glob("*.png"))
        stamps = [float(x) for x in (d / "times.txt").read_text().split()]
        P0 = [float(v) for v in (d / "calib.txt").read_text().splitlines()[0].split()[1:]]
        calib = f"{P0[0]} {P0[5]} {P0[2]} {P0[6]}"     # evaluate_kitti.py reads P0[[0, 5, 2, 6]]
    else:
        d = Path(os.environ["SLAM_EUROC"]) / seq / "mav0" / "cam0" / "data"
        imgs = sorted(d.glob("*.png"))
        stamps = [int(p.stem) * 1e-9 for p in imgs]
        calib = None                                    # the authors' calib/euroc.txt
    if smoke and seq.startswith("kitti"):
        imgs, stamps = imgs[:SMOKE_FRAMES], stamps[:SMOKE_FRAMES]
    return imgs, stamps[::STRIDE], calib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--same-seed", type=int, default=0, help="extra runs of seed 0, to measure GPU nondeterminism alone")
    ap.add_argument("--first-seed", type=int, default=0, help="seeds first_seed .. first_seed + runs - 1 (K1r: 10)")
    ap.add_argument("--suffix", default="", help="written to <seq><suffix>, so earlier runs stay apart (K1r: _k1r)")
    ap.add_argument("--worker", action="store_true")
    for k in ("imagedir", "calib", "stamps", "out", "dpvo_dir"):
        ap.add_argument("--" + k)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a)))
        return

    extra = Path(os.environ["SLAM_EXTRA"]) / "dpvo"
    dpvo_dir = Path(os.environ.get("DPVO_DIR", extra / "DPVO"))
    py = os.environ.get("DPVO_PYTHON", str(extra / "venv" / "bin" / "python"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(dpvo_dir), os.environ.get("DPVO_PYTHONPATH", "")]))
    root = extra / "runs" / ("ch31_smoke" if a.smoke else "ch31")
    commit = subprocess.run(["git", "-C", str(dpvo_dir), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    for seq in a.seqs:
        imgs, stamps, calib = frame_list(seq, a.smoke)
        sd = root / (seq + a.suffix)
        sd.mkdir(parents=True, exist_ok=True)
        imagedir = imgs[0].parent
        if a.smoke and seq.startswith("kitti"):         # DPVO's own reader, pointed at a folder of the first frames
            imagedir = sd / "images"
            imagedir.mkdir(exist_ok=True)
            for p in imgs:
                if not (imagedir / p.name).exists():
                    (imagedir / p.name).symlink_to(p)
        calib_file = dpvo_dir / "calib" / "euroc.txt"
        if calib:
            calib_file = sd / "calib.txt"
            calib_file.write_text(calib + "\n")
        (sd / "stamps.txt").write_text("\n".join(f"{t:.9f}" for t in stamps) + "\n")
        seeds = list(range(a.first_seed, a.first_seed + a.runs)) + [0] * a.same_seed
        for k, seed in enumerate(seeds):
            d = sd / f"run_{k:02d}"
            if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text()).get("exit") == 0:
                continue
            d.mkdir(exist_ok=True)
            cmd = [py, __file__, "--worker", "--imagedir", str(imagedir), "--calib", str(calib_file), "--stamps",
                   str(sd / "stamps.txt"), "--out", str(d), "--dpvo_dir", str(dpvo_dir), "--seed", str(seed)]
            t0 = time.time()
            with open(d / "log.txt", "w") as log:
                p = subprocess.run(cmd, cwd=dpvo_dir, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
            stats = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {}
            meta = {"exit": p.returncode, "seed": seed, "seq": seq, "stride": STRIDE, "commit": commit, "gpu_before": gpu,
                    "host": platform.node(), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                    "cmd": cmd, **stats}
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
            print(seq, d.name, "seed", seed, "exit", p.returncode, stats, flush=True)


if __name__ == "__main__":
    sys.exit(main())
